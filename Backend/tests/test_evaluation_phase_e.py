"""Phase E tests: Comprehensive E2E, Edge Cases, Data Integrity, Ownership & Cleanup Verification."""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import wave
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app


def _sha256_tree(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    if not root.exists():
        return hashes
    for p in sorted(root.rglob("*")):
        if p.is_file():
            hashes[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def _make_png(color=(50, 120, 210), size=(32, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_wav(freq_hz=440, duration_ms=150, sample_rate=8000) -> bytes:
    n_samples = int(sample_rate * duration_ms / 1000)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(12000 * ((i * freq_hz % sample_rate) / sample_rate * 2.0 - 1.0))
            frames.extend(struct.pack("<h", max(-32767, min(32767, val))))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def _make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


@pytest.fixture()
def phase_e_env(tmp_path, monkeypatch):
    dirs = {}
    for key, env_name in (
        ("uploads", "UPLOAD_DIR"),
        ("cleaned", "CLEANED_DIR"),
        ("evaluation", "EVALUATION_DIR"),
        ("text", "TEXT_UPLOAD_DIR"),
        ("conv", "CONVERSATION_UPLOAD_DIR"),
        ("image", "IMAGE_UPLOAD_DIR"),
        ("thumb", "IMAGE_THUMBNAIL_DIR"),
        ("audio", "AUDIO_UPLOAD_DIR"),
        ("pending", "PENDING_UPLOAD_DIR"),
    ):
        d = tmp_path / key
        d.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(env_name, str(d))
        dirs[key] = d
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()

    monkeypatch.setattr(
        "app.agents.text.duplicate_text_agent.compute_semantic_embeddings",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Offline test environment")),
    )

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    current_claims = {"uid": "user-a", "email": "usera@dataguard.ai", "name": "User A"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: dict(current_claims)

    with TestClient(app) as client:
        yield client, dirs, current_claims

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def test_phase_e_edge_cases_empty_unsupported_failed_and_override(phase_e_env):
    client, _dirs, _claims = phase_e_env

    # 1. Empty file -> rejected cleanly
    r_empty = client.post(
        "/api/evaluation/benchmark/upload",
        files={"corrupted_file": ("empty.csv", io.BytesIO(b""), "text/csv")},
    )
    assert r_empty.status_code == 400

    # 2. Header-only CSV (0 rows) -> rejected cleanly
    r_hdr = client.post(
        "/api/evaluation/benchmark/upload",
        files={"corrupted_file": ("hdr_only.csv", io.BytesIO(b"id,text,label\n"), "text/csv")},
    )
    assert r_hdr.status_code == 400

    # 3. Unsupported binary format (.exe) -> rejected cleanly
    r_exe = client.post(
        "/api/evaluation/benchmark/upload",
        files={"corrupted_file": ("malware.exe", io.BytesIO(b"MZ\x90\x00fakeexe"), "application/octet-stream")},
    )
    assert r_exe.status_code == 400

    # 4. Duplicate annotations -> rejected cleanly
    txt_csv = b"doc_id,text,label\nd1,hello world,ok\nd2,another line,ok\n"
    dup_anns = json.dumps([
        {"error_type": "missing_text", "row_number": 1, "field_name": "text"},
        {"error_type": "missing_text", "row_number": 1, "field_name": "text"},
    ])
    r_dup_ann = client.post(
        "/api/evaluation/benchmark/upload",
        data={"annotations_json": dup_anns},
        files={"corrupted_file": ("dup_ann.csv", io.BytesIO(txt_csv), "text/csv")},
    )
    assert r_dup_ann.status_code == 400

    # 5. Incorrect classification override via dataset_type_hint
    ambig_csv = (
        "id,speaker,utterance,timestamp,turn_number\n"
        "1,user,Hello assistant,2026-01-01T00:00:00Z,1\n"
        "2,assistant,Hi there,2026-01-01T00:00:05Z,2\n"
    ).encode("utf-8")
    r_hint = client.post(
        "/api/evaluation/benchmark/upload",
        data={"dataset_type_hint": "text"},
        files={"corrupted_file": ("override.csv", io.BytesIO(ambig_csv), "text/csv")},
    )
    assert r_hint.status_code == 201, r_hint.text
    assert r_hint.json()["benchmark"]["dataset_type"] == "text"

    # 6. Regression ML + Missing GT fallback + Failed agent does not corrupt prior runs
    rng = np.random.default_rng(11)
    n = 45
    x = rng.normal(20, 4, size=n)
    y = np.round(3.5 * x + 10.0 + rng.normal(0, 0.5, size=n), 2)
    reg_clean = pd.DataFrame({"id": range(1, n + 1), "x": np.round(x, 2), "score": y})
    reg_corr = reg_clean.copy()
    reg_corr.loc[2, "x"] = np.nan
    # Include an exact duplicate copy so safe_auto legitimately drops it without auto-imputing uncertain missing x
    reg_corr = pd.concat([reg_corr, reg_corr.iloc[[0]]], ignore_index=True)

    b_reg = client.post(
        "/api/evaluation/benchmark/upload",
        data={"name": "RegressionBench"},
        files={
            "clean_file": ("reg_clean.csv", io.BytesIO(reg_clean.to_csv(index=False).encode()), "text/csv"),
            "corrupted_file": ("reg_corr.csv", io.BytesIO(reg_corr.to_csv(index=False).encode()), "text/csv"),
        },
    )
    assert b_reg.status_code == 201
    r_reg = client.post(
        "/api/evaluation/run",
        json={"benchmark_id": b_reg.json()["benchmark"]["id"], "target_column": "score", "task_type": "regression"},
    )
    assert r_reg.status_code == 201, r_reg.text
    dreg = r_reg.json()
    assert dreg["model_performance_metrics"]["available"] is True
    assert dreg["model_performance_metrics"]["task_type"] == "regression"
    assert "mae" in dreg["model_performance_metrics"]["after_cleaning"]
    assert "rmse" in dreg["model_performance_metrics"]["after_cleaning"]
    assert "r2_score" in dreg["model_performance_metrics"]["after_cleaning"]


def test_phase_e_audio_multimodal_repeated_speaker_immutability_cleanup_and_acl(phase_e_env, monkeypatch):
    client, dirs, current_claims = phase_e_env

    # Audio + Transcripts multimodal bundle with repeated speaker_id="spk_shared"
    clean_zip = _make_zip({
        "audio/clip1.wav": _make_wav(440),
        "audio/clip2.wav": _make_wav(660),
        "meta.csv": b"audio_path,speaker_id,transcript,label\naudio/clip1.wav,spk_shared,Clean hello world,greeting\naudio/clip2.wav,spk_shared,Second valid clip,greeting\n",
    })
    corr_zip = _make_zip({
        "audio/clip1.wav": _make_wav(440),
        "audio/clip2.wav": _make_wav(660),
        "meta.csv": b"audio_path,speaker_id,transcript,label\naudio/clip1.wav,spk_shared,<b>Clean hello world</b>,greeting\naudio/clip2.wav,spk_shared,Second valid clip,greeting\n",
    })

    b_am = client.post(
        "/api/evaluation/benchmark/upload",
        data={"name": "AudioMultimodalE2E"},
        files={
            "clean_file": ("clean_am.zip", io.BytesIO(clean_zip), "application/zip"),
            "corrupted_file": ("corr_am.zip", io.BytesIO(corr_zip), "application/zip"),
        },
    )
    assert b_am.status_code == 201, b_am.text
    bench_id = b_am.json()["benchmark"]["id"]
    assert b_am.json()["benchmark"]["dataset_type"] == "multimodal"

    eval_hashes_before = _sha256_tree(dirs["evaluation"])
    assert len(eval_hashes_before) == 2  # corrupted + clean stored files

    r_am = client.post("/api/evaluation/run", json={"benchmark_id": bench_id})
    assert r_am.status_code == 201, r_am.text
    dam = r_am.json()
    eval_id = dam["id"]
    assert dam["dataset_type"] == "multimodal"
    assert dam["pipeline_name"] == "Audio-Multimodal Quality Detection Pipeline"
    # Verify repeated speaker_id="spk_shared" preserved both audio records cleanly
    assert dam["preservation_metrics"]["available"] is True
    assert dam["preservation_metrics"]["preserved_valid_rows"] == 2
    assert dam["preservation_metrics"]["unintended_deleted_rows_count"] == 0

    # Original benchmark files remain byte-for-byte immutable!
    assert _sha256_tree(dirs["evaluation"]) == eval_hashes_before

    # Ephemeral image/audio bundle dirs cleaned up after evaluation
    assert list(dirs["image"].iterdir()) == []
    assert list(dirs["audio"].iterdir()) == []

    # Failed subsequent run does NOT corrupt completed eval_id or existing benchmarks
    monkeypatch.setattr(
        "app.evaluation.adapters.AudioEvaluationAdapter.execute",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Simulated pipeline crash")),
    )
    aud_only = _make_zip({"a.wav": _make_wav(500)})
    b_fail = client.post(
        "/api/evaluation/benchmark/upload",
        files={"corrupted_file": ("fail_aud.zip", io.BytesIO(aud_only), "application/zip")},
    )
    assert b_fail.status_code == 201
    r_fail = client.post("/api/evaluation/run", json={"benchmark_id": b_fail.json()["benchmark"]["id"]})
    assert r_fail.status_code == 201
    assert r_fail.json()["status"] == "failed"

    # Existing completed evaluation remains intact & readable
    r_ok = client.get(f"/api/evaluation/{eval_id}")
    assert r_ok.status_code == 200 and r_ok.json()["status"] == "completed"

    # User ownership & ACL isolation: switch to User B -> User A's benchmark & evaluation return 404
    current_claims.update({"uid": "user-b", "email": "userb@dataguard.ai", "name": "User B"})
    assert client.get("/api/evaluation/benchmarks").json() == []
    assert client.get(f"/api/evaluation/benchmarks/{bench_id}").status_code == 404
    assert client.get(f"/api/evaluation/{eval_id}").status_code == 404
    assert client.get(f"/api/evaluation/{eval_id}/status").status_code == 404
    assert client.get(f"/api/evaluation/{eval_id}/report").status_code == 404
    assert client.post("/api/evaluation/run", json={"benchmark_id": bench_id}).status_code == 404


def test_phase_e_full_lifecycle_clean_apply_undo_separation(phase_e_env):
    client, dirs, _claims = phase_e_env

    # Upload a tabular dataset directly through /datasets/upload & verify separate cleaned export + immutability
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "age": [25, None, 35, 40],
            "city": ["NYC", "LA", " nyc ", "LA"],
        }
    )
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("e2e_tab.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")},
    )
    assert up.status_code in (200, 201), up.text
    ds_id = up.json()["dataset"]["id"]
    orig_hashes = _sha256_tree(dirs["uploads"])

    ev = client.post(
        "/api/evaluation/run",
        json={"dataset_id": ds_id, "source_dataset_type": "tabular", "auto_apply_mode": "safe_auto"},
    )
    assert ev.status_code == 201, ev.text
    ev_data = ev.json()
    assert ev_data["cleaned_export_id"] is not None
    assert _sha256_tree(dirs["uploads"]) == orig_hashes
    assert len(list(dirs["cleaned"].glob("*"))) >= 1

    # Also test full Text dataset lifecycle: upload -> analyze -> approve -> apply -> undo -> history -> evaluate
    txt_csv = (
        "doc_id,text,label\n"
        "1,<b>Great product review</b>,pos\n"
        "2,Normal second review,pos\n"
    ).encode("utf-8")
    t_up = client.post(
        "/api/text-datasets/upload",
        files={"file": ("e2e_txt.csv", io.BytesIO(txt_csv), "text/csv")},
    )
    assert t_up.status_code in (200, 201), t_up.text
    tds_id = t_up.json()["id"]
    text_hashes = _sha256_tree(dirs["text"])

    t_an = client.post(f"/api/text-datasets/{tds_id}/analyze", json={})
    assert t_an.status_code in (200, 202), t_an.text
    trun_id = t_an.json()["id"]

    t_res = client.get(f"/api/text-analysis/{trun_id}/results")
    assert t_res.status_code == 200
    suggs = t_res.json().get("suggestions") or []
    assert len(suggs) >= 1
    first_sugg_id = suggs[0]["id"]

    dec = client.post(f"/api/text-suggestions/{first_sugg_id}/decision", json={"decision": "approved"})
    assert dec.status_code == 200, dec.text

    app_res = client.post(f"/api/text-analysis/{trun_id}/apply-corrections")
    assert app_res.status_code == 200, app_res.text

    undo_res = client.post(f"/api/text-analysis/{trun_id}/undo", json={"notes": "Revert Phase E test"})
    assert undo_res.status_code == 200, undo_res.text

    hist_res = client.get(f"/api/text-analysis/{trun_id}/history")
    assert hist_res.status_code == 200
    assert len(hist_res.json().get("decision_logs") or []) >= 3

    # Run evaluation directly against text dataset_id & source_dataset_type and confirm original file untouched
    ev_txt = client.post(
        "/api/evaluation/run",
        json={"dataset_id": tds_id, "source_dataset_type": "text"},
    )
    assert ev_txt.status_code == 201, ev_txt.text
    assert ev_txt.json()["dataset_type"] == "text"
    assert _sha256_tree(dirs["text"]) == text_hashes
