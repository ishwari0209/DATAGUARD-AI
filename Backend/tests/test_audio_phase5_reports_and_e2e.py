"""Phase 5 tests: Complete Audio Workflow E2E, Nested Folder Export, Streaming & Quality Reports."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Generator

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app


def _tone(duration_s: float = 1.0, sr: int = 16000, freq: float = 440.0, amp: float = 0.30) -> bytes:
    n = int(round(duration_s * sr))
    t = np.linspace(0.0, duration_s, n, endpoint=False)
    sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV")
    return buf.getvalue()


def _make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


@pytest.fixture()
def phase5_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[dict, None, None]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    for key, attr in (
        ("upload", "UPLOAD_DIR"),
        ("text", "TEXT_UPLOAD_DIR"),
        ("image", "IMAGE_UPLOAD_DIR"),
        ("audio", "AUDIO_UPLOAD_DIR"),
        ("pending", "PENDING_UPLOAD_DIR"),
        ("cleaned", "CLEANED_DIR"),
    ):
        d = tmp_path / key
        d.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(get_settings(), attr, str(d))

    claims = {"uid": "audio-p5-uid", "email": "audio-p5@dataguard.ai", "name": "Audio Phase5"}

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: dict(claims)
    try:
        with TestClient(app) as client:
            yield {"client": client, "audio_dir": tmp_path / "audio"}
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_complete_audio_e2e_upload_to_reports_and_nested_cleaned_zip(phase5_env: dict) -> None:
    client: TestClient = phase5_env["client"]
    audio_dir: Path = phase5_env["audio_dir"]

    clean_a = _tone(1.0, 16000, 440.0, amp=0.30)
    clean_b = _tone(1.0, 16000, 880.0, amp=0.28)
    quiet_8k = _tone(1.0, 8000, 1200.0, amp=0.015)

    zip_bytes = _make_zip(
        {
            "speaker_01/session_a/clean_a.wav": clean_a,
            "speaker_01/session_a/dup_a.wav": clean_a,
            "speaker_02/session_b/clean_b.wav": clean_b,
            "speaker_02/session_b/quiet_8k.wav": quiet_8k,
        }
    )
    orig_sha = hashlib.sha256(zip_bytes).hexdigest()

    # 1. Upload & classify
    up = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("nested_speech.zip", zip_bytes, "application/zip")},
    )
    assert up.status_code == 201
    pending_id = up.json()["pending_id"]
    cls_res = client.get(f"/api/datasets/unified/{pending_id}/status").json()
    assert cls_res["detected_type"] == "audio"

    # 2. Confirm
    conf = client.post(f"/api/datasets/unified/{pending_id}/confirm", json={"confirmed_type": "audio"})
    assert conf.status_code == 201
    dataset_id = conf.json()["dataset_id"]

    # 3. Preview & audio stream endpoint
    prev = client.get(f"/api/audio-datasets/{dataset_id}/preview").json()
    assert prev["total_records"] == 4
    first_rec_id = prev["records"][0]["record_id"]
    stream_resp = client.get(f"/api/audio-datasets/{dataset_id}/records/{first_rec_id}/audio")
    assert stream_resp.status_code == 200
    assert len(stream_resp.content) > 100

    # 4. Analyze
    run_id = client.post(f"/api/audio-datasets/{dataset_id}/analyze").json()["id"]
    res = client.get(f"/api/audio-analysis/{run_id}/results").json()
    assert res["run"]["status"] == "completed"
    assert res["overview"]["severity_counts"]["high"] >= 1
    assert res["overview"]["healthy_records"] >= 1
    assert res["overview"]["exact_duplicate_count"] == 1

    # 5. Approve fixes & apply
    suggs = res["suggestions"]
    dup_s = next(s for s in suggs if s["issue_type"] == "exact_audio_duplicate")
    vol_s = next(s for s in suggs if s["issue_type"] == "abnormal_low_volume")
    sr_s = next(s for s in suggs if s["issue_type"] == "inconsistent_sample_rate")

    bulk = client.post(
        f"/api/audio-analysis/{run_id}/suggestions/bulk-decision",
        json={"suggestion_ids": [dup_s["id"], vol_s["id"], sr_s["id"]], "decision": "approved"},
    )
    assert bulk.status_code == 200
    assert bulk.json()["updated_count"] == 3

    applied = client.post(f"/api/audio-analysis/{run_id}/apply-corrections").json()
    assert applied["applied_count"] == 3
    assert applied["quality_evaluation"]["after"]["overall_score"] > applied["quality_evaluation"]["before"]["overall_score"]

    # 6. Download cleaned ZIP & verify folder structure preserved
    dl = client.get(f"/api/audio-analysis/{run_id}/cleaned/download")
    assert dl.status_code == 200
    with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
        names = set(zf.namelist())
        assert "speaker_01/session_a/clean_a.wav" in names
        assert "speaker_01/session_a/dup_a.wav" not in names
        assert "speaker_02/session_b/clean_b.wav" in names
        assert "speaker_02/session_b/quiet_8k.wav" in names

    # 7. Download JSON & CSV Quality Reports
    rep_json_resp = client.get(f"/api/audio-analysis/{run_id}/report/download?format=json")
    assert rep_json_resp.status_code == 200
    report = json.loads(rep_json_resp.text)
    assert report["dataset"]["filename"] == "nested_speech.zip"
    assert report["quality_evaluation"]["before"]["overall_score"] is not None
    assert report["quality_evaluation"]["after"]["overall_score"] > report["quality_evaluation"]["before"]["overall_score"]
    assert len(report["correction_history"]) == 1
    assert len(report["decision_logs"]) >= 3
    assert len(report["issues"]) >= 3

    rep_csv_resp = client.get(f"/api/audio-analysis/{run_id}/report/download?format=csv")
    assert rep_csv_resp.status_code == 200
    rows = list(csv.reader(io.StringIO(rep_csv_resp.text)))
    assert rows[0][0] == "issue_id"
    assert len(rows) >= 4

    # 8. Original ZIP file remains byte-for-byte untouched
    raw_zips = list(audio_dir.glob("*/raw/*.zip"))
    assert len(raw_zips) == 1
    assert hashlib.sha256(raw_zips[0].read_bytes()).hexdigest() == orig_sha
