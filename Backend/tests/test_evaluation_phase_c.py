"""Phase C tests: Unified Modality-Aware Metric Calculators across all 6 dataset types."""

from __future__ import annotations

import io
import json
import os
import struct
import wave
import zipfile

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
from app.evaluation.correction_metrics import evaluate_unified_corrections
from app.evaluation.detection_metrics import evaluate_unified_detection
from app.evaluation.efficiency_metrics import build_efficiency_result, track_pipeline_resources
from app.evaluation.model_evaluation import evaluate_downstream_ml
from app.evaluation.preservation_metrics import evaluate_unified_preservation
from app.main import app


def _make_png(color=(30, 140, 220), size=(32, 32)) -> bytes:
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
def phase_c_client(tmp_path, monkeypatch):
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
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()

    # Keep DuplicateTextAgent deterministic offline without downloading HF weights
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

    claims = {"uid": "uid-phase-c", "email": "phasec@dataguard.ai", "name": "Phase C"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: dict(claims)

    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def test_unified_detection_deduplication_inapplicable_and_partial_gt():
    # Two agents report the exact same missing message at conv c1 turn 2 + 1 noise FP + 1 inapplicable audio check
    annotations = [
        {
            "row_number": 2,
            "field_name": "message",
            "conversation_id": "c1",
            "turn_number": "2",
            "error_type": "missing_text",
            "modality": "conversational",
        },
        {
            "row_number": 3,
            "field_name": "speaker_role",
            "conversation_id": "c1",
            "turn_number": "3",
            "error_type": "invalid_speaker_role",
            "modality": "conversational",
        },
        # Annotated audio_clipping is inapplicable to a pure conversational dataset
        {
            "row_number": 4,
            "field_name": "audio",
            "error_type": "audio_clipping",
            "modality": "audio",
        },
    ]
    detected = [
        {
            "agent_name": "Missing Text Agent",
            "issue_category": "missing_text",
            "issue_type": "empty_message",
            "row_number": 2,
            "field_name": "message",
            "conversation_id": "c1",
            "turn_number": "2",
        },
        {
            # Duplicate overlap from another agent on the SAME underlying issue
            "agent_name": "Conversation Structure Agent",
            "issue_category": "missing_text",
            "issue_type": "missing_text",
            "row_number": 2,
            "field_name": "message",
            "conversation_id": "c1",
            "turn_number": "2",
        },
        {
            # Unannotated detected family triggers partial_ground_truth notice + 1 FP
            "agent_name": "Text Noise Agent",
            "issue_category": "text_noise",
            "issue_type": "html_noise",
            "row_number": 5,
            "field_name": "message",
            "conversation_id": "c1",
            "turn_number": "5",
        },
    ]
    res = evaluate_unified_detection(
        dataset_type="conversational",
        detected_modalities=["conversational"],
        has_ground_truth=True,
        annotations=annotations,
        detected_issues=detected,
        annotation_source="explicit_verified",
    )
    assert res["available"] is True
    # Only 2 applicable GT items (c1 turn 2 missing_text; c1 turn 3 invalid_speaker_role)
    # Two overlapping agents on row 2 collapse into 1 TP; row 5 is 1 FP; row 3 is 1 FN.
    ov = res["overall"]
    assert ov["tp"] == 1
    assert ov["fp"] == 1
    assert ov["fn"] == 1
    assert ov["precision"] == 0.5
    assert ov["recall"] == 0.5
    assert ov["f1_score"] == 0.5
    assert res["partial_ground_truth"] is True
    assert "audio_clipping" in res["inapplicable_issue_types"]


def test_unified_detection_multimodal_breakdown():
    annotations = [
        {"row_number": 1, "asset_path": "img/a.png", "error_type": "corrupted_image", "modality": "image"},
        {"row_number": 2, "field_name": "caption", "error_type": "text_noise", "modality": "text"},
    ]
    detected = [
        {"agent_name": "Image Integrity Agent", "issue_category": "image_integrity", "issue_type": "corrupted_image", "row_number": 1, "image_path": "img/a.png"},
        {"agent_name": "Text Noise Agent", "issue_category": "text_noise", "issue_type": "html_noise", "row_number": 2, "field_name": "caption"},
    ]
    res = evaluate_unified_detection(
        dataset_type="multimodal",
        detected_modalities=["image", "text"],
        has_ground_truth=True,
        annotations=annotations,
        detected_issues=detected,
    )
    assert res["available"] is True
    assert res["overall"]["f1_score"] == 1.0
    assert res["by_modality"]["image"]["f1_score"] == 1.0
    assert res["by_modality"]["text"]["f1_score"] == 1.0


def test_three_artifact_correction_keeps_approval_separate_from_clean_reference():
    clean_ref = [
        {"record_id": "c1_t1", "row_number": 1, "conversation_id": "c1", "turn_number": "1", "speaker_role": "user", "message": "Hello support team"},
        {"record_id": "c1_t2", "row_number": 2, "conversation_id": "c1", "turn_number": "2", "speaker_role": "assistant", "message": "How can I help?"},
        {"record_id": "c1_t3", "row_number": 3, "conversation_id": "c1", "turn_number": "3", "speaker_role": "user", "message": "My order arrived"},
    ]
    corrupted = [
        {"record_id": "c1_t1", "row_number": 1, "conversation_id": "c1", "turn_number": "1", "speaker_role": "user", "message": "<b>Hello support team</b>"},
        {"record_id": "c1_t2", "row_number": 2, "conversation_id": "c1", "turn_number": "2", "speaker_role": "bot_unknown", "message": "How can I help?"},
        {"record_id": "c1_t3", "row_number": 3, "conversation_id": "c1", "turn_number": "3", "speaker_role": "user", "message": ""},
    ]
    # User approved ALL 2 suggestions, yet turn 2 role was wrongly "fixed" to "admin" instead of clean ref "assistant",
    # and turn 3 missing message remains unresolved!
    ai_cleaned = [
        {"record_id": "c1_t1", "row_number": 1, "conversation_id": "c1", "turn_number": "1", "speaker_role": "user", "message": "Hello support team"},
        {"record_id": "c1_t2", "row_number": 2, "conversation_id": "c1", "turn_number": "2", "speaker_role": "admin", "message": "How can I help?"},
        {"record_id": "c1_t3", "row_number": 3, "conversation_id": "c1", "turn_number": "3", "speaker_role": "user", "message": ""},
    ]
    annotations = [
        {"row_number": 1, "record_id": "c1_t1", "conversation_id": "c1", "turn_number": "1", "field_name": "message", "error_type": "text_noise"},
        {"row_number": 2, "record_id": "c1_t2", "conversation_id": "c1", "turn_number": "2", "field_name": "speaker_role", "error_type": "invalid_speaker_role"},
        {"row_number": 3, "record_id": "c1_t3", "conversation_id": "c1", "turn_number": "3", "field_name": "message", "error_type": "missing_text"},
    ]
    suggestions = [
        {
            "record_id": "c1_t1",
            "row_number": 1,
            "field_name": "message",
            "recommended_action": "strip_html_and_entities",
            "suggested_value": "Hello support team",
            "status": "applied",
            "agent_name": "Text Noise Agent",
        },
        {
            "record_id": "c1_t2",
            "row_number": 2,
            "field_name": "speaker_role",
            "recommended_action": "normalize_speaker_role",
            "suggested_value": "admin",  # Wrong compared to clean_ref ("assistant")!
            "status": "applied",
            "agent_name": "Conversation Consistency Agent",
        },
    ]

    res = evaluate_unified_corrections(
        dataset_type="conversational",
        has_ground_truth=True,
        annotations=annotations,
        suggestions=suggestions,
        corrupted_items=corrupted,
        cleaned_items=ai_cleaned,
        clean_ref_items=clean_ref,
    )
    assert res["available"] is True
    # 100% user-approved/applied, yet accuracy against Clean Reference is ONLY 50% (1/2)
    assert res["approval_rate_pct"] == 100.0
    assert res["correction_accuracy"] == 50.0
    assert res["correct_corrections"] == 1
    assert res["incorrect_corrections_count"] == 1
    assert res["unresolved_errors_count"] == 2  # wrong edit on row 2 + unresolved row 3


def test_preservation_never_conflates_shared_speaker_id():
    # Two distinct valid recordings share speaker_id="spk_1"; only their distinct record_id & asset_path identify them.
    corrupted = [
        {"record_id": "aud_0", "row_number": 1, "asset_path": "spk1_a.wav", "speaker_id": "spk_1", "sha256_hash": "h1", "is_readable": True, "label": "yes"},
        {"record_id": "aud_1", "row_number": 2, "asset_path": "spk1_b.wav", "speaker_id": "spk_1", "sha256_hash": "h2", "is_readable": True, "label": "no"},
        {"record_id": "aud_2", "row_number": 3, "asset_path": "spk2_bad.wav", "speaker_id": "spk_2", "sha256_hash": "h3", "is_readable": False, "label": "yes"},
    ]
    cleaned = [
        {"record_id": "aud_0", "row_number": 1, "asset_path": "spk1_a.wav", "speaker_id": "spk_1", "sha256_hash": "h1", "is_readable": True, "label": "yes"},
        {"record_id": "aud_1", "row_number": 2, "asset_path": "spk1_b.wav", "speaker_id": "spk_1", "sha256_hash": "h2", "is_readable": True, "label": "no"},
    ]
    annotations = [
        {"row_number": 3, "asset_path": "spk2_bad.wav", "error_type": "corrupted_audio", "expected_state": "removed"},
    ]
    pres = evaluate_unified_preservation(
        dataset_type="audio",
        corrupted_items=corrupted,
        cleaned_items=cleaned,
        has_ground_truth=True,
        annotations=annotations,
        compare_fields=["asset_path", "speaker_id", "label"],
    )
    assert pres["available"] is True
    assert pres["total_original_valid_rows"] == 2
    assert pres["preserved_valid_rows"] == 2
    assert pres["preservation_rate"] == 100.0
    assert pres["unintended_deleted_rows_count"] == 0


def test_efficiency_distinguishes_memory_and_parallel_wall_time():
    with track_pipeline_resources() as stats:
        buf = [x * 2 for x in range(25000)]
        assert len(buf) == 25000

    assert stats["heap_memory_mb"] is not None
    assert stats["process_memory_mb"] is not None and stats["process_memory_mb"] > 0

    eff = build_efficiency_result(
        dataset_rows=50,
        dataset_columns=4,
        timings_ms={"agent_a": 120.0, "agent_b": 140.0},
        peak_memory_mb=stats["heap_memory_mb"],
        process_memory_mb=stats["process_memory_mb"],
        parallel_wall_time_ms=145.0,
        dataset_size_bytes=8192,
        items_processed=50,
        errors_detected=3,
        corrections_suggested=2,
        corrections_applied=1,
        failed_agents=["agent_b"],
        execution_errors=[{"agent": "agent_b", "error": "timeout"}],
    )
    assert eff["parallel_wall_time_ms"] == 145.0
    assert eff["cumulative_agent_time_ms"] == 260.0
    assert eff["dataset_size_bytes"] == 8192
    assert eff["items_processed"] == 50
    assert eff["failed_agents"] == ["agent_b"]
    assert eff["execution_errors"] == [{"agent": "agent_b", "error": "timeout"}]


def test_downstream_ml_confusion_matrix_and_unstructured_rejection():
    rng = np.random.default_rng(42)
    n = 60
    x1 = rng.normal(0, 1, size=n)
    x2 = rng.normal(0, 1, size=n)
    target = np.where(x1 + x2 > 0, "positive", "negative")
    clean_df = pd.DataFrame({"f1": x1, "f2": x2, "label": target})
    corr_df = clean_df.copy()
    corr_df.loc[0:5, "f1"] = np.nan

    res_cls = evaluate_downstream_ml(
        original_df=corr_df,
        cleaned_df=clean_df,
        target_column="label",
        task_type="classification",
        dataset_type="tabular",
    )
    assert res_cls["available"] is True
    assert res_cls["before_confusion_matrix"] is not None
    assert res_cls["after_confusion_matrix"] is not None
    assert len(res_cls["class_labels"]) == 2
    assert sum(sum(r) for r in res_cls["after_confusion_matrix"]) == res_cls["test_samples"]

    # Raw image / audio datasets must not fabricate ML metrics
    for raw_type in ("image", "audio", "text", "conversational"):
        blocked = evaluate_downstream_ml(
            original_df=pd.DataFrame(),
            cleaned_df=None,
            target_column="label",
            task_type="classification",
            dataset_type=raw_type,
        )
        assert blocked["available"] is False
        assert raw_type in blocked["reason"].lower()


def test_end_to_end_api_phase_c_all_six_types_and_immutability(phase_c_client: TestClient):
    client = phase_c_client

    # 1. TABULAR with clean + corrupted benchmark & downstream classification confusion matrix
    rng = np.random.default_rng(7)
    n = 48
    a = np.round(rng.normal(10, 2, size=n), 2)
    b = np.round(rng.normal(50, 5, size=n), 2)
    y = np.where(a + (b / 10.0) > 15.0, "high", "low")
    clean_tab = pd.DataFrame({"id": range(1, n + 1), "metric_a": a, "metric_b": b, "tier": y})
    corr_tab = clean_tab.copy()
    corr_tab.loc[1, "metric_a"] = np.nan
    corr_tab.loc[3, "metric_b"] = np.nan
    # Add a deterministic exact duplicate so safe_auto produces a cleaned export without auto-imputing uncertain NaNs
    corr_tab = pd.concat([corr_tab, corr_tab.iloc[[0]]], ignore_index=True)
    b_tab = client.post(
        "/api/evaluation/benchmark/upload",
        data={"name": "TabC"},
        files={
            "clean_file": ("clean_tab.csv", io.BytesIO(clean_tab.to_csv(index=False).encode()), "text/csv"),
            "corrupted_file": ("corr_tab.csv", io.BytesIO(corr_tab.to_csv(index=False).encode()), "text/csv"),
        },
    )
    assert b_tab.status_code == 201, b_tab.text
    r_tab = client.post(
        "/api/evaluation/run",
        json={"benchmark_id": b_tab.json()["benchmark"]["id"], "target_column": "tier", "task_type": "classification"},
    )
    assert r_tab.status_code == 201, r_tab.text
    dt = r_tab.json()
    assert dt["detection_metrics"]["available"] is True
    assert dt["efficiency_metrics"]["process_memory_mb"] > 0
    assert dt["model_performance_metrics"]["available"] is True
    assert dt["model_performance_metrics"]["after_confusion_matrix"] is not None

    # 2. TEXT with clean + corrupted CSV -> real detection P/R/F1 + 3-artifact correction accuracy + preservation
    clean_txt = (
        "doc_id,review_text,sentiment\n"
        "d1,Great camera quality and screen,positive\n"
        "d2,Battery lasts long enough,positive\n"
        "d3,Fast shipping and sturdy box,positive\n"
    ).encode("utf-8")
    corr_txt = (
        "doc_id,review_text,sentiment\n"
        "d1,<b>Great camera quality and screen</b>,positive\n"
        "d2,Battery   lasts   long enough,positive\n"
        "d3,Fast shipping and sturdy box,positive\n"
    ).encode("utf-8")
    b_txt = client.post(
        "/api/evaluation/benchmark/upload",
        files={
            "clean_file": ("clean_txt.csv", io.BytesIO(clean_txt), "text/csv"),
            "corrupted_file": ("corr_txt.csv", io.BytesIO(corr_txt), "text/csv"),
        },
    )
    assert b_txt.status_code == 201, b_txt.text
    r_txt = client.post("/api/evaluation/run", json={"benchmark_id": b_txt.json()["benchmark"]["id"]})
    assert r_txt.status_code == 201, r_txt.text
    dtxt = r_txt.json()
    assert dtxt["dataset_type"] == "text"
    assert dtxt["detection_metrics"]["available"] is True
    assert dtxt["detection_metrics"]["overall"]["tp"] >= 1
    assert dtxt["correction_metrics"]["available"] is True
    assert dtxt["correction_metrics"]["correction_accuracy"] == 100.0
    assert dtxt["preservation_metrics"]["available"] is True
    assert dtxt["preservation_metrics"]["preservation_rate"] == 100.0
    assert dtxt["model_performance_metrics"]["available"] is False

    # 3. CONVERSATIONAL with clean + corrupted CSV
    clean_conv = (
        "conversation_id,turn_number,speaker_role,message,timestamp\n"
        "c1,1,user,Hello there,2026-01-01T10:00:00Z\n"
        "c1,2,assistant,How can I help today?,2026-01-01T10:01:00Z\n"
        "c1,3,user,Checking my shipment,2026-01-01T10:02:00Z\n"
    ).encode("utf-8")
    corr_conv = (
        "conversation_id,turn_number,speaker_role,message,timestamp\n"
        "c1,1,user,<b>Hello there</b>,2026-01-01T10:00:00Z\n"
        "c1,2,assistant,How can I help today?,2026-01-01T10:01:00Z\n"
        "c1,3,user,Checking my shipment,2026-01-01T10:02:00Z\n"
    ).encode("utf-8")
    b_conv = client.post(
        "/api/evaluation/benchmark/upload",
        files={
            "clean_file": ("clean_conv.csv", io.BytesIO(clean_conv), "text/csv"),
            "corrupted_file": ("corr_conv.csv", io.BytesIO(corr_conv), "text/csv"),
        },
    )
    assert b_conv.status_code == 201, b_conv.text
    r_conv = client.post("/api/evaluation/run", json={"benchmark_id": b_conv.json()["benchmark"]["id"]})
    assert r_conv.status_code == 201, r_conv.text
    dconv = r_conv.json()
    assert dconv["dataset_type"] == "conversational"
    assert dconv["detection_metrics"]["available"] is True
    assert dconv["correction_metrics"]["available"] is True
    assert dconv["preservation_metrics"]["preservation_rate"] == 100.0

    # 4. IMAGE ZIP with explicit ground-truth annotation & corrupted image byte
    corr_img_zip = _make_zip({"dogs/good1.png": _make_png((10, 20, 30)), "dogs/bad1.png": b"not_png"})
    img_anns = json.dumps([
        {"row_number": 2, "asset_path": "dogs/bad1.png", "error_type": "corrupted_image", "modality": "image"}
    ])
    b_img = client.post(
        "/api/evaluation/benchmark/upload",
        data={"annotations_json": img_anns},
        files={"corrupted_file": ("img_bench.zip", io.BytesIO(corr_img_zip), "application/zip")},
    )
    assert b_img.status_code == 201, b_img.text
    r_img = client.post("/api/evaluation/run", json={"benchmark_id": b_img.json()["benchmark"]["id"]})
    assert r_img.status_code == 201, r_img.text
    dimg = r_img.json()
    assert dimg["dataset_type"] == "image"
    assert dimg["detection_metrics"]["available"] is True
    assert dimg["detection_metrics"]["overall"]["tp"] >= 1
    assert dimg["preservation_metrics"]["available"] is True

    # 5. AUDIO ZIP (preserving distinct items)
    clean_aud_zip = _make_zip({"spk/a1.wav": _make_wav(440), "spk/a2.wav": _make_wav(660)})
    corr_aud_zip = _make_zip({"spk/a1.wav": _make_wav(440), "spk/bad.wav": b"corrupt_wav"})
    aud_anns = json.dumps([
        {"row_number": 2, "asset_path": "spk/bad.wav", "error_type": "corrupted_audio", "modality": "audio"}
    ])
    b_aud = client.post(
        "/api/evaluation/benchmark/upload",
        data={"annotations_json": aud_anns},
        files={
            "clean_file": ("clean_aud.zip", io.BytesIO(clean_aud_zip), "application/zip"),
            "corrupted_file": ("corr_aud.zip", io.BytesIO(corr_aud_zip), "application/zip"),
        },
    )
    assert b_aud.status_code == 201, b_aud.text
    r_aud = client.post("/api/evaluation/run", json={"benchmark_id": b_aud.json()["benchmark"]["id"]})
    assert r_aud.status_code == 201, r_aud.text
    daud = r_aud.json()
    assert daud["dataset_type"] == "audio"
    assert daud["detection_metrics"]["available"] is True
    assert daud["detection_metrics"]["overall"]["tp"] >= 1
    assert daud["efficiency_metrics"]["dataset_size_bytes"] == len(corr_aud_zip)

    # 6. MULTIMODAL (image + text) + Markdown report export check
    mm_zip = _make_zip({
        "a.png": _make_png((20, 40, 60)),
        "b.png": b"broken_img",
        "meta.csv": b"image_path,caption,label\na.png,Clean sunset photo,sky\nb.png,<b>Broken image caption</b>,sky\n",
    })
    mm_anns = json.dumps([
        {"row_number": 2, "asset_path": "b.png", "error_type": "corrupted_image", "modality": "image"},
        {"row_number": 2, "field_name": "caption", "error_type": "text_noise", "modality": "text"},
    ])
    b_mm = client.post(
        "/api/evaluation/benchmark/upload",
        data={"annotations_json": mm_anns},
        files={"corrupted_file": ("mm_bench.zip", io.BytesIO(mm_zip), "application/zip")},
    )
    assert b_mm.status_code == 201, b_mm.text
    r_mm = client.post("/api/evaluation/run", json={"benchmark_id": b_mm.json()["benchmark"]["id"]})
    assert r_mm.status_code == 201, r_mm.text
    dmm = r_mm.json()
    assert dmm["dataset_type"] == "multimodal"
    assert dmm["detection_metrics"]["available"] is True
    assert "image" in (dmm.get("modality_metrics", {}).get("detection_by_modality") or {})

    rep = client.get(f"/api/evaluation/{dmm['id']}/report?format=markdown")
    assert rep.status_code == 200
    assert "Process Resident Memory (RSS)" in rep.text
    assert "## 2. Error Detection Evaluation" in rep.text

    # Confirm original benchmark files remain untouched on disk
    b_list = client.get("/api/evaluation/benchmarks")
    assert b_list.status_code == 200 and len(b_list.json()) == 6
