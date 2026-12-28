"""Phase A tests: Modality-Aware Benchmark Validation, Ground-Truth Schemas & Additive Models."""

from __future__ import annotations

import io
import json
import os
import struct
import wave
import zipfile

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.evaluation.benchmark_manager import parse_annotations_payload
from app.evaluation.schemas import (
    BenchmarkRead,
    EvaluationRunRead,
    GroundTruthAnnotation,
)
from app.main import app
from app.models.evaluation import EvaluationBenchmark, EvaluationRun


def _make_png_bytes(color: tuple[int, int, int] = (20, 120, 220), size: tuple[int, int] = (32, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_wav_bytes(freq_hz: int = 440, duration_ms: int = 120, sample_rate: int = 8000) -> bytes:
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


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


@pytest.fixture()
def phase_a_client(tmp_path, monkeypatch):
    for key, env_name in (
        ("uploads", "UPLOAD_DIR"),
        ("cleaned", "CLEANED_DIR"),
        ("evaluation", "EVALUATION_DIR"),
    ):
        d = tmp_path / key
        d.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(env_name, str(d))
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()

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

    claims = {"uid": "uid-phase-a", "email": "phasea@dataguard.ai", "name": "Phase A"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: dict(claims)

    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def test_benchmark_upload_supports_all_six_dataset_types_and_auto_derives_gt(phase_a_client: TestClient):
    client = phase_a_client

    # 1. TABULAR
    clean_tab = (
        "emp_id,age,salary\n"
        "101,30,50000\n"
        "102,35,60000\n"
        "103,40,70000\n"
    ).encode("utf-8")
    corr_tab = (
        "emp_id,age,salary\n"
        "101,,50000\n"
        "102,35,999999\n"
        "103,40,70000\n"
    ).encode("utf-8")
    res_tab = client.post(
        "/api/evaluation/benchmark/upload",
        files={
            "corrupted_file": ("tab_corr.csv", io.BytesIO(corr_tab), "text/csv"),
            "clean_file": ("tab_clean.csv", io.BytesIO(clean_tab), "text/csv"),
        },
        data={"name": "Tabular Bench"},
    )
    assert res_tab.status_code == 201, res_tab.text
    b_tab = res_tab.json()["benchmark"]
    assert b_tab["dataset_type"] == "tabular"
    assert b_tab["annotation_source"] == "auto_derived"
    assert b_tab["corrupted_dataset_id"] is not None

    # 2. TEXT
    clean_txt = (
        "doc_id,review_text,sentiment\n"
        "d1,This product exceeded my expectations with great build quality,positive\n"
        "d2,Fast shipping and helpful customer service experience,positive\n"
        "d3,The battery life drains slightly faster than advertised,negative\n"
    ).encode("utf-8")
    corr_txt = (
        "doc_id,review_text,sentiment\n"
        "d1,<b>This product exceeded my expectations</b> with great build quality,positive\n"
        "d2,,positive\n"
        "d3,The battery life drains slightly faster than advertised,positive\n"
    ).encode("utf-8")
    res_txt = client.post(
        "/api/evaluation/benchmark/upload",
        files={
            "corrupted_file": ("txt_corr.csv", io.BytesIO(corr_txt), "text/csv"),
            "clean_file": ("txt_clean.csv", io.BytesIO(clean_txt), "text/csv"),
        },
        data={"name": "Text Bench"},
    )
    assert res_txt.status_code == 201, res_txt.text
    b_txt = res_txt.json()["benchmark"]
    assert b_txt["dataset_type"] == "text"
    assert b_txt["annotation_source"] == "auto_derived"
    assert b_txt["corrupted_dataset_id"] is None
    assert res_txt.json()["annotations_count"] >= 3

    # 3. CONVERSATIONAL
    clean_conv = (
        "conversation_id,turn_number,speaker_role,message\n"
        "c1,1,user,Hello I need to reset my password\n"
        "c1,2,assistant,Sure click Forgot Password on login\n"
        "c2,1,user,Where is my invoice?\n"
        "c2,2,assistant,Your invoice is in Billing Settings\n"
    ).encode("utf-8")
    corr_conv = (
        "conversation_id,turn_number,speaker_role,message\n"
        "c1,1,user,Hello I need to reset my password\n"
        "c1,2,bot_invalid,\n"
        ",1,user,Where is my invoice?\n"
        "c2,2,assistant,Your invoice is in Billing Settings\n"
    ).encode("utf-8")
    res_conv = client.post(
        "/api/evaluation/benchmark/upload",
        files={
            "corrupted_file": ("conv_corr.csv", io.BytesIO(corr_conv), "text/csv"),
            "clean_file": ("conv_clean.csv", io.BytesIO(clean_conv), "text/csv"),
        },
        data={"name": "Conversational Bench"},
    )
    assert res_conv.status_code == 201, res_conv.text
    b_conv = res_conv.json()["benchmark"]
    assert b_conv["dataset_type"] == "conversational"
    assert b_conv["annotation_source"] == "auto_derived"
    detail_conv = client.get(f"/api/evaluation/benchmarks/{b_conv['id']}").json()
    conv_types = {a["error_type"] for a in detail_conv["ground_truth_annotations"]}
    assert "empty_message" in conv_types
    assert "invalid_speaker_role" in conv_types
    assert "missing_conversation_id" in conv_types

    # 4. IMAGE
    png1 = _make_png_bytes((10, 20, 30))
    png2 = _make_png_bytes((200, 30, 40))
    clean_img_zip = _make_zip_bytes({"images/a.png": png1, "images/b.png": png2})
    corr_img_zip = _make_zip_bytes({"images/a.png": png1, "images/b.png": b"not_a_valid_png_binary"})
    res_img = client.post(
        "/api/evaluation/benchmark/upload",
        files={
            "corrupted_file": ("img_corr.zip", io.BytesIO(corr_img_zip), "application/zip"),
            "clean_file": ("img_clean.zip", io.BytesIO(clean_img_zip), "application/zip"),
        },
        data={"name": "Image Bench"},
    )
    assert res_img.status_code == 201, res_img.text
    b_img = res_img.json()["benchmark"]
    assert b_img["dataset_type"] == "image"
    assert b_img["annotation_source"] == "auto_derived"
    detail_img = client.get(f"/api/evaluation/benchmarks/{b_img['id']}").json()
    assert any(a["error_type"] == "corrupted_image" for a in detail_img["ground_truth_annotations"])

    # 5. AUDIO
    wav1 = _make_wav_bytes(330)
    wav2 = _make_wav_bytes(660)
    clean_aud_zip = _make_zip_bytes({"audio/a.wav": wav1, "audio/b.wav": wav2})
    corr_aud_zip = _make_zip_bytes({"audio/a.wav": wav1, "audio/b.wav": b"corrupted_wav_junk_bytes"})
    res_aud = client.post(
        "/api/evaluation/benchmark/upload",
        files={
            "corrupted_file": ("aud_corr.zip", io.BytesIO(corr_aud_zip), "application/zip"),
            "clean_file": ("aud_clean.zip", io.BytesIO(clean_aud_zip), "application/zip"),
        },
        data={"name": "Audio Bench"},
    )
    assert res_aud.status_code == 201, res_aud.text
    b_aud = res_aud.json()["benchmark"]
    assert b_aud["dataset_type"] == "audio"
    assert b_aud["annotation_source"] == "auto_derived"
    detail_aud = client.get(f"/api/evaluation/benchmarks/{b_aud['id']}").json()
    assert any(a["error_type"] == "corrupted_audio" for a in detail_aud["ground_truth_annotations"])

    # 6. MULTIMODAL (Images + Caption/Label CSV)
    clean_mm_meta = "image_path,caption,label\nimgs/p1.png,Sunny ocean coastline,beach\nimgs/p2.png,Snowy mountain peak,mountain\n".encode("utf-8")
    corr_mm_meta = "image_path,caption,label\nimgs/p1.png,,beach\nimgs/p2.png,Snowy mountain peak,mountain\n".encode("utf-8")
    clean_mm_zip = _make_zip_bytes({"imgs/p1.png": png1, "imgs/p2.png": png2, "metadata.csv": clean_mm_meta})
    corr_mm_zip = _make_zip_bytes({"imgs/p1.png": png1, "imgs/p2.png": b"badpng", "metadata.csv": corr_mm_meta})
    res_mm = client.post(
        "/api/evaluation/benchmark/upload",
        files={
            "corrupted_file": ("mm_corr.zip", io.BytesIO(corr_mm_zip), "application/zip"),
            "clean_file": ("mm_clean.zip", io.BytesIO(clean_mm_zip), "application/zip"),
        },
        data={"name": "Multimodal Bench"},
    )
    assert res_mm.status_code == 201, res_mm.text
    b_mm = res_mm.json()["benchmark"]
    assert b_mm["dataset_type"] == "multimodal"
    assert "image" in b_mm["detected_modalities"]
    assert b_mm["annotation_source"] == "auto_derived"


def test_explicit_verified_vs_auto_derived_ground_truth_distinction(phase_a_client: TestClient):
    client = phase_a_client
    conv_corr = (
        "conversation_id,turn_number,speaker_role,message\n"
        "c1,1,user,Hello\n"
        "c1,2,bot,Help?\n"
    ).encode("utf-8")
    explicit_anns = json.dumps(
        [
            {
                "error_type": "invalid_speaker_role",
                "modality": "conversational",
                "row_number": 2,
                "conversation_id": "c1",
                "turn_number": 2,
                "field_name": "speaker_role",
                "expected_value": "assistant",
                "corrupted_value": "bot",
            }
        ]
    )
    res = client.post(
        "/api/evaluation/benchmark/upload",
        files={"corrupted_file": ("conv_exp.csv", io.BytesIO(conv_corr), "text/csv")},
        data={"name": "Explicit Conv Bench", "annotations_json": explicit_anns},
    )
    assert res.status_code == 201, res.text
    bench = res.json()["benchmark"]
    assert bench["annotation_source"] == "explicit_verified"
    assert bench["annotation_summary"]["annotation_source"] == "explicit_verified"
    detail = client.get(f"/api/evaluation/benchmarks/{bench['id']}").json()
    assert detail["ground_truth_annotations"][0]["annotation_source"] == "explicit_verified"
    assert detail["ground_truth_annotations"][0]["column_name"] == "speaker_role"


def test_benchmark_validation_rejects_invalid_formats_mismatches_missing_refs_and_duplicates(
    phase_a_client: TestClient,
):
    client = phase_a_client

    # Invalid binary file format (.exe / MZ header)
    r_bad_ext = client.post(
        "/api/evaluation/benchmark/upload",
        files={"corrupted_file": ("malware.exe", io.BytesIO(b"MZ_binary_bytes"), "application/octet-stream")},
    )
    assert r_bad_ext.status_code in (400, 422)

    # Mismatched dataset types: Audio ZIP corrupted vs Tabular CSV clean
    wav1 = _make_wav_bytes(440)
    aud_zip = _make_zip_bytes({"a.wav": wav1, "b.wav": _make_wav_bytes(550)})
    tab_csv = b"col_a,col_b\n1,2\n3,4\n"
    r_mismatch = client.post(
        "/api/evaluation/benchmark/upload",
        files={
            "corrupted_file": ("aud.zip", io.BytesIO(aud_zip), "application/zip"),
            "clean_file": ("tab.csv", io.BytesIO(tab_csv), "text/csv"),
        },
    )
    assert r_mismatch.status_code == 400
    assert "Incompatible benchmark pair" in r_mismatch.json()["detail"]

    # Schema mismatch between clean & corrupted tabular CSVs
    r_schema = client.post(
        "/api/evaluation/benchmark/upload",
        files={
            "corrupted_file": ("c1.csv", io.BytesIO(b"alpha,beta\n1,2\n"), "text/csv"),
            "clean_file": ("c2.csv", io.BytesIO(b"gamma,delta\n1,2\n"), "text/csv"),
        },
    )
    assert r_schema.status_code == 400
    assert "Schema mismatch" in r_schema.json()["detail"]

    # Duplicate annotations rejected
    dup_anns = json.dumps(
        [
            {"error_type": "missing_value", "row_number": 1, "column_name": "alpha", "expected_value": "5"},
            {"error_type": "missing_value", "row_number": 1, "column_name": "alpha", "expected_value": "5"},
        ]
    )
    r_dup_ann = client.post(
        "/api/evaluation/benchmark/upload",
        files={"corrupted_file": ("c1.csv", io.BytesIO(b"alpha,beta\n,2\n"), "text/csv")},
        data={"annotations_json": dup_anns},
    )
    assert r_dup_ann.status_code == 400
    assert "Duplicate ground-truth annotation" in r_dup_ann.json()["detail"]

    # Out-of-range row_number / missing column reference rejected
    bad_row_ann = json.dumps(
        [{"error_type": "missing_value", "row_number": 99, "column_name": "alpha", "expected_value": "5"}]
    )
    r_missing_ref = client.post(
        "/api/evaluation/benchmark/upload",
        files={"corrupted_file": ("c1.csv", io.BytesIO(b"alpha,beta\n,2\n"), "text/csv")},
        data={"annotations_json": bad_row_ann},
    )
    assert r_missing_ref.status_code == 400
    assert "exceeds corrupted dataset rows" in r_missing_ref.json()["detail"]

    # Missing asset path not in clean or corrupted ZIP rejected
    bad_asset_ann = json.dumps(
        [{"error_type": "corrupted_audio", "asset_path": "audio/does_not_exist.wav", "expected_state": "valid"}]
    )
    r_missing_asset = client.post(
        "/api/evaluation/benchmark/upload",
        files={"corrupted_file": ("aud.zip", io.BytesIO(aud_zip), "application/zip")},
        data={"annotations_json": bad_asset_ann},
    )
    assert r_missing_asset.status_code == 400
    assert "missing asset" in r_missing_asset.json()["detail"].lower()


def test_ground_truth_schema_and_legacy_db_additive_migration_compatibility():
    # Legacy tabular annotation still validates & maps statistical_anomaly -> anomaly
    legacy_parsed = parse_annotations_payload(
        json.dumps([{"error_type": "statistical_anomaly", "row_number": 4, "column_name": "salary", "expected_value": "50000"}])
    )
    assert legacy_parsed[0]["error_type"] == "anomaly"
    assert legacy_parsed[0]["field_name"] == "salary"

    # Locator validation rejects completely empty locator
    with pytest.raises(ValidationError):
        GroundTruthAnnotation(error_type="missing_value", expected_value="10")

    # Simulate legacy SQLite database without Phase A columns, insert rows, apply additive ALTERs, and read back
    eng = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE users (id INTEGER PRIMARY KEY)"))
        conn.execute(text("INSERT INTO users (id) VALUES (1)"))
        conn.execute(
            text(
                """
                CREATE TABLE evaluation_benchmarks (
                    id INTEGER PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    name VARCHAR(255) NOT NULL,
                    description TEXT,
                    clean_dataset_id INTEGER,
                    clean_filename VARCHAR(255),
                    clean_stored_filename VARCHAR(255),
                    clean_file_type VARCHAR(20),
                    corrupted_dataset_id INTEGER,
                    corrupted_filename VARCHAR(255) NOT NULL,
                    corrupted_stored_filename VARCHAR(255) NOT NULL,
                    corrupted_file_type VARCHAR(20) NOT NULL,
                    total_rows INTEGER NOT NULL DEFAULT 0,
                    total_columns INTEGER NOT NULL DEFAULT 0,
                    has_ground_truth BOOLEAN NOT NULL DEFAULT 0,
                    ground_truth_annotations JSON NOT NULL DEFAULT '[]',
                    annotation_summary JSON NOT NULL DEFAULT '{}',
                    created_at DATETIME NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE evaluation_runs (
                    id INTEGER PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    benchmark_id INTEGER,
                    dataset_id INTEGER,
                    analysis_run_id INTEGER,
                    cleaned_export_id INTEGER,
                    dataset_name VARCHAR(255) NOT NULL,
                    dataset_rows INTEGER NOT NULL DEFAULT 0,
                    dataset_columns INTEGER NOT NULL DEFAULT 0,
                    has_ground_truth BOOLEAN NOT NULL DEFAULT 0,
                    status VARCHAR(32) NOT NULL DEFAULT 'completed',
                    error_message TEXT,
                    detection_metrics JSON NOT NULL DEFAULT '{}',
                    correction_metrics JSON NOT NULL DEFAULT '{}',
                    preservation_metrics JSON NOT NULL DEFAULT '{}',
                    efficiency_metrics JSON NOT NULL DEFAULT '{}',
                    model_performance_metrics JSON NOT NULL DEFAULT '{}',
                    limitations JSON NOT NULL DEFAULT '[]',
                    created_at DATETIME NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                "INSERT INTO evaluation_benchmarks (id, user_id, name, corrupted_filename, corrupted_stored_filename, corrupted_file_type, total_rows, total_columns, has_ground_truth, created_at) "
                "VALUES (10, 1, 'Legacy Bench', 'old.csv', 'corrupted_abc.csv', 'csv', 5, 2, 0, '2026-12-01 00:00:00')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO evaluation_runs (id, user_id, benchmark_id, dataset_name, dataset_rows, dataset_columns, has_ground_truth, status, created_at) "
                "VALUES (20, 1, 10, 'Legacy Run', 5, 2, 0, 'completed', '2026-12-01 00:01:00')"
            )
        )

        inspector = inspect(conn)
        bench_cols = {col["name"] for col in inspector.get_columns("evaluation_benchmarks")}
        for col_name, ddl in [
            ("dataset_type", "VARCHAR(32) NOT NULL DEFAULT 'tabular'"),
            ("detected_modalities", "JSON NOT NULL DEFAULT '[]'"),
            ("source_dataset_id", "INTEGER"),
            ("source_dataset_type", "VARCHAR(32)"),
            ("annotation_source", "VARCHAR(32) NOT NULL DEFAULT 'none'"),
            ("validation_report", "JSON NOT NULL DEFAULT '{}'"),
            ("cleaned_filename", "VARCHAR(255)"),
            ("cleaned_stored_filename", "VARCHAR(255)"),
            ("cleaned_file_type", "VARCHAR(20)"),
        ]:
            if col_name not in bench_cols:
                conn.execute(text(f"ALTER TABLE evaluation_benchmarks ADD COLUMN {col_name} {ddl}"))

        ev_cols = {col["name"] for col in inspector.get_columns("evaluation_runs")}
        for col_name, ddl in [
            ("dataset_type", "VARCHAR(32) NOT NULL DEFAULT 'tabular'"),
            ("detected_modalities", "JSON NOT NULL DEFAULT '[]'"),
            ("source_dataset_id", "INTEGER"),
            ("source_dataset_type", "VARCHAR(32)"),
            ("pipeline_name", "VARCHAR(128)"),
            ("pipeline_agents", "JSON NOT NULL DEFAULT '[]'"),
            ("annotation_source", "VARCHAR(32) NOT NULL DEFAULT 'none'"),
            ("current_stage", "VARCHAR(64) DEFAULT 'completed'"),
            ("progress_state", "JSON NOT NULL DEFAULT '{}'"),
            ("agent_states", "JSON NOT NULL DEFAULT '{}'"),
            ("modality_metrics", "JSON NOT NULL DEFAULT '{}'"),
        ]:
            if col_name not in ev_cols:
                conn.execute(text(f"ALTER TABLE evaluation_runs ADD COLUMN {col_name} {ddl}"))

    LegacySession = sessionmaker(bind=eng)
    with LegacySession() as db:
        legacy_bench = db.query(EvaluationBenchmark).filter(EvaluationBenchmark.id == 10).first()
        legacy_run = db.query(EvaluationRun).filter(EvaluationRun.id == 20).first()
        assert legacy_bench is not None and legacy_run is not None
        b_schema = BenchmarkRead.model_validate(legacy_bench)
        r_schema = EvaluationRunRead.model_validate(legacy_run)
        assert b_schema.dataset_type == "tabular"
        assert b_schema.annotation_source == "none"
        assert r_schema.dataset_type == "tabular"
        assert r_schema.current_stage == "completed"
    eng.dispose()
