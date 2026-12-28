"""Regression tests for multi-file Speech/Audio + Metadata CSV upload, association, and validation."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Generator

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import av
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app
from app.models.audio_dataset import AudioDataset, AudioRecord
from app.services.audio_preprocessing import ingest_audio_bundle


def _synth_tone(duration_s: float = 0.35, sample_rate: int = 16000, freq_hz: float = 440.0) -> np.ndarray:
    n = int(round(sample_rate * duration_s))
    t = np.linspace(0.0, duration_s, n, endpoint=False)
    return (0.4 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _encode_wav(freq_hz: float = 440.0) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, _synth_tone(freq_hz=freq_hz), 16000, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _encode_flac(freq_hz: float = 520.0) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, _synth_tone(freq_hz=freq_hz), 16000, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def _encode_ogg(freq_hz: float = 620.0) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, _synth_tone(freq_hz=freq_hz), 16000, format="OGG", subtype="VORBIS")
    return buf.getvalue()


def _encode_mp3(freq_hz: float = 700.0) -> bytes:
    samples = _synth_tone(freq_hz=freq_hz)
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp3") as container:
        stream = container.add_stream("mp3", rate=16000, layout="mono")
        target_fmt = getattr(stream.codec_context.format, "name", "fltp")
        if "s16" in target_fmt:
            arr = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).reshape(1, -1)
            av_fmt = "s16"
        else:
            arr = samples.reshape(1, -1)
            av_fmt = "fltp"
        frame = av.AudioFrame.from_ndarray(arr, format=av_fmt, layout="mono")
        frame.sample_rate = 16000
        for pkt in stream.encode(frame):
            container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
    return buf.getvalue()


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (30, 100, 210)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def speech_upload_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[dict, None, None]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    for attr, sub in (
        ("UPLOAD_DIR", "uploads"),
        ("TEXT_UPLOAD_DIR", "text_datasets"),
        ("IMAGE_UPLOAD_DIR", "image_datasets"),
        ("AUDIO_UPLOAD_DIR", "audio_datasets"),
        ("PENDING_UPLOAD_DIR", "pending_uploads"),
        ("CLEANED_DIR", "cleaned"),
    ):
        d = tmp_path / sub
        d.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(get_settings(), attr, str(d))

    claims = {"uid": "speech-upload-uid", "email": "speech@dataguard.ai", "name": "Speech Tester"}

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
            yield {"client": client, "session_local": TestingSessionLocal}
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_multi_audio_formats_and_metadata_csv_associated_by_audio_path(speech_upload_env: dict) -> None:
    client: TestClient = speech_upload_env["client"]
    SessionLocal = speech_upload_env["session_local"]

    metadata_csv = (
        "id,audio_path,sample_rate,duration_seconds\n"
        "u1,speech_ds/clips/sample_1.wav,16000,0.35\n"
        "u2,speech_ds/clips/sample_2.mp3,16000,0.35\n"
        "u3,speech_ds/clips/sample_3.flac,16000,0.35\n"
        "u4,speech_ds/clips/sample_4.ogg,16000,0.35\n"
    ).encode("utf-8")

    files_payload = [
        ("files", ("speech_ds/clips/sample_1.wav", _encode_wav(), "audio/wav")),
        ("files", ("speech_ds/clips/sample_2.mp3", _encode_mp3(), "audio/mpeg")),
        ("files", ("speech_ds/clips/sample_3.flac", _encode_flac(), "audio/flac")),
        ("files", ("speech_ds/clips/sample_4.ogg", _encode_ogg(), "audio/ogg")),
        ("files", ("speech_ds/metadata.csv", metadata_csv, "text/csv")),
    ]

    up = client.post(
        "/api/datasets/unified/upload",
        data={"dataset_name": "speech_folder_batch"},
        files=files_payload,
    )
    assert up.status_code == 201, up.text
    pending_id = up.json()["pending_id"]

    status_resp = client.get(f"/api/datasets/unified/{pending_id}/status")
    assert status_resp.status_code == 200
    classified = status_resp.json()
    assert classified["status"] == "completed"
    assert classified["detected_type"] == "audio"
    assert classified["recommended_audio_column"] == "audio_path"
    assert classified["signals"]["audio_count"] == 4
    assert classified["signals"]["matched_audio_count"] == 4
    assert classified["signals"]["missing_audio_count"] == 0
    assert classified["signals"]["unmatched_audio_count"] == 0
    assert set(classified["signals"]["formats"]) == {"WAV", "MP3", "FLAC", "OGG"}

    confirm_resp = client.post(
        f"/api/datasets/unified/{pending_id}/confirm",
        json={"confirmed_type": "audio", "selected_audio_column": "audio_path"},
    )
    assert confirm_resp.status_code == 201, confirm_resp.text
    confirmed = confirm_resp.json()
    assert confirmed["confirmed_type"] == "audio"

    with SessionLocal() as db:
        ds = db.query(AudioDataset).filter(AudioDataset.id == confirmed["dataset_id"]).one()
        assert ds.metadata_filename == "metadata.csv"
        assert ds.selected_audio_column == "audio_path"
        assert ds.total_records == 4
        assert ds.total_audio_files == 4
        assert ds.missing_audio_files == 0
        rows = (
            db.query(AudioRecord)
            .filter(AudioRecord.audio_dataset_id == ds.id)
            .order_by(AudioRecord.row_number)
            .all()
        )
        assert [r.record_id for r in rows] == ["u1", "u2", "u3", "u4"]
        assert all(r.audio_exists and r.is_readable for r in rows)


def test_audio_plus_metadata_csv_associated_by_filename_column(speech_upload_env: dict) -> None:
    client: TestClient = speech_upload_env["client"]
    SessionLocal = speech_upload_env["session_local"]

    metadata_csv = (
        "id,filename,duration_seconds\n"
        "s1,utterance_a.wav,0.35\n"
        "s2,utterance_b.flac,0.35\n"
    ).encode("utf-8")

    up = client.post(
        "/api/datasets/unified/upload",
        files=[
            ("files", ("utterance_a.wav", _encode_wav(440.0), "audio/wav")),
            ("files", ("utterance_b.flac", _encode_flac(580.0), "audio/flac")),
            ("files", ("metadata.csv", metadata_csv, "text/csv")),
        ],
    )
    assert up.status_code == 201, up.text
    pending_id = up.json()["pending_id"]

    status_resp = client.get(f"/api/datasets/unified/{pending_id}/status")
    classified = status_resp.json()
    assert classified["detected_type"] == "audio"
    assert classified["recommended_audio_column"] == "filename"
    assert classified["signals"]["matched_audio_count"] == 2

    confirm_resp = client.post(
        f"/api/datasets/unified/{pending_id}/confirm",
        json={"confirmed_type": "audio"},
    )
    assert confirm_resp.status_code == 201, confirm_resp.text
    with SessionLocal() as db:
        ds = db.query(AudioDataset).filter(AudioDataset.id == confirm_resp.json()["dataset_id"]).one()
        assert ds.selected_audio_column == "filename"
        assert ds.metadata_filename == "metadata.csv"
        assert ds.total_audio_files == 2


def test_missing_and_unmatched_audio_files_validation_messages(speech_upload_env: dict) -> None:
    client: TestClient = speech_upload_env["client"]

    # Case 1: Partial match with 1 missing reference & 1 unmatched extra uploaded audio file
    partial_csv = (
        "id,audio_path,sample_rate\n"
        "1,present.wav,16000\n"
        "2,missing_clip.wav,16000\n"
    ).encode("utf-8")
    up_partial = client.post(
        "/api/datasets/unified/upload",
        files=[
            ("files", ("present.wav", _encode_wav(), "audio/wav")),
            ("files", ("extra_unmatched.mp3", _encode_mp3(), "audio/mpeg")),
            ("files", ("metadata.csv", partial_csv, "text/csv")),
        ],
    )
    assert up_partial.status_code == 201
    st_partial = client.get(f"/api/datasets/unified/{up_partial.json()['pending_id']}/status").json()
    assert st_partial["signals"]["missing_audio_count"] == 1
    assert "missing_clip.wav" in st_partial["signals"]["missing_audio_files"]
    assert st_partial["signals"]["unmatched_audio_count"] == 1
    assert "extra_unmatched.mp3" in st_partial["signals"]["unmatched_audio_files"]
    assert "missing_clip.wav" in st_partial["classification_reason"]
    assert "extra_unmatched.mp3" in st_partial["classification_reason"]

    # Direct ingest_audio_bundle tracks missing_audio_refs & unmatched_audio_files in audio_stats
    ds_ingested = ingest_audio_bundle(
        files_payload=[
            ("present.wav", _encode_wav()),
            ("extra_unmatched.mp3", _encode_mp3()),
            ("metadata.csv", partial_csv),
        ],
        dataset_mode="audio",
    )
    assert ds_ingested.audio_stats["missing_audio_files"] == 1
    assert "missing_clip.wav" in ds_ingested.audio_stats["missing_audio_refs"]
    assert ds_ingested.audio_stats["unmatched_audio_files_count"] == 1
    assert "extra_unmatched.mp3" in ds_ingested.audio_stats["unmatched_audio_files"]

    # Case 2: Zero matches -> ambiguous with explicit missing & unmatched filenames in reason
    nomatch_csv = "id,filename,sample_rate\n1,gone_a.wav,16000\n2,gone_b.ogg,16000\n".encode("utf-8")
    up_nomatch = client.post(
        "/api/datasets/unified/upload",
        files=[
            ("files", ("other_a.wav", _encode_wav(), "audio/wav")),
            ("files", ("metadata.csv", nomatch_csv, "text/csv")),
        ],
    )
    assert up_nomatch.status_code == 201
    st_nomatch = client.get(f"/api/datasets/unified/{up_nomatch.json()['pending_id']}/status").json()
    assert st_nomatch["detected_type"] == "ambiguous"
    assert st_nomatch["signals"]["matched_audio_count"] == 0
    assert st_nomatch["signals"]["missing_audio_count"] == 2
    assert st_nomatch["signals"]["unmatched_audio_count"] == 1
    assert "gone_a.wav" in st_nomatch["classification_reason"]
    assert "other_a.wav" in st_nomatch["classification_reason"]


def test_preserves_tabular_text_and_image_uploads(speech_upload_env: dict) -> None:
    client: TestClient = speech_upload_env["client"]

    # Tabular CSV
    tab_csv = b"id,age,fare\n1,22,7.25\n2,38,71.28\n"
    r_tab = client.post("/api/datasets/unified/upload", files={"file": ("tabular.csv", tab_csv, "text/csv")})
    assert r_tab.status_code == 201
    assert client.get(f"/api/datasets/unified/{r_tab.json()['pending_id']}/status").json()["detected_type"] == "tabular"

    # Text TXT
    r_txt = client.post("/api/datasets/unified/upload", files={"file": ("notes.txt", b"Line one review.\nLine two review.\n", "text/plain")})
    assert r_txt.status_code == 201
    assert client.get(f"/api/datasets/unified/{r_txt.json()['pending_id']}/status").json()["detected_type"] == "text"

    # Image PNG
    r_img = client.post("/api/datasets/unified/upload", files={"file": ("sample.png", _make_png_bytes(), "image/png")})
    assert r_img.status_code == 201
    assert client.get(f"/api/datasets/unified/{r_img.json()['pending_id']}/status").json()["detected_type"] == "image"
