"""Phase 3 tests: Unified Classification Extensions for Audio & Audio-Multimodal Datasets."""

from __future__ import annotations

import io
import json
import math
import os
import struct
import wave
import zipfile
from pathlib import Path
from typing import Generator

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import openpyxl
import pytest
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
from app.services.dataset_classifier import classify_dataset_bytes, validate_unified_upload_only
from app.utils.validators import DatasetValidationError


def _make_wav_bytes(duration_s: float = 0.25, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_s * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = [
            int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            for i in range(n_frames)
        ]
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


def _make_mp3_id3_bytes() -> bytes:
    # Minimal valid ID3v2 header + MPEG Layer III frame sync bytes
    return b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\xff\xfb\x90\x00" + (b"\x00" * 128)


def _make_png_bytes(size: tuple[int, int] = (16, 16), color: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _make_xlsx_bytes(rows: list[list]) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    for row in rows:
        ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


@pytest.fixture()
def unified_audio_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[dict, None, None]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    upload_dir = tmp_path / "uploads"
    text_dir = tmp_path / "text_datasets"
    image_dir = tmp_path / "image_datasets"
    audio_dir = tmp_path / "audio_datasets"
    pending_dir = tmp_path / "pending_uploads"
    cleaned_dir = tmp_path / "cleaned"
    for d in (upload_dir, text_dir, image_dir, audio_dir, pending_dir, cleaned_dir):
        d.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(settings, "TEXT_UPLOAD_DIR", str(text_dir))
    monkeypatch.setattr(settings, "IMAGE_UPLOAD_DIR", str(image_dir))
    monkeypatch.setattr(settings, "AUDIO_UPLOAD_DIR", str(audio_dir))
    monkeypatch.setattr(settings, "PENDING_UPLOAD_DIR", str(pending_dir))
    monkeypatch.setattr(settings, "CLEANED_DIR", str(cleaned_dir))

    claims = {"uid": "audio-p3-uid", "email": "audio-p3@dataguard.ai", "name": "Audio Tester"}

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
            yield {"client": client, "audio_dir": audio_dir, "pending_dir": pending_dir}
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_single_audio_wav_and_mp3() -> None:
    wav_res = classify_dataset_bytes("sample.wav", _make_wav_bytes())
    assert wav_res.detected_type == "audio"
    assert wav_res.is_ambiguous is False
    assert wav_res.confidence is not None and wav_res.confidence >= 0.95
    assert wav_res.signals["formats"] == ["WAV"]
    assert wav_res.signals["signature_verified"] is True

    mp3_res = classify_dataset_bytes("voice.mp3", _make_mp3_id3_bytes())
    assert mp3_res.detected_type == "audio"
    assert mp3_res.is_ambiguous is False
    assert mp3_res.signals["formats"] == ["MP3"]
    assert mp3_res.signals["signature_verified"] is True

    # Format mismatch (WAV bytes named .mp3) still classifies as audio with mismatch note
    mismatch_res = classify_dataset_bytes("renamed.mp3", _make_wav_bytes())
    assert mismatch_res.detected_type == "audio"
    assert mismatch_res.signals["format_mismatch"] is True
    assert "WAV" in mismatch_res.classification_reason

    # Fast pre-check supports audio
    _, ext, supported = validate_unified_upload_only("clip.wav", _make_wav_bytes())
    assert ext == "wav"
    assert supported == ["audio"]


def test_audio_zip_nested_folders_and_security() -> None:
    zip_bytes = _make_zip_bytes(
        {
            "speaker_a/session_1/clip1.wav": _make_wav_bytes(),
            "speaker_b/session_2/clip2.mp3": _make_mp3_id3_bytes(),
        }
    )
    res = classify_dataset_bytes("nested_audio.zip", zip_bytes)
    assert res.detected_type == "audio"
    assert res.is_ambiguous is False
    assert res.signals["audio_count"] == 2
    assert len(res.signals["nested_folders"]) == 2
    assert set(res.signals["formats"]) == {"WAV", "MP3"}

    # Path traversal protection inside audio ZIP
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("../escape.wav", _make_wav_bytes())
    with pytest.raises(DatasetValidationError):
        classify_dataset_bytes("bad_traversal.zip", bad_buf.getvalue())

    # Symlink protection inside audio ZIP
    sym_buf = io.BytesIO()
    with zipfile.ZipFile(sym_buf, "w") as zf:
        zi = zipfile.ZipInfo("link.wav")
        zi.external_attr = 0o120777 << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(DatasetValidationError):
        classify_dataset_bytes("bad_symlink.zip", sym_buf.getvalue())


def test_audio_zip_with_technical_metadata_only_is_audio() -> None:
    meta_csv = (
        "id,audio_id,filename,file_path,duration_seconds,sample_rate,channels\n"
        "1,a1,clip1.wav,clips/clip1.wav,0.25,16000,1\n"
        "2,a2,clip2.wav,clips/clip2.wav,0.25,16000,1\n"
    ).encode("utf-8")
    zip_bytes = _make_zip_bytes(
        {
            "clips/clip1.wav": _make_wav_bytes(),
            "clips/clip2.wav": _make_wav_bytes(),
            "manifest.csv": meta_csv,
        }
    )
    res = classify_dataset_bytes("audio_manifest_tech_only.zip", zip_bytes)
    assert res.detected_type == "audio"
    assert res.is_ambiguous is False
    assert res.is_mixed is False
    assert res.recommended_audio_column == "file_path"


def test_audio_urls_only_across_csv_xlsx_json_jsonl() -> None:
    csv_bytes = (
        "id,audio_url,duration_seconds\n"
        "1,https://cdn.example.com/clips/a1.wav,2.4\n"
        "2,https://cdn.example.com/clips/a2.mp3,3.1\n"
        "3,https://cdn.example.com/clips/a1.wav,2.4\n"  # duplicate URL
    ).encode("utf-8")
    csv_res = classify_dataset_bytes("audio_urls.csv", csv_bytes)
    assert csv_res.detected_type == "audio"
    assert csv_res.recommended_audio_column == "audio_url"
    assert csv_res.signals["is_url_dataset"] is True
    assert csv_res.signals["unique_url_count"] == 2

    xlsx_bytes = _make_xlsx_bytes(
        [
            ["audio_id", "sound_url", "sample_rate"],
            ["a1", "https://cdn.example.com/a1.flac", 16000],
            ["a2", "https://cdn.example.com/a2.ogg", 16000],
        ]
    )
    xlsx_res = classify_dataset_bytes("audio_urls.xlsx", xlsx_bytes)
    assert xlsx_res.detected_type == "audio"
    assert xlsx_res.recommended_audio_column == "sound_url"

    json_bytes = json.dumps(
        [
            {"id": 1, "recording_url": "https://cdn.example.com/r1.wav"},
            {"id": 2, "recording_url": "https://cdn.example.com/r2.mp3"},
        ]
    ).encode("utf-8")
    json_res = classify_dataset_bytes("audio_urls.json", json_bytes)
    assert json_res.detected_type == "audio"
    assert json_res.recommended_audio_column == "recording_url"

    jsonl_bytes = (
        '{"id": 1, "audio_url": "https://cdn.example.com/j1.wav"}\n'
        '{"id": 2, "audio_url": "https://cdn.example.com/j2.opus"}\n'
    ).encode("utf-8")
    jsonl_res = classify_dataset_bytes("audio_urls.jsonl", jsonl_bytes)
    assert jsonl_res.detected_type == "audio"
    assert jsonl_res.recommended_audio_column == "audio_url"


def test_audio_url_distinguishes_websites_and_image_urls() -> None:
    website_csv = (
        "company,website,revenue\n"
        "Acme,https://acme.example.com/index.html,100000\n"
        "Globex,https://globex.example.com/,250000\n"
    ).encode("utf-8")
    web_res = classify_dataset_bytes("companies.csv", website_csv)
    assert web_res.detected_type == "tabular"

    image_url_csv = (
        "id,image_url\n"
        "1,https://cdn.example.com/img/cat.png\n"
        "2,https://cdn.example.com/img/dog.jpg\n"
    ).encode("utf-8")
    img_res = classify_dataset_bytes("images_only.csv", image_url_csv)
    assert img_res.detected_type == "image"


def test_audio_multimodal_variants() -> None:
    # Audio + Transcripts (ZIP)
    trn_csv = (
        "id,audio_path,transcript\n"
        "1,audio/c1.wav,Good morning welcome to our automated support assistant.\n"
        "2,audio/c2.wav,Please state your account number to continue today.\n"
    ).encode("utf-8")
    trn_zip = _make_zip_bytes(
        {
            "audio/c1.wav": _make_wav_bytes(),
            "audio/c2.wav": _make_wav_bytes(),
            "metadata.csv": trn_csv,
        }
    )
    trn_res = classify_dataset_bytes("audio_transcripts.zip", trn_zip)
    assert trn_res.detected_type == "multimodal"
    assert trn_res.is_ambiguous is False
    assert trn_res.recommended_audio_column == "audio_path"
    assert trn_res.recommended_text_column == "transcript"

    # Audio + Meaningful Speaker Metadata (URL CSV)
    spk_csv = (
        "id,audio_url,speaker_id,accent\n"
        "1,https://cdn.example.com/s1.wav,spk_001,british\n"
        "2,https://cdn.example.com/s2.wav,spk_002,american\n"
    ).encode("utf-8")
    spk_res = classify_dataset_bytes("audio_speakers.csv", spk_csv)
    assert spk_res.detected_type == "multimodal"
    assert "speaker_id" in spk_res.signals["speaker_columns"]

    # Audio + Images (ZIP)
    aud_img_zip = _make_zip_bytes(
        {
            "audio/c1.wav": _make_wav_bytes(),
            "images/frame1.png": _make_png_bytes(),
        }
    )
    ai_res = classify_dataset_bytes("audio_images.zip", aud_img_zip)
    assert ai_res.detected_type == "multimodal"
    assert ai_res.signals["audio_count"] == 1
    assert ai_res.signals["image_count"] == 1

    # Audio + Video (ZIP)
    aud_vid_zip = _make_zip_bytes(
        {
            "audio/track.wav": _make_wav_bytes(),
            "video/clip.mp4": b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom",
        }
    )
    av_res = classify_dataset_bytes("audio_video.zip", aud_vid_zip)
    assert av_res.detected_type == "multimodal"
    assert av_res.signals["audio_count"] == 1
    assert av_res.signals["video_count"] == 1


def test_transcript_only_and_regressions() -> None:
    # Transcript-only CSV -> TEXT (not AUDIO!)
    transcript_only_csv = (
        "id,transcript,sentiment\n"
        "1,Hello and welcome back to our morning technology briefing show.,positive\n"
        "2,The microphone connection dropped unexpectedly during the interview.,negative\n"
        "3,Thank you for calling customer support how can I help you today?,neutral\n"
    ).encode("utf-8")
    t_res = classify_dataset_bytes("transcripts_only.csv", transcript_only_csv)
    assert t_res.detected_type == "text"

    # Ordinary tabular CSV -> TABULAR
    tab_csv = (
        "product_id,price,quantity,discount\n"
        "101,19.99,5,0.1\n"
        "102,49.50,2,0.0\n"
    ).encode("utf-8")
    tab_res = classify_dataset_bytes("sales.csv", tab_csv)
    assert tab_res.detected_type == "tabular"

    # Image-only ZIP -> IMAGE
    img_zip = _make_zip_bytes({"img1.png": _make_png_bytes(), "img2.png": _make_png_bytes()})
    img_res = classify_dataset_bytes("photos.zip", img_zip)
    assert img_res.detected_type == "image"

    # Existing Image + Metadata Multimodal ZIP -> MULTIMODAL
    mm_csv = (
        "id,image_path,caption,label\n"
        "1,images/a.png,A nice blue square image asset,blue\n"
        "2,images/b.png,Another bright green square sample,green\n"
    ).encode("utf-8")
    mm_zip = _make_zip_bytes(
        {
            "images/a.png": _make_png_bytes(),
            "images/b.png": _make_png_bytes(color=(40, 200, 80)),
            "metadata.csv": mm_csv,
        }
    )
    mm_res = classify_dataset_bytes("sample_multimodal.zip", mm_zip)
    assert mm_res.detected_type == "multimodal"
    assert mm_res.recommended_image_column == "image_path"


def test_ambiguous_audio_classifications() -> None:
    # Corrupted audio file with .wav extension
    corrupt_res = classify_dataset_bytes("broken.wav", b"NOT_A_REAL_AUDIO_FILE_HEADER")
    assert corrupt_res.detected_type == "audio"
    assert corrupt_res.is_ambiguous is True

    # ZIP with audio files + metadata whose audio paths don't match
    unmatched_csv = (
        "id,audio_path,notes\n"
        "1,missing_a.wav,first\n"
        "2,missing_b.wav,second\n"
    ).encode("utf-8")
    unmatched_zip = _make_zip_bytes(
        {
            "audio/actual.wav": _make_wav_bytes(),
            "meta.csv": unmatched_csv,
        }
    )
    amb_res = classify_dataset_bytes("unmatched_audio.zip", unmatched_zip)
    assert amb_res.detected_type == "ambiguous"
    assert amb_res.is_ambiguous is True
    assert "audio" in amb_res.supported_types


def test_unified_api_audio_upload_confirm_and_list(unified_audio_env: dict) -> None:
    client: TestClient = unified_audio_env["client"]
    wav_bytes = _make_wav_bytes()

    up = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("hello_speech.wav", wav_bytes, "audio/wav")},
    )
    assert up.status_code == 201, up.text
    pending_id = up.json()["pending_id"]

    status_resp = client.get(f"/api/datasets/unified/{pending_id}/status")
    assert status_resp.status_code == 200
    data = status_resp.json()
    assert data["status"] == "completed"
    assert data["detected_type"] == "audio"
    assert "audio" in data["candidate_pipelines"]
    assert "Audio Supervisor Agent" in data["candidate_pipelines"]["audio"]

    confirm_resp = client.post(
        f"/api/datasets/unified/{pending_id}/confirm",
        json={"confirmed_type": "audio"},
    )
    assert confirm_resp.status_code == 201, confirm_resp.text
    confirmed = confirm_resp.json()
    assert confirmed["confirmed_type"] == "audio"
    assert "Audio Supervisor Agent" in confirmed["selected_agents"]

    list_resp = client.get("/api/datasets/unified?type_filter=audio")
    assert list_resp.status_code == 200
    listed = list_resp.json()
    assert listed["stats"]["audio_count"] == 1
    assert listed["total_count"] == 1
    assert listed["datasets"][0]["dataset_type"] == "audio"
    assert listed["datasets"][0]["filename"] == "hello_speech.wav"
