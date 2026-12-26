"""Phase 1 tests for Audio dependencies, storage, DB models/migrations, container signatures, and SSRF-safe URL fetching."""

from __future__ import annotations

import io
import os
import wave
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import av
import httpx
import librosa
import numpy as np
import pytest
import soundfile as sf
from fastapi import HTTPException
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.database.base import Base
from app.models.audio_dataset import (
    AudioAnalysisRun,
    AudioCleanedExport,
    AudioCorrectionDecision,
    AudioCorrectionSuggestion,
    AudioDataset,
    AudioQualityIssue,
    AudioRecord,
)
from app.models.user import User
from app.services.audio_url_service import (
    detect_audio_signature,
    fetch_and_cache_audio_url,
    fetch_audio_urls_deduplicated,
    validate_audio_magic_bytes,
    validate_url_and_resolve,
)
from app.services.file_service import (
    create_audio_bundle_dirs,
    delete_audio_bundle,
    ensure_audio_upload_directory,
    resolve_record_audio_disk_path,
    resolve_safe_audio_bundle_dir,
)


def _make_wav_bytes(duration_sec: float = 0.25, sample_rate: int = 16000) -> bytes:
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    samples = (0.4 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def test_audio_libraries_and_codecs_available() -> None:
    wav_bytes = _make_wav_bytes()
    data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    assert sr == 16000
    assert len(data) == 4000

    # Verify librosa & PyAV encode/decode interop cleanly
    resampled = librosa.resample(data, orig_sr=sr, target_sr=8000)
    assert len(resampled) == 2000

    mp3_buf = io.BytesIO()
    with av.open(mp3_buf, mode="w", format="mp3") as container:
        stream = container.add_stream("mp3", rate=16000, layout="mono")
        frame = av.AudioFrame.from_ndarray(
            (data * 32767.0).astype(np.int16).reshape(1, -1),
            format="s16",
            layout="mono",
        )
        frame.sample_rate = 16000
        for pkt in stream.encode(frame):
            container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
    mp3_bytes = mp3_buf.getvalue()
    assert len(mp3_bytes) > 100
    ok_mp3, fmt_mp3, _ = validate_audio_magic_bytes(mp3_bytes, "mp3")
    assert ok_mp3 and fmt_mp3 == "MP3"


def test_audio_storage_dirs_and_traversal_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = get_settings()
    audio_root = tmp_path / "audio_datasets"
    monkeypatch.setattr(settings, "AUDIO_UPLOAD_DIR", str(audio_root))

    ensured = ensure_audio_upload_directory()
    assert ensured == audio_root.resolve()
    assert ensured.is_dir()

    bundle_id, bundle_dir, extracted_dir = create_audio_bundle_dirs()
    assert bundle_id.startswith("aud_")
    for sub in ("raw", "extracted", "replacements", "url_cache", "waveforms"):
        assert (bundle_dir / sub).is_dir()

    assert resolve_record_audio_disk_path(bundle_dir, "nested/sample.wav") == (extracted_dir / "nested/sample.wav").resolve()
    assert resolve_record_audio_disk_path(bundle_dir, "url_cache/abc123.wav") == (bundle_dir / "url_cache/abc123.wav").resolve()

    with pytest.raises(HTTPException):
        resolve_safe_audio_bundle_dir("../escape")
    with pytest.raises(HTTPException):
        resolve_record_audio_disk_path(bundle_dir, "../../etc/passwd")

    delete_audio_bundle(bundle_id)
    assert not bundle_dir.exists()


def test_audio_models_and_additive_migration(tmp_path: Path) -> None:
    db_file = tmp_path / "phase1_test.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})

    # Pre-create legacy dataset_classifications table lacking recommended_audio_column
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE users (id INTEGER PRIMARY KEY, firebase_uid VARCHAR(128), "
                "full_name VARCHAR(255), email VARCHAR(320), created_at DATETIME);"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE dataset_classifications ("
                "id INTEGER PRIMARY KEY, pending_id VARCHAR(64), user_id INTEGER, filename VARCHAR(255), "
                "file_type VARCHAR(20), mime_type VARCHAR(128), file_size BIGINT, content_sha256 VARCHAR(64), "
                "stored_raw_filename VARCHAR(255), status VARCHAR(32), current_stage VARCHAR(64), "
                "recommended_image_column VARCHAR(255))"
            )
        )

    # Run connection.init_db pattern against this engine
    import app.database.connection as db_conn

    orig_engine = db_conn.engine
    try:
        db_conn.engine = engine
        db_conn.init_db()
    finally:
        db_conn.engine = orig_engine

    insp = inspect(engine)
    tables = set(insp.get_table_names())
    for expected in (
        "audio_datasets",
        "audio_records",
        "audio_analysis_runs",
        "audio_quality_issues",
        "audio_correction_suggestions",
        "audio_correction_decisions",
        "audio_cleaned_exports",
    ):
        assert expected in tables

    cls_cols = {c["name"] for c in insp.get_columns("dataset_classifications")}
    assert "recommended_audio_column" in cls_cols

    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    with SessionLocal() as db:
        user = User(firebase_uid="aud-uid-1", email="audio@dataguard.ai", full_name="Audio User")
        db.add(user)
        db.flush()

        ds = AudioDataset(
            user_id=user.id,
            filename="speech.zip",
            stored_bundle_id="aud_test001",
            source_type="zip",
            dataset_mode="audio",
            file_type="zip",
            file_size=4096,
            total_audio_files=1,
            total_records=1,
        )
        db.add(ds)
        db.flush()

        rec = AudioRecord(
            audio_dataset_id=ds.id,
            record_id="aud_1",
            row_number=1,
            relative_path="wavs/clip1.wav",
            filename="clip1.wav",
            duration_seconds=1.25,
            sample_rate=16000,
            channels=1,
            detected_format="WAV",
            waveform_peaks=[0.1, 0.5, 0.2],
        )
        run = AudioAnalysisRun(audio_dataset_id=ds.id, user_id=user.id, dataset_mode="audio")
        db.add_all([rec, run])
        db.flush()

        issue = AudioQualityIssue(
            audio_analysis_run_id=run.id,
            audio_dataset_id=ds.id,
            agent_name="Audio Quality Agent",
            issue_category="audio_quality",
            issue_type="clipping_detected",
            severity="medium",
            record_id="aud_1",
            explanation="Peak clipping detected.",
        )
        sugg = AudioCorrectionSuggestion(
            audio_analysis_run_id=run.id,
            audio_dataset_id=ds.id,
            agent_name="Audio Correction Agent",
            issue_category="audio_quality",
            issue_type="clipping_detected",
            record_id="aud_1",
            recommended_action="replace_audio",
            reasoning="Replace clipped recording.",
        )
        db.add_all([issue, sugg])
        db.flush()

        dec = AudioCorrectionDecision(
            suggestion_id=sugg.id,
            audio_analysis_run_id=run.id,
            user_id=user.id,
            decision="rejected",
        )
        exp = AudioCleanedExport(
            audio_analysis_run_id=run.id,
            audio_dataset_id=ds.id,
            user_id=user.id,
            filename="cleaned_speech.zip",
            stored_filename="cleaned_speech_001.zip",
        )
        db.add_all([dec, exp])
        db.commit()

        assert db.query(AudioRecord).count() == 1
        db.delete(ds)
        db.commit()
        assert db.query(AudioRecord).count() == 0
        assert db.query(AudioAnalysisRun).count() == 0
        assert db.query(AudioCorrectionSuggestion).count() == 0

    engine.dispose()


def test_audio_signature_and_mime_validation() -> None:
    wav_bytes = _make_wav_bytes()
    assert detect_audio_signature(wav_bytes) == "WAV"
    assert validate_audio_magic_bytes(b"fLaC\x00\x00\x00\x22" + b"\x00" * 32, "flac")[:2] == (True, "FLAC")
    assert validate_audio_magic_bytes(b"OggS\x00\x02" + b"\x00" * 20 + b"OpusHead", "opus")[:2] == (True, "OPUS")
    assert validate_audio_magic_bytes(b"OggS\x00\x02" + b"\x00" * 20 + b"vorbis", "ogg")[:2] == (True, "OGG")
    assert validate_audio_magic_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x10", "mp3")[:2] == (True, "MP3")
    assert validate_audio_magic_bytes(b"\xff\xf1\x50\x80\x02\x00\xfc", "aac")[:2] == (True, "AAC")
    assert validate_audio_magic_bytes(b"\x00\x00\x00\x18ftypM4A \x00\x00", "m4a")[:2] == (True, "M4A")
    assert validate_audio_magic_bytes(b"\x30\x26\xb2\x75\x8e\x66\xcf\x11\xa6\xd9\x00\xaa\x00\x62\xce\x6c", "wma")[:2] == (True, "WMA")
    assert validate_audio_magic_bytes(b"FORM\x00\x00\x01\x00AIFF\x00", "aiff")[:2] == (True, "AIFF")

    # Reject non-audio payloads even if extension lies (.wav)
    for bad_payload in (
        b"",
        b"<!DOCTYPE html><html></html>",
        b"\x89PNG\r\n\x1a\n" + b"\x00" * 16,
        b"PK\x03\x04" + b"\x00" * 16,
        b"RANDOM_UNRECOGNIZED_BINARY_BLOB",
    ):
        ok, fmt, err = validate_audio_magic_bytes(bad_payload, "wav")
        assert ok is False
        assert fmt is None
        assert err


def test_secure_audio_url_fetching_ssrf_redirects_and_cache(tmp_path: Path) -> None:
    def _resolver(host: str, port: int) -> List[str]:
        if host == "rebind.example.com":
            return ["192.168.1.10"]
        return ["93.184.216.34"]

    for unsafe in (
        "file:///etc/passwd",
        "ftp://cdn.example.com/clip.wav",
        "http://localhost/clip.wav",
        "http://127.0.0.1/clip.wav",
        "http://10.0.0.8/clip.wav",
        "http://169.254.169.254/latest/meta-data/",
        "https://rebind.example.com/clip.wav",
    ):
        ok, err_cat, _, _ = validate_url_and_resolve(unsafe, resolver=_resolver)
        assert not ok and err_cat == "unsafe_url_ssrf"

    wav_bytes = _make_wav_bytes()
    fetch_calls: Dict[str, int] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        fetch_calls[u] = fetch_calls.get(u, 0) + 1
        if u == "https://audio.example.com/clip1.wav":
            return httpx.Response(200, content=wav_bytes, headers={"Content-Type": "audio/wav"})
        if u == "https://audio.example.com/redir-ok.wav":
            return httpx.Response(302, headers={"Location": "https://cdn2.example.com/real.wav"})
        if u == "https://cdn2.example.com/real.wav":
            return httpx.Response(200, content=wav_bytes, headers={"Content-Type": "audio/wav"})
        if u == "https://audio.example.com/redir-ssrf.wav":
            return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data/"})
        if u == "https://audio.example.com/html.mp3":
            return httpx.Response(200, content=b"<html>404</html>", headers={"Content-Type": "text/html"})
        if u == "https://audio.example.com/bad-sig.wav":
            return httpx.Response(200, content=b"NOT_AUDIO_BYTES_1234", headers={"Content-Type": "audio/wav"})
        if u == "https://audio.example.com/huge.wav":
            return httpx.Response(200, content=b"RIFF" + b"\x00" * 4096, headers={"Content-Length": "4100"})
        return httpx.Response(404, content=b"Not Found", headers={"Content-Type": "text/plain"})

    transport = httpx.MockTransport(_handler)
    cache_dir = tmp_path / "url_cache"

    ok_r = fetch_and_cache_audio_url(
        "https://audio.example.com/redir-ok.wav", cache_dir, transport=transport, resolver=_resolver
    )
    assert ok_r.ok is True
    assert ok_r.detected_format == "WAV"
    assert ok_r.cached_disk_path is not None and ok_r.cached_disk_path.read_bytes() == wav_bytes

    ssrf_redir = fetch_and_cache_audio_url(
        "https://audio.example.com/redir-ssrf.wav", cache_dir, transport=transport, resolver=_resolver
    )
    assert ssrf_redir.ok is False and ssrf_redir.error_category == "unsafe_url_ssrf"

    html_r = fetch_and_cache_audio_url(
        "https://audio.example.com/html.mp3", cache_dir, transport=transport, resolver=_resolver
    )
    assert html_r.ok is False and html_r.error_category == "html_or_non_audio"

    sig_r = fetch_and_cache_audio_url(
        "https://audio.example.com/bad-sig.wav", cache_dir, transport=transport, resolver=_resolver
    )
    assert sig_r.ok is False and sig_r.error_category == "unsupported_or_invalid_audio"

    huge_r = fetch_and_cache_audio_url(
        "https://audio.example.com/huge.wav", cache_dir, max_bytes=1024, transport=transport, resolver=_resolver
    )
    assert huge_r.ok is False and huge_r.error_category == "size_limit_exceeded"

    dedup = fetch_audio_urls_deduplicated(
        ["https://audio.example.com/clip1.wav", "https://audio.example.com/clip1.wav"],
        cache_dir,
        transport=transport,
        resolver=_resolver,
    )
    assert fetch_calls["https://audio.example.com/clip1.wav"] == 1
    assert dedup["https://audio.example.com/clip1.wav"].ok is True
