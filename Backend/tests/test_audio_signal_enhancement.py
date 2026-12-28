"""Regression tests for Actual Audio Signal Quality Enhancement, preservation & safety."""

from __future__ import annotations

import hashlib
import io
import os
import zipfile
from pathlib import Path
from typing import Generator

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from scipy.signal import butter, sosfilt
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app
from app.services.audio_analysis_service import _measure_lufs


def _encode_wav(samples: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(samples, -1.0, 1.0).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


@pytest.fixture()
def signal_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[dict, None, None]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    dirs = {}
    for attr, sub in (
        ("UPLOAD_DIR", "uploads"),
        ("TEXT_UPLOAD_DIR", "text"),
        ("IMAGE_UPLOAD_DIR", "images"),
        ("AUDIO_UPLOAD_DIR", "audio"),
        ("PENDING_UPLOAD_DIR", "pending"),
        ("CLEANED_DIR", "cleaned"),
    ):
        d = tmp_path / sub
        d.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(get_settings(), attr, str(d))
        dirs[sub] = d

    claims = {"uid": "sig-enh-uid", "email": "sig@dataguard.ai", "name": "Signal Tester"}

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
            yield {"client": client, "dirs": dirs, "session_local": TestingSessionLocal}
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_actual_audio_signal_enhancements_before_after_and_preservation(signal_env: dict) -> None:
    client: TestClient = signal_env["client"]
    audio_dir: Path = signal_env["dirs"]["audio"]
    sr = 16000
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False)
    rng = np.random.default_rng(7)

    # 1. Clean reference track
    sig_clean = (0.18 * np.sin(2.0 * np.pi * 550.0 * t)).astype(np.float32)

    # 2. High background noise speech-like burst + steady broadband noise floor
    burst_mask = np.where((t >= 0.35) & (t <= 1.05), 1.0, 0.0)
    speech_harm = 0.25 * (
        np.sin(2.0 * np.pi * 420.0 * t) + 0.5 * np.sin(2.0 * np.pi * 1100.0 * t)
    ) * burst_mask
    noisy_sig = (speech_harm + rng.normal(0.0, 0.08, size=len(t))).astype(np.float32)

    # 3. Abnormally low volume (-42 dBFS)
    low_vol_sig = (0.010 * np.sin(2.0 * np.pi * 520.0 * t)).astype(np.float32)

    # 4. Abnormally high volume (>-2.5 dBFS RMS hot compressed level without peak clipping)
    hot_raw = np.tanh(3.5 * np.sin(2.0 * np.pi * 480.0 * t))
    hot_sig = (hot_raw / max(float(np.max(np.abs(hot_raw))), 1e-6) * 0.88).astype(np.float32)

    # 5. Low signal clarity: strong 90 Hz mud + muted speech harmonics filtered below 350 Hz
    raw_broad = (
        0.55 * np.sin(2.0 * np.pi * 95.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 145.0 * t)
        + 0.04 * np.sin(2.0 * np.pi * 1600.0 * t)
        + 0.06 * sosfilt(butter(4, 240.0, btype="low", fs=sr, output="sos"), rng.normal(0.0, 1.0, size=len(t)))
    )
    muffled_sig = (0.35 * raw_broad / max(float(np.max(np.abs(raw_broad))), 1e-6)).astype(np.float32)

    # 6. Excessive silence (>88% leading/trailing silence around brief tone)
    sil_sig = np.zeros_like(t, dtype=np.float32)
    s0, s1 = int(0.65 * sr), int(0.80 * sr)
    sil_sig[s0:s1] = (0.25 * np.sin(2.0 * np.pi * 660.0 * t[: s1 - s0])).astype(np.float32)

    # 7. Hard clipped audio -> must be flagged for manual review!
    clipped_sig = np.clip(1.8 * np.sin(2.0 * np.pi * 320.0 * t), -1.0, 1.0).astype(np.float32)

    files_map = {
        "01_clean.wav": _encode_wav(sig_clean, sr),
        "02_noisy.wav": _encode_wav(noisy_sig, sr),
        "03_quiet.wav": _encode_wav(low_vol_sig, sr),
        "04_loud.wav": _encode_wav(hot_sig, sr),
        "05_muffled.wav": _encode_wav(muffled_sig, sr),
        "06_silence.wav": _encode_wav(sil_sig, sr),
        "07_clipped.wav": _encode_wav(clipped_sig, sr),
    }
    zip_bytes = _make_zip(files_map)
    orig_zip_sha = hashlib.sha256(zip_bytes).hexdigest()

    up = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("signal_suite.zip", zip_bytes, "application/zip")},
    )
    assert up.status_code == 201
    pending_id = up.json()["pending_id"]
    conf = client.post(f"/api/datasets/unified/{pending_id}/confirm", json={"confirmed_type": "audio"})
    assert conf.status_code == 201
    ds_id = conf.json()["dataset_id"]

    run_id = client.post(f"/api/audio-datasets/{ds_id}/analyze").json()["id"]
    res = client.get(f"/api/audio-analysis/{run_id}/results").json()
    suggs = res["suggestions"]

    noisy_s = next(s for s in suggs if s["audio_path"] == "02_noisy.wav" and s["issue_type"] == "high_background_noise")
    quiet_s = next(s for s in suggs if s["audio_path"] == "03_quiet.wav" and s["issue_type"] == "abnormal_low_volume")
    loud_s = next(s for s in suggs if s["audio_path"] == "04_loud.wav" and s["issue_type"] == "abnormal_high_volume")
    clarity_s = next(s for s in suggs if s["audio_path"] == "05_muffled.wav" and s["issue_type"] == "low_signal_clarity")
    sil_s = next(s for s in suggs if s["audio_path"] == "06_silence.wav" and s["issue_type"] == "excessive_silence")
    clip_s = next(s for s in suggs if s["audio_path"] == "07_clipped.wav" and s["issue_type"] == "audio_clipping")

    # Clean tone must NOT trigger low_signal_clarity false alarm
    assert not any(s["audio_path"] == "01_clean.wav" and s["issue_type"] == "low_signal_clarity" for s in suggs)

    # Clipping & Silence safety rules
    assert clip_s["recommended_action"] == "manual_review"
    assert clip_s["requires_manual_review"] is True
    assert "cannot reliably be recovered" in clip_s["expected_impact"].lower()
    assert sil_s["recommended_action"] == "trim_silence"
    assert sil_s["requires_manual_review"] is True

    # Approve the actionable signal enhancements + silence trim; leave clipping flagged (skip or unapproved)
    for sid in (noisy_s["id"], quiet_s["id"], loud_s["id"], clarity_s["id"], sil_s["id"]):
        dec = client.post(f"/api/audio-suggestions/{sid}/decision", json={"decision": "approved"})
        assert dec.status_code == 200, dec.text

    apply_resp = client.post(f"/api/audio-analysis/{run_id}/apply-corrections")
    assert apply_resp.status_code == 200, apply_resp.text
    applied_body = apply_resp.json()
    assert applied_body["applied_count"] == 5

    applied_by_id = {s["id"]: s for s in applied_body["suggestions"]}
    for sid in (noisy_s["id"], quiet_s["id"], loud_s["id"], clarity_s["id"], sil_s["id"]):
        assert applied_by_id[sid]["status"] == "applied"
        proc = applied_by_id[sid]["evidence"]["processing_result"]
        assert proc["processing_status"] == "applied"
        assert proc["correction_method"]
        assert proc["cleaned_audio_url"]
        assert proc["original_audio_url"]

    # Verify streaming of enhanced audio works alongside original audio
    noisy_proc = applied_by_id[noisy_s["id"]]["evidence"]["processing_result"]
    orig_stream = client.get(noisy_proc["original_audio_url"])
    enh_stream = client.get(noisy_proc["cleaned_audio_url"])
    assert orig_stream.status_code == 200
    assert enh_stream.status_code == 200
    assert enh_stream.content != orig_stream.content

    # Inspect enhanced audio payloads from cleaned ZIP
    dl = client.get(f"/api/audio-analysis/{run_id}/cleaned/download")
    assert dl.status_code == 200
    with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
        # 02_noisy.wav: background noise floor reduced / SNR improved & normalized safely
        noisy_before_nf = noisy_proc["before_metrics"]["noise_floor_db"]
        noisy_after_nf = noisy_proc["after_metrics"]["noise_floor_db"]
        assert noisy_after_nf < noisy_before_nf

        # 03_quiet.wav: boosted safely near -20 LUFS without clipping
        q_pcm, q_sr = sf.read(io.BytesIO(zf.read("03_quiet.wav")), dtype="float32")
        assert abs(_measure_lufs(q_pcm, q_sr) - (-20.0)) < 2.0
        assert float(np.max(np.abs(q_pcm))) < 0.92

        # 04_loud.wav: attenuated safely near -20 LUFS without clipping
        l_pcm, l_sr = sf.read(io.BytesIO(zf.read("04_loud.wav")), dtype="float32")
        assert abs(_measure_lufs(l_pcm, l_sr) - (-20.0)) < 2.0
        assert float(np.max(np.abs(l_pcm))) < 0.80

        # 05_muffled.wav: clarity improved conservatively
        clar_proc = applied_by_id[clarity_s["id"]]["evidence"]["processing_result"]
        assert clar_proc["after_metrics"]["clarity_score"] > clar_proc["before_metrics"]["clarity_score"]

        # 06_silence.wav: trimmed significantly shorter
        s_pcm, s_sr = sf.read(io.BytesIO(zf.read("06_silence.wav")), dtype="float32")
        assert len(s_pcm) / s_sr < 0.50

    # Verify raw original uploaded archive stayed completely unmodified
    raw_zips = list(audio_dir.glob("*/raw/*.zip"))
    assert len(raw_zips) == 1
    assert hashlib.sha256(raw_zips[0].read_bytes()).hexdigest() == orig_zip_sha


def test_signal_processing_failure_keeps_suggestion_non_applied(signal_env: dict) -> None:
    client: TestClient = signal_env["client"]
    audio_dir: Path = signal_env["dirs"]["audio"]
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    low_vol = _encode_wav((0.008 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32), sr)

    up = client.post("/api/datasets/unified/upload", files={"file": ("quiet_fail.wav", low_vol, "audio/wav")})
    pending_id = up.json()["pending_id"]
    ds_id = client.post(f"/api/datasets/unified/{pending_id}/confirm", json={"confirmed_type": "audio"}).json()["dataset_id"]
    run_id = client.post(f"/api/audio-datasets/{ds_id}/analyze").json()["id"]

    suggs = client.get(f"/api/audio-analysis/{run_id}/results").json()["suggestions"]
    vol_s = next(s for s in suggs if s["issue_type"] == "abnormal_low_volume")
    client.post(f"/api/audio-suggestions/{vol_s['id']}/decision", json={"decision": "approved"})

    # Simulate missing/corrupted source file inside extracted directory
    for extracted_file in audio_dir.glob("*/extracted/*"):
        extracted_file.unlink()

    fail_resp = client.post(f"/api/audio-analysis/{run_id}/apply-corrections")
    assert fail_resp.status_code == 422

    after_res = client.get(f"/api/audio-analysis/{run_id}/results").json()
    updated_sugg = next(s for s in after_res["suggestions"] if s["id"] == vol_s["id"])
    assert updated_sugg["status"] == "approved"
    assert updated_sugg["evidence"]["processing_result"]["processing_status"] == "failed"
    assert updated_sugg["evidence"]["processing_result"]["processing_error"]
