"""Phase 4 tests: Audio Quality Agents, LangGraph Supervisor, Corrections, Review, Undo, DQS & Multimodal."""

from __future__ import annotations

import hashlib
import io
import os
import wave
import zipfile
from pathlib import Path
from typing import Generator

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.agents.audio import (
    AudioCorrectionAgent,
    AudioDuplicateAgent,
    AudioIntegrityAgent,
    AudioMetadataAgent,
    AudioSignalQualityAgent,
    run_audio_detection_pipeline,
    run_audio_multimodal_detection_pipeline,
)
from app.agents.image.image_supervisor import run_multimodal_detection_pipeline
from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app
from app.services.audio_evaluation_service import compute_audio_quality_scores
from app.services.audio_preprocessing import ingest_audio_bundle
from app.services.image_preprocessing import ingest_image_bundle


def _make_wav_pcm(
    samples: np.ndarray,
    sample_rate: int = 16000,
    fmt: str = "WAV",
) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples.astype(np.float32), sample_rate, format=fmt)
    return buf.getvalue()


def _tone(
    duration_s: float = 1.0,
    sample_rate: int = 16000,
    freq_hz: float = 440.0,
    amp: float = 0.35,
    channels: int = 1,
    silence_tail: float = 0.0,
    noise_std: float = 0.0,
) -> np.ndarray:
    n = int(round(duration_s * sample_rate))
    t = np.linspace(0.0, duration_s, n, endpoint=False)
    sig = amp * (0.7 * np.sin(2.0 * np.pi * freq_hz * t) + 0.3 * np.sin(2.0 * np.pi * (freq_hz * 1.5) * t))
    if noise_std > 0.0:
        rng = np.random.default_rng(42)
        sig = sig + rng.normal(0.0, noise_std, size=n)
    if silence_tail > 0.0:
        cut = int(round(n * (1.0 - silence_tail)))
        sig[cut:] = 0.0
    sig = np.clip(sig, -1.0, 1.0).astype(np.float32)
    if channels == 2:
        return np.column_stack([sig, sig * 0.9]).astype(np.float32)
    return sig


def _make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _make_png(color: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def audio_api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[dict, None, None]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    dirs = {}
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
        dirs[key] = d
        monkeypatch.setattr(get_settings(), attr, str(d))

    # Offline safety: avoid external embedding downloads if DuplicateTextAgent runs
    monkeypatch.setattr(
        "app.agents.text.duplicate_text_agent.compute_semantic_embeddings",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("No local model")),
    )

    claims = {"uid": "audio-p4-uid", "email": "audio-p4@dataguard.ai", "name": "Audio Phase4"}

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


def test_audio_agents_and_supervisor_deduplication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "AUDIO_UPLOAD_DIR", str(tmp_path / "aud"))

    clean_sig = _tone(1.0, 16000, 440.0, amp=0.30)
    clean_bytes = _make_wav_pcm(clean_sig, 16000)

    # Near duplicate (same content, slightly scaled gain -> same DSP fingerprint, different SHA-256)
    near_bytes = _make_wav_pcm(clean_sig * 0.85, 16000)

    # Quiet + 8kHz + stereo vs 16kHz mono dataset standard (~ -41 dBFS, above -45 dBFS silence floor)
    quiet_8k_stereo = _make_wav_pcm(_tone(1.0, 8000, 330.0, amp=0.015, channels=2), 8000)

    # Clipped loud signal
    clipped_sig = np.clip(_tone(1.0, 16000, 520.0, amp=1.6), -1.0, 1.0)
    clipped_bytes = _make_wav_pcm(clipped_sig, 16000)

    # Excessive silence (90% silent)
    silent_tail_bytes = _make_wav_pcm(_tone(1.0, 16000, 440.0, amp=0.25, silence_tail=0.90), 16000)

    zip_bytes = _make_zip(
        {
            "clips/a_clean.wav": clean_bytes,
            "clips/b_exact_copy.wav": clean_bytes,
            "clips/c_near_copy.wav": near_bytes,
            "clips/d_quiet_8k_stereo.wav": quiet_8k_stereo,
            "clips/e_clipped.wav": clipped_bytes,
            "clips/f_silent_tail.wav": silent_tail_bytes,
            "clips/g_corrupt.wav": b"CORRUPTED_WAV_BYTES",
        }
    )

    preprocessed = ingest_audio_bundle([("test_bundle.zip", zip_bytes)], dataset_mode="audio")
    out = run_audio_detection_pipeline(preprocessed)

    issues = out["issues"]
    issue_types = {i["issue_type"] for i in issues}
    assert "corrupted_audio" in issue_types
    assert "exact_audio_duplicate" in issue_types
    assert "near_audio_duplicate" in issue_types
    assert "abnormal_low_volume" in issue_types
    assert "audio_clipping" in issue_types
    assert "excessive_silence" in issue_types
    assert "inconsistent_sample_rate" in issue_types
    assert "inconsistent_channels" in issue_types

    # Supervisor deduplication: no duplicate tuples
    keys = [
        (
            i.get("issue_category"),
            i.get("issue_type"),
            i.get("record_id"),
            i.get("row_number"),
            i.get("field_name"),
            i.get("matched_record_id"),
        )
        for i in issues
    ]
    assert len(keys) == len(set(keys))

    # Every suggestion has reasoning, evidence, confidence, and action metadata
    suggestions = out["correction_suggestions"]
    assert len(suggestions) == len(issues)
    for s in suggestions:
        assert s["reasoning"]
        assert s["evidence"]["rule_applied"]
        assert s["evidence"]["available_actions"]
        assert 0.0 <= s["confidence"] <= 1.0


def test_audio_dqs_keeps_wer_cer_separate_and_handles_na() -> None:
    na_eval = compute_audio_quality_scores(
        total_records=3,
        readable_audio_files=0,
        issues=[
            {"issue_category": "missing_audio", "issue_type": "corrupted_audio", "record_id": "a1", "row_number": 1},
            {"issue_category": "missing_audio", "issue_type": "corrupted_audio", "record_id": "a2", "row_number": 2},
            {"issue_category": "missing_audio", "issue_type": "corrupted_audio", "record_id": "a3", "row_number": 3},
        ],
    )
    assert na_eval["is_na"] is True
    assert na_eval["overall_score"] is None
    assert na_eval["asr_metrics"]["excluded_from_dqs"] is True

    scored = compute_audio_quality_scores(
        total_records=10,
        readable_audio_files=10,
        issues=[
            {"issue_category": "audio_signal", "issue_type": "abnormal_low_volume", "record_id": "r1", "row_number": 1}
        ],
        wer=0.45,
        cer=0.22,
    )
    # WER/CER passed in must NOT alter DQS math:
    # Completeness=100 (0.30), Uniqueness=100 (0.25), Validity=90 (0.25), Consistency=100 (0.20) => 97.5
    assert scored["overall_score"] == 97.5
    assert scored["asr_metrics"]["wer"] == 0.45
    assert scored["asr_metrics"]["cer"] == 0.22
    assert scored["asr_metrics"]["excluded_from_dqs"] is True


def test_end_to_end_audio_correction_review_apply_undo_and_file_preservation(audio_api_env: dict) -> None:
    client: TestClient = audio_api_env["client"]
    audio_dir: Path = audio_api_env["dirs"]["audio"]

    clean_sig = _tone(1.0, 16000, 440.0, amp=0.30)
    clean_bytes = _make_wav_pcm(clean_sig, 16000)
    quiet_bytes = _make_wav_pcm(_tone(1.0, 8000, 330.0, amp=0.015, channels=2), 8000)
    replacement_bytes = _make_wav_pcm(_tone(1.0, 16000, 587.0, amp=0.30), 16000)

    zip_bytes = _make_zip(
        {
            "clips/c1_clean.wav": clean_bytes,
            "clips/c2_clean2.wav": _make_wav_pcm(_tone(1.0, 16000, 660.0, amp=0.28), 16000),
            "clips/c3_exact_dup.wav": clean_bytes,
            "clips/c4_quiet_8k_stereo.wav": quiet_bytes,
            "clips/c5_corrupt.wav": b"BAD_AUDIO_DATA",
        }
    )
    orig_zip_sha = hashlib.sha256(zip_bytes).hexdigest()

    # 1. Unified upload -> classify -> confirm as audio
    up = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("phase4_audio.zip", zip_bytes, "application/zip")},
    )
    assert up.status_code == 201, up.text
    pending_id = up.json()["pending_id"]

    cls_res = client.get(f"/api/datasets/unified/{pending_id}/status").json()
    assert cls_res["detected_type"] == "audio"

    conf = client.post(
        f"/api/datasets/unified/{pending_id}/confirm",
        json={"confirmed_type": "audio"},
    )
    assert conf.status_code == 201, conf.text
    dataset_id = conf.json()["dataset_id"]

    # Preview works
    prev = client.get(f"/api/audio-datasets/{dataset_id}/preview")
    assert prev.status_code == 200
    assert prev.json()["total_records"] == 5

    # 2. Run Audio analysis
    start = client.post(f"/api/audio-datasets/{dataset_id}/analyze")
    assert start.status_code == 202, start.text
    run_id = start.json()["id"]

    res = client.get(f"/api/audio-analysis/{run_id}/results")
    assert res.status_code == 200
    body = res.json()
    assert body["run"]["status"] == "completed"
    before_score = body["quality_evaluation"]["before"]["overall_score"]
    assert before_score is not None and before_score < 95.0

    suggestions = body["suggestions"]
    assert len(suggestions) >= 4

    # 3. Review workflow:
    # - Approve exact duplicate removal
    # - Approve volume normalization, sample rate resampling, channel conversion
    # - Upload replacement audio for corrupted file
    dup_sugg = next(s for s in suggestions if s["issue_type"] == "exact_audio_duplicate")
    vol_sugg = next(s for s in suggestions if s["issue_type"] == "abnormal_low_volume")
    sr_sugg = next(s for s in suggestions if s["issue_type"] == "inconsistent_sample_rate")
    ch_sugg = next(s for s in suggestions if s["issue_type"] == "inconsistent_channels")
    corrupt_sugg = next(s for s in suggestions if s["issue_type"] == "corrupted_audio")

    # Bulk approve safe signal & metadata fixes
    bulk = client.post(
        f"/api/audio-analysis/{run_id}/suggestions/bulk-decision",
        json={
            "suggestion_ids": [dup_sugg["id"], vol_sugg["id"], sr_sugg["id"], ch_sugg["id"]],
            "decision": "approved",
            "notes": "Bulk safe audio fixes",
        },
    )
    assert bulk.status_code == 200, bulk.text
    assert bulk.json()["updated_count"] == 4

    # Upload replacement audio for corrupted file (auto-approves as replace_audio)
    rep_resp = client.post(
        f"/api/audio-suggestions/{corrupt_sugg['id']}/replace-audio",
        files={"file": ("c5_fixed.wav", replacement_bytes, "audio/wav")},
    )
    assert rep_resp.status_code == 200, rep_resp.text
    assert rep_resp.json()["suggestion"]["status"] == "approved"

    # 4. Apply approved corrections -> separate cleaned ZIP + improved After DQS
    apply_resp = client.post(f"/api/audio-analysis/{run_id}/apply-corrections")
    assert apply_resp.status_code == 200, apply_resp.text
    applied = apply_resp.json()
    assert applied["applied_count"] == 5
    q_eval = applied["quality_evaluation"]
    assert q_eval["after"]["overall_score"] > q_eval["before"]["overall_score"]
    assert q_eval["comparison"]["outcome"] == "improved"
    assert q_eval["comparison"]["overall_delta"] > 0

    # Download cleaned ZIP and verify original uploaded ZIP is untouched
    dl = client.get(f"/api/audio-analysis/{run_id}/cleaned/download")
    assert dl.status_code == 200
    with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
        names = set(zf.namelist())
        assert "clips/c3_exact_dup.wav" not in names
        assert "clips/c5_fixed.wav" in names
        # Verify c4_quiet_8k_stereo.wav was resampled to 16kHz mono & normalized in cleaned copy
        with sf.SoundFile(io.BytesIO(zf.read("clips/c4_quiet_8k_stereo.wav"))) as cleaned_sf:
            assert cleaned_sf.samplerate == 16000
            assert cleaned_sf.channels == 1

    raw_files = list(audio_dir.glob("*/raw/*.zip"))
    assert len(raw_files) == 1
    assert hashlib.sha256(raw_files[0].read_bytes()).hexdigest() == orig_zip_sha

    # 5. History check
    hist = client.get(f"/api/audio-analysis/{run_id}/history")
    assert hist.status_code == 200
    assert len(hist.json()["history_batches"]) == 1
    assert len(hist.json()["decision_logs"]) >= 5

    # 6. Undo reverts applied corrections & clears after DQS
    undo = client.post(f"/api/audio-analysis/{run_id}/undo", json={"target_status": "pending"})
    assert undo.status_code == 200, undo.text
    assert undo.json()["reverted_count"] == 5
    assert undo.json()["quality_evaluation"]["after"] is None

    # Unified endpoints reflect audio dataset & run
    u_list = client.get("/api/datasets/unified?type_filter=audio").json()
    assert u_list["stats"]["audio_count"] == 1
    assert u_list["stats"]["datasets_analyzed"] == 1


def test_multimodal_audio_and_image_coordination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "AUDIO_UPLOAD_DIR", str(tmp_path / "aud_mm"))
    monkeypatch.setattr(get_settings(), "IMAGE_UPLOAD_DIR", str(tmp_path / "img_mm"))
    monkeypatch.setattr(get_settings(), "IMAGE_THUMBNAIL_DIR", str(tmp_path / "img_thumbs"))
    monkeypatch.setattr(
        "app.agents.text.duplicate_text_agent.compute_semantic_embeddings",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("No local model")),
    )

    wav_a = _make_wav_pcm(_tone(1.0, 16000, 440.0, amp=0.30), 16000)
    wav_b = _make_wav_pcm(_tone(1.0, 16000, 520.0, amp=0.015), 16000)
    mm_csv = (
        "id,audio_path,transcript,speaker_id,label\n"
        "1,audio/a.wav,Hello welcome to DataGuard AI audio evaluation.,spk_1,greeting\n"
        "2,audio/b.wav,,spk_2,GREETING\n"
        "3,audio/missing.wav,Hello welcome to DataGuard AI audio evaluation.,spk_1,greeting\n"
    ).encode("utf-8")
    mm_zip = _make_zip(
        {
            "audio/a.wav": wav_a,
            "audio/b.wav": wav_b,
            "metadata.csv": mm_csv,
        }
    )

    aud_mm = ingest_audio_bundle([("mm_audio.zip", mm_zip)], dataset_mode="multimodal")
    aud_out = run_audio_multimodal_detection_pipeline(aud_mm)
    types = {i["issue_type"] for i in aud_out["issues"]}
    assert "missing_multimodal_audio" in types
    assert "abnormal_low_volume" in types
    assert "missing_transcript" in types
    assert "inconsistent_label_format" in types
    assert "exact_duplicate" in types  # from shared DuplicateTextAgent on transcript

    # Image + Audio Multimodal coordination via existing Image Multimodal Supervisor (no duplicate Audio agents)
    combo_csv = (
        "id,image_path,audio_path,caption,label\n"
        "1,images/1.png,audio/a.wav,First multimodal sample with image and audio,positive\n"
        "2,images/2.png,audio/b.wav,Second multimodal sample with quiet audio clip,positive\n"
    ).encode("utf-8")
    combo_zip = _make_zip(
        {
            "images/1.png": _make_png((20, 100, 220)),
            "images/2.png": _make_png((200, 60, 40)),
            "audio/a.wav": wav_a,
            "audio/b.wav": wav_b,
            "metadata.csv": combo_csv,
        }
    )
    img_mm = ingest_image_bundle([("combo_mm.zip", combo_zip)], dataset_mode="multimodal")
    combo_out = run_multimodal_detection_pipeline(img_mm)
    assert "Audio Multimodal Agents" in combo_out["agent_states"]
    assert combo_out["agent_states"]["Audio Multimodal Agents"]["status"] == "completed"
    assert any(i["issue_type"] == "abnormal_low_volume" for i in combo_out["issues"])


def test_signal_transforms_keep_both_reject_skip_and_destructive_guard(audio_api_env: dict) -> None:
    client: TestClient = audio_api_env["client"]

    base_sig = _tone(1.0, 16000, 440.0, amp=0.30)
    base_bytes = _make_wav_pcm(base_sig, 16000)
    near_bytes = _make_wav_pcm(base_sig * 0.85, 16000)
    clipped_bytes = _make_wav_pcm(np.clip(_tone(1.0, 16000, 140.0, amp=1.6), -1.0, 1.0), 16000)
    silent_tail_bytes = _make_wav_pcm(_tone(1.0, 16000, 440.0, amp=0.25, silence_tail=0.90), 16000)
    noisy_bytes = _make_wav_pcm(_tone(1.0, 16000, 2200.0, amp=0.20, noise_std=0.12), 16000)

    zip_bytes = _make_zip(
        {
            "a_base.wav": base_bytes,
            "b_near.wav": near_bytes,
            "c_clipped.wav": clipped_bytes,
            "d_silent_tail.wav": silent_tail_bytes,
            "e_noisy.wav": noisy_bytes,
        }
    )

    up = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("dsp_fixes.zip", zip_bytes, "application/zip")},
    )
    assert up.status_code == 201
    pending_id = up.json()["pending_id"]
    conf = client.post(f"/api/datasets/unified/{pending_id}/confirm", json={"confirmed_type": "audio"})
    assert conf.status_code == 201
    ds_id = conf.json()["dataset_id"]

    run_id = client.post(f"/api/audio-datasets/{ds_id}/analyze").json()["id"]
    suggs = client.get(f"/api/audio-analysis/{run_id}/results").json()["suggestions"]

    near_s = next(s for s in suggs if s["issue_type"] == "near_audio_duplicate")
    clip_s = next(s for s in suggs if s["issue_type"] == "audio_clipping")
    sil_s = next(s for s in suggs if s["issue_type"] == "excessive_silence")
    noise_s = next(s for s in suggs if s["issue_type"] == "high_background_noise")

    # Destructive guard: delete_both on near_audio_duplicate without confirm_destructive fails
    guard = client.post(
        f"/api/audio-suggestions/{near_s['id']}/decision",
        json={"decision": "approved", "selected_action": "delete_both", "confirm_destructive": False},
    )
    assert guard.status_code == 400

    # Approve keep_both for near duplicate (excluded from Uniqueness penalty after apply)
    assert (
        client.post(
            f"/api/audio-suggestions/{near_s['id']}/decision",
            json={"decision": "approved", "selected_action": "keep_both"},
        ).status_code
        == 200
    )

    # Approve declip_normalize and trim_silence; reject noise suggestion (must NOT be applied)
    assert (
        client.post(
            f"/api/audio-suggestions/{clip_s['id']}/decision",
            json={"decision": "approved", "selected_action": "declip_normalize"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/audio-suggestions/{sil_s['id']}/decision",
            json={"decision": "approved", "selected_action": "trim_silence"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/audio-suggestions/{noise_s['id']}/decision",
            json={"decision": "rejected", "notes": "Keep original noisy recording untouched"},
        ).status_code
        == 200
    )

    applied = client.post(f"/api/audio-analysis/{run_id}/apply-corrections").json()
    assert applied["applied_count"] == 3  # rejected noise_s not applied
    q_eval = applied["quality_evaluation"]
    assert q_eval["after"]["uniqueness_score"] == 100.0
    assert q_eval["after"]["overall_score"] > q_eval["before"]["overall_score"]

    # Check cleaned export has trimmed d_silent_tail.wav and declipped c_clipped.wav
    dl = client.get(f"/api/audio-analysis/{run_id}/cleaned/download")
    assert dl.status_code == 200
    with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
        clipped_pcm, _ = sf.read(io.BytesIO(zf.read("c_clipped.wav")), dtype="float32")
        assert float(np.max(np.abs(clipped_pcm))) < 0.90
        trimmed_pcm, trimmed_sr = sf.read(io.BytesIO(zf.read("d_silent_tail.wav")), dtype="float32")
        assert len(trimmed_pcm) / trimmed_sr < 0.50


def test_same_speaker_multiple_recordings_not_false_positive_and_dismiss_issue(audio_api_env: dict) -> None:
    """Multiple distinct recordings from the same speaker_id must not trigger key_based_duplicate or deletion;
    exact SHA-256 audio duplicate detection remains independent; dismiss_issue clears false-positive decisions."""
    from app.agents.audio.audio_correction_agent import AudioCorrectionAgent

    client: TestClient = audio_api_env["client"]

    # Correction agent guard: conflicting key_based_duplicate or potential_key_conflict never recommends delete
    corr_agent = AudioCorrectionAgent()
    out = corr_agent.generate_suggestions(
        issues=[
            {
                "issue_category": "tabular_metadata",
                "issue_type": "key_based_duplicate",
                "severity": "medium",
                "record_id": "rec_2",
                "row_number": 2,
                "field_name": "speaker_id",
                "observed_value": "{'speaker_id': 'spk_001'}",
                "matched_record_id": "rec_1",
                "suggested_action": "manual_review",
                "explanation": "Shared speaker_id with distinct record_id and audio_path.",
                "details": {
                    "conflicting_columns": ["audio_path", "transcript"],
                    "distinct_identifier_columns": ["record_id", "audio_path"],
                },
            }
        ],
        records=[],
    )
    sugg_guard = out["suggestions"][0]
    assert sugg_guard["recommended_action"] == "manual_review"
    assert any(a["key"] == "dismiss_issue" for a in sugg_guard["evidence"]["available_actions"])

    # Build multimodal ZIP with 3 distinct recordings from speaker spk_001 + 1 exact SHA-256 audio copy
    wav_1 = _make_wav_pcm(_tone(1.0, 16000, 330.0, amp=0.28), 16000)
    wav_2 = _make_wav_pcm(_tone(1.2, 16000, 510.0, amp=0.25), 16000)
    wav_3 = _make_wav_pcm(_tone(0.9, 16000, 740.0, amp=0.30), 16000)
    meta_csv = (
        "record_id,audio_path,speaker_id,category,transcript\n"
        "rec_101,clips/spk1_take1.wav,spk_001,greeting,Hello and good morning everyone.\n"
        "rec_102,clips/spk1_take2.wav,spk_001,command,Please open the analytics report now.\n"
        "rec_103,clips/spk1_take3.wav,spk_001,question,What is the current data quality score?\n"
        "rec_104,clips/spk1_take1_copy.wav,spk_001,greeting,Thank you for checking the backup file.\n"
    ).encode("utf-8")

    zip_bytes = _make_zip(
        {
            "metadata.csv": meta_csv,
            "clips/spk1_take1.wav": wav_1,
            "clips/spk1_take2.wav": wav_2,
            "clips/spk1_take3.wav": wav_3,
            "clips/spk1_take1_copy.wav": wav_1,  # Exact SHA-256 duplicate of take1.wav
        }
    )

    up = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("same_speaker_mm.zip", zip_bytes, "application/zip")},
    )
    assert up.status_code == 201, up.text
    pending_id = up.json()["pending_id"]
    conf = client.post(f"/api/datasets/unified/{pending_id}/confirm", json={"confirmed_type": "multimodal"})
    assert conf.status_code == 201, conf.text
    ds_id = conf.json()["dataset_id"]

    run_resp = client.post(f"/api/audio-datasets/{ds_id}/analyze")
    assert run_resp.status_code == 202, run_resp.text
    run_id = run_resp.json()["id"]

    results = client.get(f"/api/audio-analysis/{run_id}/results").json()
    issues = results["issues"]
    suggs = results["suggestions"]

    # Zero false-positive key_based_duplicate on speaker_id or keep_original_delete_copy on tabular_metadata
    assert not any(i["issue_type"] == "key_based_duplicate" for i in issues)
    assert not any(
        s["issue_category"] == "tabular_metadata" and s["recommended_action"] == "keep_original_delete_copy"
        for s in suggs
    )

    # Exact SHA-256 audio duplicate between take1.wav and take1_copy.wav IS still detected
    sha_dup = next((i for i in issues if i["issue_type"] == "exact_audio_duplicate"), None)
    assert sha_dup is not None
    assert "sha256_hash" in (sha_dup.get("details") or {})

    # Mark that suggestion as false positive / dismiss_issue and apply -> keeps file & excludes from remaining issues
    sha_sugg = next(s for s in suggs if s["issue_id"] == sha_dup["id"])
    dismiss_resp = client.post(
        f"/api/audio-suggestions/{sha_sugg['id']}/decision",
        json={"decision": "approved", "selected_action": "dismiss_issue", "notes": "Intentional test fixture"},
    )
    assert dismiss_resp.status_code == 200, dismiss_resp.text
    assert dismiss_resp.json()["suggestion"]["recommended_action"] == "dismiss_issue"
    assert dismiss_resp.json()["suggestion"]["evidence"]["dismissed_false_positive"] is True

    apply_resp = client.post(f"/api/audio-analysis/{run_id}/apply-corrections")
    assert apply_resp.status_code == 200, apply_resp.text
    q_eval = apply_resp.json()["quality_evaluation"]
    assert q_eval["after"]["removed_count"] == 0
    assert q_eval["after"]["total_issues"] < q_eval["before"]["total_issues"]

    hist = client.get(f"/api/audio-analysis/{run_id}/history").json()
    assert any(log["decision"] == "dismiss_issue" for log in hist["decision_logs"])

