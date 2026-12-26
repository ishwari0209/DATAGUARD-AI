"""Phase 2 tests for Audio Preprocessing, Metadata, Streaming DSP Metrics, Hashing, Fingerprints, ZIP & URLs."""

from __future__ import annotations

import csv
import io
import json
import os
import stat
import wave
import zipfile
from pathlib import Path
from typing import Dict

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import av
import httpx
import numpy as np
import pytest
import soundfile as sf

from app.core.config import get_settings
from app.services.audio_preprocessing import (
    NUM_WAVEFORM_BINS,
    ingest_audio_bundle,
    inspect_single_audio_file,
)
from app.utils.validators import DatasetValidationError


def _synth_signal(
    duration_sec: float = 1.0,
    sample_rate: int = 16000,
    freq_hz: float = 440.0,
    amplitude: float = 0.5,
    channels: int = 1,
    silence_tail_ratio: float = 0.0,
    noise_level: float = 0.0,
    clip_factor: float = 1.0,
) -> np.ndarray:
    n = int(round(sample_rate * duration_sec))
    t = np.linspace(0, duration_sec, n, endpoint=False)
    sig = amplitude * (0.65 * np.sin(2.0 * np.pi * freq_hz * t) + 0.35 * np.sin(2.0 * np.pi * (freq_hz * 1.5) * t))
    if noise_level > 0.0:
        rng = np.random.default_rng(123)
        sig = sig + rng.normal(0.0, noise_level, size=n)
    if silence_tail_ratio > 0.0:
        cut = int(round(n * (1.0 - silence_tail_ratio)))
        sig[cut:] = 0.0
    sig = np.clip(sig * clip_factor, -1.0, 1.0).astype(np.float32)
    if channels == 2:
        return np.column_stack([sig, sig * 0.8]).astype(np.float32)
    return sig


def _encode_sf_bytes(samples: np.ndarray, sample_rate: int, fmt: str, subtype: str | None = None) -> bytes:
    buf = io.BytesIO()
    kwargs = {"format": fmt}
    if subtype:
        kwargs["subtype"] = subtype
    sf.write(buf, samples, sample_rate, **kwargs)
    return buf.getvalue()


def _encode_av_bytes(samples: np.ndarray, sample_rate: int, container_fmt: str, codec: str) -> bytes:
    buf = io.BytesIO()
    mono = (samples.mean(axis=1) if samples.ndim == 2 else samples).astype(np.float32)
    with av.open(buf, mode="w", format=container_fmt) as container:
        stream = container.add_stream(codec, rate=sample_rate, layout="mono")
        if codec == "wmav2":
            stream.cctx.bit_rate = 64000
        # Normalize array to codec's preferred sample format cleanly
        target_fmt = getattr(stream.codec_context.format, "name", "fltp")
        if "s16" in target_fmt:
            pcm = (np.clip(mono, -1.0, 1.0) * 32767.0).astype(np.int16)
            arr = pcm.reshape(1, -1)
            av_fmt = "s16"
        else:
            arr = mono.reshape(1, -1)
            av_fmt = "fltp"
        frame = av.AudioFrame.from_ndarray(arr, format=av_fmt, layout="mono")
        frame.sample_rate = sample_rate
        for pkt in stream.encode(frame):
            container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
    return buf.getvalue()


@pytest.fixture()
def audio_storage_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "audio_datasets"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(get_settings(), "AUDIO_UPLOAD_DIR", str(root))
    return root


def test_all_supported_audio_formats_metadata_extraction(tmp_path: Path) -> None:
    sig_mono = _synth_signal(duration_sec=1.0, sample_rate=16000, freq_hz=440.0, amplitude=0.45)
    sig_stereo = _synth_signal(duration_sec=1.0, sample_rate=44100, freq_hz=520.0, amplitude=0.4, channels=2)
    sig_48k = _synth_signal(duration_sec=1.0, sample_rate=48000, freq_hz=330.0, amplitude=0.4)

    samples_by_ext: Dict[str, tuple[bytes, str]] = {
        "wav": (_encode_sf_bytes(sig_mono, 16000, "WAV", "PCM_16"), "WAV"),
        "flac": (_encode_sf_bytes(sig_mono, 16000, "FLAC", "PCM_24"), "FLAC"),
        "ogg": (_encode_sf_bytes(sig_stereo, 44100, "OGG", "VORBIS"), "OGG"),
        "aiff": (_encode_sf_bytes(sig_mono, 16000, "AIFF", "PCM_16"), "AIFF"),
        "opus": (_encode_sf_bytes(sig_48k, 48000, "OGG", "OPUS"), "OPUS"),
        "mp3": (_encode_av_bytes(sig_mono, 16000, "mp3", "libmp3lame"), "MP3"),
        "aac": (_encode_av_bytes(sig_mono, 16000, "adts", "aac"), "AAC"),
        "m4a": (_encode_av_bytes(sig_mono, 16000, "ipod", "aac"), "M4A"),
        "wma": (_encode_av_bytes(sig_stereo, 44100, "asf", "wmav2"), "WMA"),
    }

    for ext, (raw_bytes, expected_fmt) in samples_by_ext.items():
        p = tmp_path / f"sample.{ext}"
        p.write_bytes(raw_bytes)
        meta = inspect_single_audio_file(p, declared_extension=ext)
        assert meta["audio_exists"] is True
        assert meta["is_readable"] is True, f"Failed decoding {ext}: {meta}"
        assert meta["is_corrupted"] is False
        assert meta["detected_format"] == expected_fmt
        assert meta["file_size"] == len(raw_bytes)
        assert meta["sha256_hash"]
        assert meta["audio_fingerprint"] and len(meta["audio_fingerprint"]) == 16
        assert 0.8 <= meta["duration_seconds"] <= 1.2
        assert meta["sample_rate"] >= 16000
        assert meta["channels"] in (1, 2)
        assert meta["codec_info"]
        assert len(meta["waveform_peaks"]) == NUM_WAVEFORM_BINS
        assert all(0.0 <= pk <= 1.0 for pk in meta["waveform_peaks"])

    # Verify explicit bit depths extracted for lossless PCM
    wav_meta = inspect_single_audio_file(tmp_path / "sample.wav", declared_extension="wav")
    flac_meta = inspect_single_audio_file(tmp_path / "sample.flac", declared_extension="flac")
    ogg_meta = inspect_single_audio_file(tmp_path / "sample.ogg", declared_extension="ogg")
    assert wav_meta["bit_depth"] == 16
    assert wav_meta["channels"] == 1
    assert flac_meta["bit_depth"] == 24
    assert ogg_meta["channels"] == 2


def test_signal_metrics_silence_clipping_noise_and_corrupted_graceful(tmp_path: Path) -> None:
    # 1. Pure silent recording
    silent = np.zeros(16000, dtype=np.float32)
    p_sil = tmp_path / "silent.wav"
    p_sil.write_bytes(_encode_sf_bytes(silent, 16000, "WAV", "PCM_16"))
    m_sil = inspect_single_audio_file(p_sil)
    assert m_sil["is_readable"] is True
    assert m_sil["silence_pct"] == 100.0
    assert m_sil["clipping_pct"] == 0.0
    assert m_sil["peak_amplitude"] == 0.0
    assert m_sil["rms_volume_db"] <= -100.0

    # 2. Heavily clipped recording
    clipped = _synth_signal(duration_sec=1.0, sample_rate=16000, amplitude=0.9, clip_factor=3.0)
    p_clip = tmp_path / "clipped.wav"
    p_clip.write_bytes(_encode_sf_bytes(clipped, 16000, "WAV", "PCM_16"))
    m_clip = inspect_single_audio_file(p_clip)
    assert m_clip["is_readable"] is True
    assert m_clip["peak_amplitude"] >= 0.99
    assert m_clip["clipping_pct"] > 20.0

    # 3. Half-silent + modest noise recording -> silence_pct ~50% + noise floor estimate
    noisy_tail_sil = _synth_signal(
        duration_sec=1.2, sample_rate=16000, amplitude=0.35, noise_level=0.02, silence_tail_ratio=0.5
    )
    p_mix = tmp_path / "mix.wav"
    p_mix.write_bytes(_encode_sf_bytes(noisy_tail_sil, 16000, "WAV", "PCM_16"))
    m_mix = inspect_single_audio_file(p_mix)
    assert 40.0 <= m_mix["silence_pct"] <= 60.0
    assert m_mix["noise_floor_db"] is not None

    # 4. Empty & corrupted files + unsupported extension handled gracefully
    p_empty = tmp_path / "empty.wav"
    p_empty.write_bytes(b"")
    m_empty = inspect_single_audio_file(p_empty)
    assert m_empty["audio_exists"] is True and m_empty["is_readable"] is False and m_empty["is_corrupted"] is True

    p_corrupt = tmp_path / "broken.mp3"
    p_corrupt.write_bytes(b"ID3_BROKEN_CORRUPT_HEADER_DATA_INVALID_FRAMES")
    m_corrupt = inspect_single_audio_file(p_corrupt)
    assert m_corrupt["audio_exists"] is True and m_corrupt["is_readable"] is False and m_corrupt["is_corrupted"] is True

    p_txt = tmp_path / "notes.txt"
    p_txt.write_bytes(b"plain text disguised")
    m_txt = inspect_single_audio_file(p_txt)
    assert m_txt["is_readable"] is False and m_txt["is_corrupted"] is False
    assert "Unsupported" in (m_txt["error_reason"] or "")


def test_hashing_and_perceptual_fingerprint_exact_vs_near_vs_distinct(tmp_path: Path) -> None:
    sig_speech_like = _synth_signal(duration_sec=1.5, sample_rate=16000, freq_hz=380.0, amplitude=0.55)
    sig_slightly_quieter = sig_speech_like * 0.7  # Gain change + MP3 re-encode (near-duplicate)
    sig_different = _synth_signal(duration_sec=1.5, sample_rate=16000, freq_hz=1850.0, amplitude=0.45, noise_level=0.05)

    p1 = tmp_path / "orig.wav"
    p1_copy = tmp_path / "renamed_copy.wav"
    p2_mp3 = tmp_path / "near.mp3"
    p3_diff = tmp_path / "different.wav"

    raw_wav = _encode_sf_bytes(sig_speech_like, 16000, "WAV", "PCM_16")
    p1.write_bytes(raw_wav)
    p1_copy.write_bytes(raw_wav)
    p2_mp3.write_bytes(_encode_av_bytes(sig_slightly_quieter, 16000, "mp3", "libmp3lame"))
    p3_diff.write_bytes(_encode_sf_bytes(sig_different, 16000, "WAV", "PCM_16"))

    m1 = inspect_single_audio_file(p1)
    m1_copy = inspect_single_audio_file(p1_copy)
    m2 = inspect_single_audio_file(p2_mp3)
    m3 = inspect_single_audio_file(p3_diff)

    assert m1["sha256_hash"] == m1_copy["sha256_hash"]
    assert m1["sha256_hash"] != m2["sha256_hash"]

    def _hamming(a: str, b: str) -> int:
        return (int(a, 16) ^ int(b, 16)).bit_count()

    dist_near = _hamming(m1["audio_fingerprint"], m2["audio_fingerprint"])
    dist_diff = _hamming(m1["audio_fingerprint"], m3["audio_fingerprint"])
    assert dist_near < dist_diff
    assert dist_near <= 12  # Near-duplicate stays very close across format + volume shift


def test_large_streaming_wav_chunked_processing(tmp_path: Path) -> None:
    # Write a 12-second stereo 48kHz PCM_16 WAV (~2.3 MB, spans multiple 32k streaming chunks cleanly)
    large_wav = tmp_path / "long_recording.wav"
    chunk_frames = 16000
    total_chunks = 36  # 576,000 frames = 12.0s across many sf.blocks iterations
    t_chunk = np.linspace(0, 1.0 / 3.0, chunk_frames, endpoint=False)
    pcm_chunk = (0.3 * np.sin(2.0 * np.pi * 440.0 * t_chunk) * 32767.0).astype(np.int16)
    stereo_pcm = np.column_stack([pcm_chunk, pcm_chunk]).tobytes()

    with wave.open(str(large_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        for _ in range(total_chunks):
            wf.writeframes(stereo_pcm)

    meta = inspect_single_audio_file(large_wav)
    assert meta["is_readable"] is True
    assert meta["sample_rate"] == 48000
    assert meta["channels"] == 2
    assert meta["bit_depth"] == 16
    assert abs(meta["duration_seconds"] - 12.0) < 0.05
    assert len(meta["waveform_peaks"]) == NUM_WAVEFORM_BINS
    assert meta["audio_fingerprint"] is not None


def test_nested_zip_extraction_security_and_url_ingestion(audio_storage_env: Path) -> None:
    sig1 = _synth_signal(duration_sec=0.5, sample_rate=16000, freq_hz=440.0)
    wav1 = _encode_sf_bytes(sig1, 16000, "WAV", "PCM_16")
    mp3_1 = _encode_av_bytes(sig1, 16000, "mp3", "libmp3lame")

    # 1. Nested ZIP of pure audio files preserves folder labels & untouched raw archive
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("dataset/speaker_a/clip1.wav", wav1)
        zf.writestr("dataset/speaker_b/clip2.mp3", mp3_1)
        zf.writestr("dataset/speaker_b/broken.flac", b"CORRUPT_FLAC_BYTES")
    zip_bytes = zbuf.getvalue()

    ds_zip = ingest_audio_bundle(files_payload=[("nested_audio.zip", zip_bytes)], dataset_mode="audio")
    assert ds_zip.dataset_mode == "audio"
    assert ds_zip.source_type == "zip"
    assert ds_zip.audio_stats["total_records"] == 3
    assert ds_zip.audio_stats["readable_audio_files"] == 2
    assert ds_zip.audio_stats["corrupted_audio_files"] == 1
    assert any(r.folder_label == "speaker_a" for r in ds_zip.records)

    # Raw archive bytes stay untouched
    raw_saved = audio_storage_env / ds_zip.bundle_id / "raw" / "nested_audio.zip"
    assert raw_saved.read_bytes() == zip_bytes

    # 2. Traversal ZIP blocked
    bad_zip = io.BytesIO()
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../outside.wav", wav1)
    with pytest.raises(DatasetValidationError):
        ingest_audio_bundle(files_payload=[("evil.zip", bad_zip.getvalue())], dataset_mode="audio")

    # 3. Multimodal CSV with audio URLs (valid, broken 404, HTML, SSRF, empty)
    csv_buf = io.StringIO(newline="")
    csv.writer(csv_buf).writerows(
        [
            ["id", "audio_url", "transcript", "speaker_id"],
            ["a1", "https://audio.example.com/u1.wav", "Hello world sample.", "spk_1"],
            ["a2", "https://audio.example.com/missing.wav", "Missing file sentence.", "spk_2"],
            ["a3", "https://audio.example.com/page.wav", "HTML disguised URL.", "spk_2"],
            ["a4", "http://127.0.0.1/secret.wav", "SSRF blocked.", "spk_3"],
            ["a5", "", "Empty audio URL.", "spk_3"],
        ]
    )
    csv_raw = csv_buf.getvalue().encode("utf-8")

    def _url_handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u == "https://audio.example.com/u1.wav":
            return httpx.Response(200, content=wav1, headers={"Content-Type": "audio/wav"})
        if u == "https://audio.example.com/page.wav":
            return httpx.Response(200, content=b"<!doctype html><html>Not audio</html>", headers={"Content-Type": "text/html"})
        return httpx.Response(404, content=b"Not Found", headers={"Content-Type": "text/plain"})

    ds_url = ingest_audio_bundle(
        files_payload=[("audio_urls.csv", csv_raw)],
        dataset_mode="multimodal",
        url_transport=httpx.MockTransport(_url_handler),
        url_resolver=lambda h, p: ["127.0.0.1"] if h in {"127.0.0.1", "localhost"} else ["93.184.216.34"],
    )
    assert ds_url.dataset_mode == "multimodal"
    assert ds_url.source_type == "url_multimodal"
    assert ds_url.selected_audio_column == "audio_url"
    assert ds_url.selected_transcript_column == "transcript"
    assert ds_url.selected_speaker_column == "speaker_id"
    by_id = {r.record_id: r for r in ds_url.records}
    assert by_id["a1"].is_readable is True and by_id["a1"].source_url == "https://audio.example.com/u1.wav"
    assert by_id["a1"].fetch_status == "fetched"
    assert by_id["a2"].fetch_status == "http_error"
    assert by_id["a3"].fetch_status == "html_or_non_audio"
    assert by_id["a4"].fetch_status == "unsafe_url_ssrf"
    assert by_id["a5"].fetch_status == "empty_url"
    assert (audio_storage_env / ds_url.bundle_id / "raw" / "audio_urls.csv").read_bytes() == csv_raw
