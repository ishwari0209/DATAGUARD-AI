"""Safe Audio & Audio-Multimodal Dataset Preprocessing, ZIP Extraction, Streaming DSP & Fingerprint Service.

Supports WAV, MP3, FLAC, OGG, M4A, AAC, WMA, AIFF, and OPUS via individual uploads,
multi-file bundles, nested ZIP archives, local metadata tables, and HTTP/HTTPS URLs.
Never mutates original uploaded bytes; uses streaming/chunked decoding so large
recordings do not exhaust memory.
"""

from __future__ import annotations

import logging
import math
import posixpath
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import urlsplit
import wave

import av
import numpy as np
import soundfile as sf
from scipy.fft import rfft, rfftfreq
from scipy.signal import lfilter, lfilter_zi

from app.services.audio_url_service import (
    SUPPORTED_AUDIO_EXTENSIONS,
    detect_audio_signature,
    fetch_audio_urls_deduplicated,
    is_http_or_https_url,
    validate_audio_magic_bytes,
)
from app.services.file_service import (
    create_audio_bundle_dirs,
    resolve_safe_audio_member_path,
)
from app.services.image_preprocessing import (
    DEFAULT_BATCH_SIZE,
    METADATA_EXTENSIONS,
    NULL_IMAGE_TOKENS,
    _iter_batches,
    _parse_metadata_table,
    _resolve_image_reference,
    compute_sha256_file,
    safe_extract_zip_bytes,
)
from app.services.text_preprocessing import (
    ID_COLUMN_CANDIDATES,
    PREFERRED_LABEL_COLUMNS,
)
from app.utils.validators import DatasetValidationError, sanitize_display_filename

logger = logging.getLogger(__name__)

NULL_AUDIO_TOKENS = NULL_IMAGE_TOKENS

AUDIO_EXT_TO_CANONICAL = {
    "wav": "WAV",
    "mp3": "MP3",
    "flac": "FLAC",
    "ogg": "OGG",
    "opus": "OPUS",
    "m4a": "M4A",
    "aac": "AAC",
    "wma": "WMA",
    "aiff": "AIFF",
    "aif": "AIFF",
}

PREFERRED_AUDIO_COLUMNS = (
    "audio",
    "audio_path",
    "audio_file",
    "audio_url",
    "sound_url",
    "recording",
    "recording_path",
    "recording_url",
    "clip_path",
    "clip_url",
    "speech",
    "speech_path",
    "speech_url",
    "wav_path",
    "mp3_path",
    "file_path",
    "filepath",
    "path",
)

FILENAME_AUDIO_COLUMNS = (
    "filename",
    "file_name",
)

PREFERRED_TRANSCRIPT_COLUMNS = (
    "transcript",
    "transcription",
    "text",
    "sentence",
    "utterance",
    "caption",
    "normalized_text",
    "prompt",
)

PREFERRED_SPEAKER_COLUMNS = (
    "speaker",
    "speaker_id",
    "client_id",
    "voice_id",
    "narrator",
    "user_id",
    "actor_id",
)

DEFAULT_STREAM_CHUNK_SAMPLES = 32768
NUM_WAVEFORM_BINS = 64
CLIPPING_THRESHOLD = 0.99
SILENCE_DB_THRESHOLD = -45.0
SILENCE_AMPLITUDE_THRESHOLD = 10.0 ** (SILENCE_DB_THRESHOLD / 20.0)


@dataclass
class PreprocessedAudioRecord:
    record_id: str
    row_number: int
    relative_path: Optional[str]
    filename: str
    audio_exists: bool
    is_readable: bool
    is_corrupted: bool
    file_size: int = 0
    sha256_hash: Optional[str] = None
    audio_fingerprint: Optional[str] = None
    duration_seconds: Optional[float] = None
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    bit_depth: Optional[int] = None
    detected_format: Optional[str] = None
    declared_extension: Optional[str] = None
    codec_info: Optional[str] = None
    peak_amplitude: Optional[float] = None
    rms_volume_db: Optional[float] = None
    silence_pct: Optional[float] = None
    clipping_pct: Optional[float] = None
    noise_floor_db: Optional[float] = None
    waveform_peaks: List[float] = field(default_factory=list)
    transcript: Optional[str] = None
    has_transcript_field: bool = False
    speaker_id: Optional[str] = None
    label: Optional[str] = None
    has_label_field: bool = False
    error_reason: Optional[str] = None
    raw_record: Dict[str, Any] = field(default_factory=dict)
    quality_metrics: Dict[str, Any] = field(default_factory=dict)
    folder_label: Optional[str] = None
    source_url: Optional[str] = None
    fetch_status: Optional[str] = None


@dataclass
class PreprocessedAudioDataset:
    dataset_mode: str  # "audio" | "multimodal"
    source_type: str
    bundle_id: str
    extracted_dir: Path
    records: List[PreprocessedAudioRecord]
    available_columns: List[str] = field(default_factory=list)
    selected_audio_column: Optional[str] = None
    selected_transcript_column: Optional[str] = None
    selected_speaker_column: Optional[str] = None
    selected_label_column: Optional[str] = None
    metadata_filename: Optional[str] = None
    metadata_file_type: Optional[str] = None
    audio_stats: Dict[str, Any] = field(default_factory=dict)
    non_audio_files: List[str] = field(default_factory=list)


def _bit_depth_from_sf_subtype(subtype: Optional[str]) -> Optional[int]:
    if not subtype:
        return None
    s = subtype.upper()
    if s in {"PCM_U8", "PCM_S8", "ALAW", "ULAW"}:
        return 8
    if s == "PCM_16":
        return 16
    if s == "PCM_24":
        return 24
    if s in {"PCM_32", "FLOAT"}:
        return 32
    if s == "DOUBLE":
        return 64
    return None


def _bit_depth_from_av_format(fmt_name: Optional[str]) -> Optional[int]:
    if not fmt_name:
        return None
    s = fmt_name.lower()
    if s.startswith("u8"):
        return 8
    if "s16" in s:
        return 16
    if "s32" in s or "flt" in s:
        return 32
    if "dbl" in s:
        return 64
    return None


class _StreamingSignalAccumulator:
    """Computes RMS, peak, silence %, clipping %, noise floor, waveform peaks, and 64-bit DSP fingerprint in O(1) memory."""

    def __init__(self, sample_rate: int, total_expected_frames: Optional[int] = None) -> None:
        self.sample_rate = max(1, int(sample_rate))
        self.total_expected_frames = (
            int(total_expected_frames) if total_expected_frames and total_expected_frames > 0 else None
        )
        self.total_samples = 0
        self.peak_amp = 0.0
        self.sum_squares = 0.0
        self.clipped_samples = 0
        self.silent_samples = 0
        self.frame_rms_db: List[float] = []
        self.wave_bins = [0.0] * NUM_WAVEFORM_BINS
        self.chunk_peaks: List[float] = []

        # 8 time buckets x 8 logarithmic frequency bands for deterministic near-dup fingerprinting
        self.band_energies = np.zeros((8, 8), dtype=np.float64)
        self._fft_frames: List[np.ndarray] = []
        self._fft_window = 512
        self._tail = np.zeros(0, dtype=np.float32)

        freqs = rfftfreq(self._fft_window, d=1.0 / self.sample_rate)
        nyq = max(100.0, self.sample_rate / 2.0)
        edges = np.geomspace(40.0, nyq, num=9)
        self._band_masks = [
            (freqs >= edges[b]) & (freqs < edges[b + 1] if b < 7 else freqs <= edges[b + 1])
            for b in range(8)
        ]

        # Spectral clarity band masks & narrowband tone tracking
        self._low_mud_mask = (freqs >= 30.0) & (freqs < 300.0)
        self._presence_mask = (freqs >= 300.0) & (freqs <= min(3500.0, nyq))
        self._upper_clarity_mask = (freqs >= min(1200.0, nyq * 0.5)) & (freqs <= min(6000.0, nyq))
        self._high_tone_mask = freqs >= 260.0
        self.low_mud_power = 0.0
        self.presence_power = 0.0
        self.upper_clarity_power = 0.0
        self.total_spec_power = 0.0
        self.max_tone_bin_power = 0.0
        self.total_high_tone_power = 0.0

        # ITU-R BS.1770-4 K-weighting streaming filters (Stage 1 shelf + Stage 2 RLB high-pass)
        fs = max(4000.0, float(self.sample_rate))
        k1 = math.tan(math.pi * min(1681.974450955533, fs * 0.45) / fs)
        vh = 10.0 ** (3.999843853973347 / 20.0)
        vb = vh ** 0.4996667741545416
        q1 = 0.7071752369554196
        a0_1 = 1.0 + k1 / q1 + k1 * k1
        self._kw_b1 = np.array(
            [(vh + vb * k1 / q1 + k1 * k1) / a0_1, 2.0 * (k1 * k1 - vh) / a0_1, (vh - vb * k1 / q1 + k1 * k1) / a0_1],
            dtype=np.float64,
        )
        self._kw_a1 = np.array([1.0, 2.0 * (k1 * k1 - 1.0) / a0_1, (1.0 - k1 / q1 + k1 * k1) / a0_1], dtype=np.float64)
        self._kw_zi1 = np.zeros(2, dtype=np.float64)

        k2 = math.tan(math.pi * min(38.13547087602444, fs * 0.25) / fs)
        q2 = 0.5003270373238773
        a0_2 = 1.0 + k2 / q2 + k2 * k2
        self._kw_b2 = np.array([1.0 / a0_2, -2.0 / a0_2, 1.0 / a0_2], dtype=np.float64)
        self._kw_a2 = np.array([1.0, 2.0 * (k2 * k2 - 1.0) / a0_2, (1.0 - k2 / q2 + k2 * k2) / a0_2], dtype=np.float64)
        self._kw_zi2 = np.zeros(2, dtype=np.float64)
        self.kw_sum_squares = 0.0

    def update(self, chunk: np.ndarray) -> None:
        """Accumulate metrics from one audio chunk shape (N,) or (N, C) in float32."""
        if chunk.size == 0:
            return
        if chunk.ndim == 2:
            mono = chunk.mean(axis=1, dtype=np.float32) if chunk.shape[1] > 1 else chunk[:, 0].astype(np.float32, copy=False)
        else:
            mono = chunk.astype(np.float32, copy=False)

        if not np.all(np.isfinite(mono)):
            mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0)

        n = len(mono)
        if n == 0:
            return

        abs_mono = np.abs(mono)
        chunk_peak = float(np.max(abs_mono))
        if chunk_peak > self.peak_amp:
            self.peak_amp = chunk_peak

        self.clipped_samples += int(np.count_nonzero(abs_mono >= CLIPPING_THRESHOLD))
        self.sum_squares += float(np.sum(mono.astype(np.float64) ** 2))
        try:
            k_stage1, self._kw_zi1 = lfilter(self._kw_b1, self._kw_a1, mono.astype(np.float64), zi=self._kw_zi1)
            k_stage2, self._kw_zi2 = lfilter(self._kw_b2, self._kw_a2, k_stage1, zi=self._kw_zi2)
            self.kw_sum_squares += float(np.sum(k_stage2 ** 2))
        except Exception:
            self.kw_sum_squares += float(np.sum(mono.astype(np.float64) ** 2))

        # 25 ms subframe analysis for silence percentage & noise floor
        sub_len = max(64, int(round(self.sample_rate * 0.025)))
        for start in range(0, n, sub_len):
            sub = mono[start : start + sub_len]
            sub_rms = float(np.sqrt(np.mean(sub.astype(np.float64) ** 2)))
            if sub_rms < SILENCE_AMPLITUDE_THRESHOLD:
                self.silent_samples += len(sub)
            elif len(self.frame_rms_db) < 4000:
                self.frame_rms_db.append(20.0 * math.log10(max(sub_rms, 1e-10)))

        # Waveform peaks in fixed 64 bins when expected length known, or downsampled chunk list
        if self.total_expected_frames:
            start_pos = self.total_samples
            end_pos = min(self.total_expected_frames, start_pos + n)
            b_start = min(NUM_WAVEFORM_BINS - 1, int((start_pos * NUM_WAVEFORM_BINS) // self.total_expected_frames))
            b_end = min(NUM_WAVEFORM_BINS - 1, int((max(start_pos, end_pos - 1) * NUM_WAVEFORM_BINS) // self.total_expected_frames))
            if b_start == b_end:
                if chunk_peak > self.wave_bins[b_start]:
                    self.wave_bins[b_start] = chunk_peak
            else:
                for b in range(b_start, b_end + 1):
                    lo = max(0, int((b * self.total_expected_frames) // NUM_WAVEFORM_BINS) - start_pos)
                    hi = min(n, int(((b + 1) * self.total_expected_frames) // NUM_WAVEFORM_BINS) - start_pos)
                    if hi > lo:
                        val = float(np.max(abs_mono[lo:hi]))
                        if val > self.wave_bins[b]:
                            self.wave_bins[b] = val
        else:
            if len(self.chunk_peaks) < 2048:
                self.chunk_peaks.append(chunk_peak)

        # Accumulate spectral band energy in fixed 512-sample FFT frames without retaining PCM
        combined = np.concatenate([self._tail, mono]) if len(self._tail) else mono
        hop = self._fft_window
        usable = (len(combined) // hop) * hop
        if usable > 0:
            frames = combined[:usable].reshape(-1, hop)
            specs = np.abs(rfft(frames, axis=1)) ** 2
            frame_count = specs.shape[0]
            self.total_spec_power += float(np.sum(specs))
            if np.any(self._low_mud_mask):
                self.low_mud_power += float(np.sum(specs[:, self._low_mud_mask]))
            if np.any(self._presence_mask):
                self.presence_power += float(np.sum(specs[:, self._presence_mask]))
            if np.any(self._upper_clarity_mask):
                self.upper_clarity_power += float(np.sum(specs[:, self._upper_clarity_mask]))
            if np.any(self._high_tone_mask):
                hi_specs = specs[:, self._high_tone_mask]
                self.total_high_tone_power += float(np.sum(hi_specs))
                peak_per_bin = float(np.max(np.mean(hi_specs, axis=0))) * frame_count
                if peak_per_bin > self.max_tone_bin_power:
                    self.max_tone_bin_power = peak_per_bin
            band_pow = np.column_stack(
                [specs[:, mask].sum(axis=1) if np.any(mask) else np.zeros(frame_count) for mask in self._band_masks]
            )
            for idx_f in range(frame_count):
                pos_samples = self.total_samples + idx_f * hop
                if self.total_expected_frames:
                    tb = min(7, int((pos_samples * 8) // self.total_expected_frames))
                    self.band_energies[tb] += band_pow[idx_f]
                elif len(self._fft_frames) < 4096:
                    self._fft_frames.append(band_pow[idx_f])
            self._tail = combined[usable:]
        else:
            self._tail = combined

        self.total_samples += n

    def _compute_fingerprint_hex(self) -> Optional[str]:
        if self._fft_frames and float(np.sum(self.band_energies)) == 0.0:
            splits = np.array_split(np.asarray(self._fft_frames, dtype=np.float64), 8)
            for tb, grp in enumerate(splits):
                if grp.size:
                    self.band_energies[tb] = grp.mean(axis=0)
        if self.total_samples < 64 or float(np.sum(self.band_energies)) <= 0.0:
            return None
        mat = np.log1p(self.band_energies)
        # Normalize energy so modest gain changes remain close in Hamming space
        mean_val = float(np.mean(mat))
        bits = 0
        # 64-bit delta descriptor: row-wise frequency tilt + temporal change
        bit_pos = 0
        for t in range(8):
            for b in range(8):
                val = mat[t, b]
                ref = mat[t, (b + 1) % 8] if b < 7 else mean_val
                if val >= ref:
                    bits |= 1 << bit_pos
                bit_pos += 1
        return f"{bits:016x}"

    def finalize(self) -> Dict[str, Any]:
        if self.total_samples <= 0:
            return {
                "duration_seconds": 0.0,
                "peak_amplitude": 0.0,
                "rms_volume_db": -120.0,
                "silence_pct": 100.0,
                "clipping_pct": 0.0,
                "noise_floor_db": None,
                "waveform_peaks": [0.0] * NUM_WAVEFORM_BINS,
                "audio_fingerprint": None,
            }

        duration_sec = round(self.total_samples / float(self.sample_rate), 4)
        rms = math.sqrt(self.sum_squares / float(self.total_samples))
        rms_db = round(max(-120.0, 20.0 * math.log10(max(rms, 1e-10))), 2)
        kw_mean_sq = max(self.kw_sum_squares / float(self.total_samples), 1e-12)
        loudness_lufs = round(max(-120.0, -0.691 + 10.0 * math.log10(kw_mean_sq)), 2)
        silence_pct = round(min(100.0, 100.0 * self.silent_samples / float(self.total_samples)), 2)
        clipping_pct = round(min(100.0, 100.0 * self.clipped_samples / float(self.total_samples)), 3)

        noise_floor_db: Optional[float] = None
        if len(self.frame_rms_db) >= 5:
            noise_floor_db = round(float(np.percentile(self.frame_rms_db, 10)), 2)
        estimated_snr_db: Optional[float] = (
            round(rms_db - noise_floor_db, 2) if noise_floor_db is not None else None
        )

        tot_spec = max(self.total_spec_power, 1e-12)
        low_mud_ratio = round(self.low_mud_power / tot_spec, 4)
        presence_ratio = round(self.presence_power / tot_spec, 4)
        upper_clarity_ratio = round(self.upper_clarity_power / tot_spec, 4)
        tonality_ratio = (
            round(self.max_tone_bin_power / max(self.total_high_tone_power, 1e-12), 4)
            if self.total_high_tone_power > 0
            else 0.0
        )
        is_pure_tone = bool(tonality_ratio >= 0.55 and low_mud_ratio < 0.45)

        if silence_pct >= 99.0 or self.total_spec_power <= 1e-12:
            clarity_score = 0.0
        elif is_pure_tone:
            snr_part = min(1.0, max(0.0, ((estimated_snr_db if estimated_snr_db is not None else 25.0) + 5.0) / 35.0))
            clarity_score = round(max(0.0, min(100.0, 72.0 + 25.0 * snr_part - min(30.0, clipping_pct * 4.0))), 1)
        else:
            snr_norm = (
                min(1.0, max(0.0, (estimated_snr_db - 2.0) / 28.0))
                if estimated_snr_db is not None
                else 0.65
            )
            articulation_norm = min(1.0, (presence_ratio * 0.65 + upper_clarity_ratio * 1.15) / 0.55)
            mud_penalty = max(0.0, (low_mud_ratio - 0.55) * 18.0)
            clip_penalty = min(25.0, clipping_pct * 4.0)
            raw_clarity = 14.0 + snr_norm * 36.0 + articulation_norm * 48.0 - mud_penalty - clip_penalty
            clarity_score = round(max(0.0, min(100.0, raw_clarity)), 1)

        if self.total_expected_frames:
            peaks = [round(min(1.0, max(0.0, float(v))), 4) for v in self.wave_bins]
        elif self.chunk_peaks:
            arr = np.asarray(self.chunk_peaks, dtype=np.float32)
            idx_bins = np.array_split(arr, NUM_WAVEFORM_BINS)
            peaks = [round(min(1.0, max(0.0, float(np.max(b)) if b.size else 0.0)), 4) for b in idx_bins]
        else:
            peaks = [0.0] * NUM_WAVEFORM_BINS

        return {
            "duration_seconds": duration_sec,
            "peak_amplitude": round(min(1.0, max(0.0, float(self.peak_amp))), 4),
            "rms_volume_db": rms_db,
            "loudness_lufs": loudness_lufs,
            "silence_pct": silence_pct,
            "clipping_pct": clipping_pct,
            "noise_floor_db": noise_floor_db,
            "estimated_snr_db": estimated_snr_db,
            "clarity_score": clarity_score,
            "low_mud_ratio": low_mud_ratio,
            "presence_ratio": presence_ratio,
            "upper_clarity_ratio": upper_clarity_ratio,
            "is_pure_tone": is_pure_tone,
            "waveform_peaks": peaks,
            "audio_fingerprint": self._compute_fingerprint_hex(),
        }


def inspect_single_audio_file(
    file_path: Path,
    *,
    declared_extension: Optional[str] = None,
) -> Dict[str, Any]:
    """Streamingly inspect one audio file's integrity, container format, metadata, DSP metrics, and fingerprint."""
    ext = (declared_extension or file_path.suffix.lstrip(".") or "").lower().strip()
    if not file_path.is_file():
        return {
            "audio_exists": False,
            "is_readable": False,
            "is_corrupted": False,
            "file_size": 0,
            "declared_extension": ext or None,
            "error_reason": "Audio file does not exist.",
        }

    file_size = int(file_path.stat().st_size)
    sha256_hash = compute_sha256_file(file_path)
    if file_size == 0:
        return {
            "audio_exists": True,
            "is_readable": False,
            "is_corrupted": True,
            "file_size": 0,
            "sha256_hash": sha256_hash,
            "declared_extension": ext or None,
            "error_reason": "Audio file is 0 bytes (empty file).",
        }

    with file_path.open("rb") as fh:
        head = fh.read(256)

    sig_fmt = detect_audio_signature(head)
    sig_ok, _, sig_err = validate_audio_magic_bytes(head, ext)
    if not sig_ok and ext and ext not in SUPPORTED_AUDIO_EXTENSIONS:
        return {
            "audio_exists": True,
            "is_readable": False,
            "is_corrupted": False,
            "file_size": file_size,
            "sha256_hash": sha256_hash,
            "declared_extension": ext,
            "error_reason": f"Unsupported file format '.{ext}'.",
        }

    # Stream-decode via SoundFile first (WAV, FLAC, OGG, OPUS, AIFF, MP3), fallback to PyAV (M4A, AAC, WMA, MP3)
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    bit_depth: Optional[int] = None
    detected_format: Optional[str] = sig_fmt or AUDIO_EXT_TO_CANONICAL.get(ext)
    codec_info: Optional[str] = None
    signal_stats: Optional[Dict[str, Any]] = None
    decode_errors: List[str] = []

    try:
        with sf.SoundFile(str(file_path), mode="r") as snd:
            sample_rate = int(snd.samplerate)
            channels = int(snd.channels)
            bit_depth = _bit_depth_from_sf_subtype(snd.subtype)
            fmt_upper = str(snd.format or "").upper()
            if fmt_upper in {"WAV", "FLAC", "AIFF", "OGG", "MP3"}:
                if fmt_upper == "OGG" and "OPUS" in str(snd.subtype or "").upper():
                    detected_format = "OPUS"
                else:
                    detected_format = sig_fmt or fmt_upper
            codec_info = f"{snd.format}/{snd.subtype}".strip("/")
            expected_frames = int(snd.frames) if snd.frames and snd.frames > 0 else None

            acc = _StreamingSignalAccumulator(sample_rate=sample_rate, total_expected_frames=expected_frames)
            for block in snd.blocks(blocksize=DEFAULT_STREAM_CHUNK_SAMPLES, dtype="float32", always_2d=True):
                acc.update(block)
            signal_stats = acc.finalize()
            if signal_stats["duration_seconds"] <= 0 and ext == "wav":
                # Verify empty-frame WAV via wave module cleanly
                raise ValueError("Audio stream contains zero decodable frames.")
    except Exception as sf_exc:
        decode_errors.append(f"soundfile: {sf_exc}")
        try:
            with av.open(str(file_path), mode="r") as container:
                audio_streams = [s for s in container.streams if s.type == "audio"]
                if not audio_streams:
                    raise ValueError("Container contains no audio streams.")
                stream = audio_streams[0]
                sample_rate = int(stream.cctx.sample_rate or 16000)
                channels = int(stream.cctx.channels or 1)
                codec_name = str(stream.codec_context.name or "unknown")
                codec_info = codec_name
                bit_depth = _bit_depth_from_av_format(getattr(stream.codec_context.format, "name", None))

                if detected_format is None or detected_format not in AUDIO_EXT_TO_CANONICAL.values():
                    if "aac" in codec_name.lower():
                        detected_format = "M4A" if ext == "m4a" else "AAC"
                    elif "wmav" in codec_name.lower():
                        detected_format = "WMA"
                    elif "opus" in codec_name.lower():
                        detected_format = "OPUS"
                    elif "vorbis" in codec_name.lower():
                        detected_format = "OGG"
                    elif "mp3" in codec_name.lower():
                        detected_format = "MP3"
                    elif "flac" in codec_name.lower():
                        detected_format = "FLAC"
                    elif "pcm" in codec_name.lower():
                        detected_format = sig_fmt or AUDIO_EXT_TO_CANONICAL.get(ext, "WAV")

                est_frames = None
                if stream.duration and stream.time_base and sample_rate:
                    est_frames = int(float(stream.duration * stream.time_base) * sample_rate)

                acc = _StreamingSignalAccumulator(sample_rate=sample_rate, total_expected_frames=est_frames)
                resampler = av.AudioResampler(format="flt", layout="mono" if channels == 1 else "stereo", rate=sample_rate)
                decoded_any = False
                for frame in container.decode(stream):
                    for out_frame in resampler.resample(frame):
                        arr = out_frame.to_ndarray()
                        # PyAV planar/packed normalization to (N, C)
                        if arr.ndim == 2:
                            if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
                                arr = arr.T
                        else:
                            arr = arr.reshape(-1, channels or 1)
                        acc.update(arr.astype(np.float32, copy=False))
                        decoded_any = True

                # Flush resampler
                for out_frame in resampler.resample(None):
                    arr = out_frame.to_ndarray()
                    if arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
                        arr = arr.T
                    elif arr.ndim == 1:
                        arr = arr.reshape(-1, channels or 1)
                    acc.update(arr.astype(np.float32, copy=False))
                    decoded_any = True

                if not decoded_any:
                    raise ValueError("No decodable audio frames in container.")
                signal_stats = acc.finalize()
        except Exception as av_exc:
            decode_errors.append(f"av: {av_exc}")
            # Final fallback to stdlib wave only for header inspection clarity
            try:
                if ext == "wav" and sig_fmt == "WAV":
                    with wave.open(str(file_path), "rb") as wf:
                        wf.getparams()
            except Exception as w_exc:
                decode_errors.append(f"wave: {w_exc}")

            is_supported_ext = ext in SUPPORTED_AUDIO_EXTENSIONS or sig_ok
            err_msg = sig_err if (not sig_ok and decode_errors) else "; ".join(decode_errors)
            return {
                "audio_exists": True,
                "is_readable": False,
                "is_corrupted": is_supported_ext,
                "file_size": file_size,
                "sha256_hash": sha256_hash,
                "declared_extension": ext or None,
                "detected_format": sig_fmt,
                "error_reason": f"Failed to decode audio stream: {err_msg}",
            }

    assert signal_stats is not None
    return {
        "audio_exists": True,
        "is_readable": True,
        "is_corrupted": False,
        "file_size": file_size,
        "sha256_hash": sha256_hash,
        "audio_fingerprint": signal_stats["audio_fingerprint"],
        "duration_seconds": signal_stats["duration_seconds"],
        "sample_rate": sample_rate,
        "channels": channels,
        "bit_depth": bit_depth,
        "detected_format": detected_format,
        "declared_extension": ext or None,
        "codec_info": codec_info,
        "peak_amplitude": signal_stats["peak_amplitude"],
        "rms_volume_db": signal_stats["rms_volume_db"],
        "silence_pct": signal_stats["silence_pct"],
        "clipping_pct": signal_stats["clipping_pct"],
        "noise_floor_db": signal_stats["noise_floor_db"],
        "waveform_peaks": signal_stats["waveform_peaks"],
        "quality_metrics": {
            "duration_seconds": signal_stats["duration_seconds"],
            "sample_rate": sample_rate,
            "channels": channels,
            "bit_depth": bit_depth,
            "rms_volume_db": signal_stats["rms_volume_db"],
            "loudness_lufs": signal_stats.get("loudness_lufs"),
            "peak_amplitude": signal_stats["peak_amplitude"],
            "silence_pct": signal_stats["silence_pct"],
            "clipping_pct": signal_stats["clipping_pct"],
            "noise_floor_db": signal_stats["noise_floor_db"],
            "estimated_snr_db": signal_stats.get("estimated_snr_db"),
            "clarity_score": signal_stats.get("clarity_score"),
            "low_mud_ratio": signal_stats.get("low_mud_ratio"),
            "presence_ratio": signal_stats.get("presence_ratio"),
            "upper_clarity_ratio": signal_stats.get("upper_clarity_ratio"),
            "is_pure_tone": signal_stats.get("is_pure_tone"),
        },
        "error_reason": None,
    }


def _looks_like_audio_ref(val: Any) -> bool:
    if val is None:
        return False
    s = str(val).strip()
    if not s or s.lower() in NULL_AUDIO_TOKENS:
        return False
    if is_http_or_https_url(s):
        path_part = urlsplit(s).path or ""
        ext = Path(path_part).suffix.lower().lstrip(".")
        if ext in SUPPORTED_AUDIO_EXTENSIONS:
            return True
        if any(tok in s.lower() for tok in ("format=wav", "format=mp3", "format=flac", "/audio/", "/recordings/", "/clips/")):
            return True
        return False
    ext = Path(s.replace("\\", "/")).suffix.lower().lstrip(".")
    return ext in SUPPORTED_AUDIO_EXTENSIONS


def detect_audio_columns(
    columns: List[str],
    rows: List[Dict[str, Any]],
    available_audio_paths: Optional[Iterable[str]] = None,
    requested_audio_col: Optional[str] = None,
    requested_transcript_col: Optional[str] = None,
    requested_speaker_col: Optional[str] = None,
    requested_label_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Identify audio reference column, optional transcript, speaker, and label columns."""
    available_set = {p.replace("\\", "/").lstrip("./") for p in (available_audio_paths or [])}
    available_lower_map = {p.lower(): p for p in available_set}
    available_basenames: Dict[str, List[str]] = {}
    for p in available_set:
        available_basenames.setdefault(posixpath.basename(p).lower(), []).append(p)

    def _resolve_local_match(val_str: str) -> Optional[str]:
        norm_v = posixpath.normpath(val_str.replace("\\", "/")).lstrip("./")
        if norm_v in available_set:
            return norm_v
        low_v = norm_v.lower()
        if low_v in available_lower_map:
            return available_lower_map[low_v]
        for low_key, orig_p in available_lower_map.items():
            if low_key.endswith("/" + low_v):
                return orig_p
        base_matches = available_basenames.get(posixpath.basename(low_v), [])
        if len(base_matches) == 1:
            return base_matches[0]
        if base_matches:
            return base_matches[0]
        return None

    audio_col: Optional[str] = requested_audio_col if requested_audio_col in columns else None
    matched_count_best = 0

    if audio_col is None:
        best_score = -1.0
        for col in columns:
            vals = [r.get(col) for r in rows[:200]]
            non_null = [str(v).strip() for v in vals if v is not None and str(v).strip() != ""]
            if not non_null:
                continue
            ext_hits = sum(1 for v in non_null if _looks_like_audio_ref(v))
            url_hits = sum(1 for v in non_null if is_http_or_https_url(v))
            match_hits = sum(1 for v in non_null if _resolve_local_match(v) is not None)
            col_low = col.strip().lower()
            if col_low in PREFERRED_AUDIO_COLUMNS:
                name_bonus = 2.5
            elif col_low in FILENAME_AUDIO_COLUMNS:
                name_bonus = 1.8
            elif "audio" in col_low or "speech" in col_low or "recording" in col_low or "sound" in col_low:
                name_bonus = 1.2
            else:
                name_bonus = 0.0
            score = (ext_hits / len(non_null)) * 3.5 + (match_hits / len(non_null)) * 5.0 + name_bonus
            if (ext_hits > 0 or match_hits > 0 or (col_low in PREFERRED_AUDIO_COLUMNS and url_hits > 0)) and score > best_score:
                best_score = score
                audio_col = col
                matched_count_best = match_hits
    else:
        for r in rows[:200]:
            v = r.get(audio_col)
            if v is not None and _resolve_local_match(str(v).strip()) is not None:
                matched_count_best += 1

    matched_paths_seen: Set[str] = set()
    missing_audio_refs: List[str] = []
    if audio_col and available_set:
        for idx, r in enumerate(rows[:200], start=1):
            raw_v = r.get(audio_col)
            s_v = "" if raw_v is None else str(raw_v).strip()
            if not s_v or s_v.lower() in NULL_AUDIO_TOKENS:
                missing_audio_refs.append(f"row_{idx} (empty)")
                continue
            if is_http_or_https_url(s_v):
                continue
            matched_rel = _resolve_local_match(s_v)
            if matched_rel is not None:
                matched_paths_seen.add(matched_rel)
            else:
                missing_audio_refs.append(s_v)
    unmatched_audio_files = sorted(p for p in available_set if p not in matched_paths_seen)

    transcript_col: Optional[str] = (
        requested_transcript_col
        if (requested_transcript_col and requested_transcript_col in columns and requested_transcript_col != audio_col)
        else None
    )
    if requested_transcript_col is None:
        lower_cols = {c.lower(): c for c in columns if c != audio_col}
        for hint in PREFERRED_TRANSCRIPT_COLUMNS:
            if hint in lower_cols:
                transcript_col = lower_cols[hint]
                break

    speaker_col: Optional[str] = (
        requested_speaker_col
        if (requested_speaker_col and requested_speaker_col in columns and requested_speaker_col not in {audio_col, transcript_col})
        else None
    )
    if requested_speaker_col is None:
        lower_cols = {c.lower(): c for c in columns if c not in {audio_col, transcript_col}}
        for hint in PREFERRED_SPEAKER_COLUMNS:
            if hint in lower_cols:
                speaker_col = lower_cols[hint]
                break

    label_col: Optional[str] = None
    if requested_label_col is not None:
        if requested_label_col != "" and requested_label_col in columns and requested_label_col not in {audio_col, transcript_col}:
            label_col = requested_label_col
    else:
        lower_cols = {c.lower(): c for c in columns if c not in {audio_col, transcript_col, speaker_col}}
        for hint in PREFERRED_LABEL_COLUMNS:
            if hint in lower_cols:
                label_col = lower_cols[hint]
                break

    return {
        "audio_column": audio_col,
        "transcript_column": transcript_col,
        "speaker_column": speaker_col,
        "label_column": label_col,
        "sample_matched_audio": matched_count_best,
        "missing_audio_count": len(missing_audio_refs),
        "missing_audio_refs": missing_audio_refs[:15],
        "unmatched_audio_count": len(unmatched_audio_files),
        "unmatched_audio_files": unmatched_audio_files[:15],
    }


def _compute_audio_stats(records: List[PreprocessedAudioRecord]) -> Dict[str, Any]:
    format_counts: Counter = Counter()
    sr_counts: Counter = Counter()
    ch_counts: Counter = Counter()
    durations: List[float] = []
    total_size = 0
    readable_count = 0
    corrupted_count = 0
    missing_count = 0

    for rec in records:
        total_size += int(rec.file_size or 0)
        if not rec.audio_exists:
            missing_count += 1
        elif rec.is_corrupted or not rec.is_readable:
            corrupted_count += 1
        else:
            readable_count += 1
            if rec.detected_format:
                format_counts[rec.detected_format] += 1
            if rec.sample_rate:
                sr_counts[str(rec.sample_rate)] += 1
            if rec.channels:
                ch_counts[str(rec.channels)] += 1
            if rec.duration_seconds is not None:
                durations.append(float(rec.duration_seconds))

    return {
        "total_records": len(records),
        "readable_audio_files": readable_count,
        "corrupted_audio_files": corrupted_count,
        "missing_audio_files": missing_count,
        "total_audio_bytes": total_size,
        "total_duration_seconds": round(sum(durations), 3),
        "avg_duration_seconds": round(sum(durations) / len(durations), 3) if durations else 0.0,
        "min_duration_seconds": round(min(durations), 3) if durations else 0.0,
        "max_duration_seconds": round(max(durations), 3) if durations else 0.0,
        "formats": dict(format_counts),
        "sample_rates": dict(sr_counts),
        "channels": dict(ch_counts),
        "dominant_format": format_counts.most_common(1)[0][0] if format_counts else None,
        "dominant_sample_rate": int(sr_counts.most_common(1)[0][0]) if sr_counts else None,
        "dominant_channels": int(ch_counts.most_common(1)[0][0]) if ch_counts else None,
    }


def ingest_audio_bundle(
    files_payload: List[Tuple[str, bytes]],
    *,
    dataset_mode: str = "audio",
    selected_audio_column: Optional[str] = None,
    selected_transcript_column: Optional[str] = None,
    selected_speaker_column: Optional[str] = None,
    selected_label_column: Optional[str] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    url_transport: Any = None,
    url_resolver: Optional[Callable[[str, int], List[str]]] = None,
) -> PreprocessedAudioDataset:
    """Persist raw audio/metadata immutably, safely extract ZIPs, fetch URLs securely, and stream-extract features."""
    if not files_payload:
        raise DatasetValidationError("No files provided for audio dataset ingestion.")

    bundle_id, bundle_dir, extracted_dir = create_audio_bundle_dirs()
    raw_dir = bundle_dir / "raw"
    url_cache_dir = bundle_dir / "url_cache"

    try:
        extracted_audio: List[str] = []
        extracted_metadata: List[str] = []
        non_audio_files: List[str] = []
        source_type = "multi_audio"

        def _classify_extracted(entries: List[str]) -> Tuple[List[str], List[str]]:
            auds: List[str] = []
            others: List[str] = []
            for p in entries:
                ext = Path(p).suffix.lower().lstrip(".")
                if ext in SUPPORTED_AUDIO_EXTENSIONS:
                    auds.append(p)
                else:
                    others.append(p)
            return auds, others

        if len(files_payload) == 1 and Path(files_payload[0][0]).suffix.lower().lstrip(".") == "zip":
            raw_name, raw_bytes = files_payload[0]
            clean_zip_name = sanitize_display_filename(raw_name)
            (raw_dir / clean_zip_name).write_bytes(raw_bytes)
            manifest = safe_extract_zip_bytes(raw_bytes, extracted_dir)
            extracted_metadata = manifest["metadata_entries"]
            auds, leftover = _classify_extracted([*manifest["other_entries"], *manifest["image_entries"]])
            extracted_audio = sorted(auds)
            non_audio_files = sorted(leftover)
            source_type = "multimodal_zip" if (dataset_mode == "multimodal" or extracted_metadata) else "zip"
        else:
            if len(files_payload) == 1:
                source_type = "single_audio"
            elif dataset_mode == "multimodal":
                source_type = "multimodal_bundle"

            seen_rel: Set[str] = set()
            for raw_name, raw_bytes in files_payload:
                norm_raw = (raw_name or "").replace("\\", "/").strip("/")
                parts = [seg for seg in norm_raw.split("/") if seg and seg != "."]
                if len(parts) > 1 and ".." not in parts and ":" not in parts[0]:
                    rel_candidate = "/".join(sanitize_display_filename(seg) for seg in parts)
                else:
                    rel_candidate = sanitize_display_filename(raw_name)

                clean_name = sanitize_display_filename(raw_name)
                raw_target = resolve_safe_audio_member_path(raw_dir, clean_name)
                if raw_target.exists():
                    stem, suf = raw_target.stem, raw_target.suffix
                    idx = 1
                    while (raw_dir / f"{stem}_{idx}{suf}").exists():
                        idx += 1
                    clean_name = f"{stem}_{idx}{suf}"
                    raw_target = resolve_safe_audio_member_path(raw_dir, clean_name)
                raw_target.write_bytes(raw_bytes)

                ext = Path(clean_name).suffix.lower().lstrip(".")
                if ext == "zip":
                    manifest = safe_extract_zip_bytes(raw_bytes, extracted_dir)
                    extracted_metadata.extend(manifest["metadata_entries"])
                    auds, leftover = _classify_extracted([*manifest["other_entries"], *manifest["image_entries"]])
                    extracted_audio.extend(auds)
                    non_audio_files.extend(leftover)
                else:
                    rel_name = rel_candidate
                    if rel_name in seen_rel:
                        p_rel = Path(rel_candidate)
                        parent = "" if str(p_rel.parent) in ("", ".") else f"{p_rel.parent.as_posix()}/"
                        rel_name = f"{parent}{p_rel.stem}_{len(seen_rel)}{p_rel.suffix}"
                    seen_rel.add(rel_name)
                    target = resolve_safe_audio_member_path(extracted_dir, rel_name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(raw_bytes)
                    if ext in SUPPORTED_AUDIO_EXTENSIONS:
                        extracted_audio.append(rel_name)
                    elif ext in METADATA_EXTENSIONS:
                        extracted_metadata.append(rel_name)
                    else:
                        non_audio_files.append(rel_name)

        records: List[PreprocessedAudioRecord] = []
        available_columns: List[str] = []
        chosen_aud_col: Optional[str] = None
        chosen_trn_col: Optional[str] = None
        chosen_spk_col: Optional[str] = None
        chosen_lbl_col: Optional[str] = None
        meta_filename: Optional[str] = None
        meta_file_type: Optional[str] = None
        matched_local_rels: Set[str] = set()

        if extracted_metadata:
            if not extracted_audio:
                source_type = "url_multimodal" if dataset_mode == "multimodal" else "url_audio"
            elif dataset_mode != "multimodal":
                source_type = "zip"

            priority = {"csv": 0, "xlsx": 1, "xls": 2, "json": 3, "jsonl": 4}
            extracted_metadata.sort(key=lambda p: (priority.get(Path(p).suffix.lower().lstrip("."), 9), p))
            meta_rel = extracted_metadata[0]
            meta_path = resolve_safe_audio_member_path(extracted_dir, meta_rel)
            meta_filename = posixpath.basename(meta_rel)
            meta_file_type = Path(meta_rel).suffix.lower().lstrip(".")
            available_columns, rows = _parse_metadata_table(meta_path, meta_file_type)

            detected_cols = detect_audio_columns(
                columns=available_columns,
                rows=rows,
                available_audio_paths=extracted_audio,
                requested_audio_col=selected_audio_column,
                requested_transcript_col=selected_transcript_column,
                requested_speaker_col=selected_speaker_column,
                requested_label_col=selected_label_column,
            )
            chosen_aud_col = detected_cols["audio_column"]
            if dataset_mode == "multimodal":
                chosen_trn_col = detected_cols["transcript_column"]
                chosen_spk_col = detected_cols["speaker_column"]
                chosen_lbl_col = detected_cols["label_column"]
            else:
                chosen_trn_col = (
                    selected_transcript_column
                    if selected_transcript_column is not None
                    else detected_cols["transcript_column"]
                ) or None
                chosen_spk_col = (
                    selected_speaker_column
                    if selected_speaker_column is not None
                    else detected_cols["speaker_column"]
                ) or None
                chosen_lbl_col = (
                    selected_label_column
                    if selected_label_column is not None
                    else detected_cols["label_column"]
                ) or None

            rel_lookup: Dict[str, str] = {}
            basename_lookup: Dict[str, List[str]] = {}
            for aud_rel in extracted_audio:
                norm_rel = aud_rel.replace("\\", "/").lstrip("./")
                rel_lookup[norm_rel] = aud_rel
                rel_lookup[norm_rel.lower()] = aud_rel
                basename_lookup.setdefault(posixpath.basename(norm_rel).lower(), []).append(aud_rel)

            is_url_only_table = not extracted_audio
            candidate_urls: List[Optional[str]] = []
            if chosen_aud_col:
                for row in rows:
                    raw_ref = row.get(chosen_aud_col)
                    if raw_ref is None:
                        continue
                    s_ref = str(raw_ref).strip()
                    if not s_ref or s_ref.lower() in NULL_AUDIO_TOKENS:
                        continue
                    norm_ref = s_ref.replace("\\", "/").lstrip("./")
                    has_local_match = (
                        norm_ref in rel_lookup
                        or norm_ref.lower() in rel_lookup
                        or posixpath.basename(norm_ref).lower() in basename_lookup
                    )
                    if not has_local_match and (is_url_only_table or is_http_or_https_url(s_ref) or "://" in s_ref):
                        candidate_urls.append(s_ref)

            url_results = (
                fetch_audio_urls_deduplicated(
                    candidate_urls,
                    url_cache_dir,
                    transport=url_transport,
                    resolver=url_resolver,
                )
                if candidate_urls
                else {}
            )

            seen_ids: Set[str] = set()
            for batch in _iter_batches(list(enumerate(rows, start=1)), batch_size):
                for row_num, row in batch:
                    rec_id = None
                    for id_key in ID_COLUMN_CANDIDATES:
                        for col_k in row.keys():
                            if str(col_k).lower() == id_key and row.get(col_k) is not None and str(row.get(col_k)).strip():
                                rec_id = str(row.get(col_k)).strip()
                                break
                        if rec_id:
                            break
                    base_id = rec_id or f"aud_{row_num}"
                    final_id = base_id if base_id not in seen_ids else f"{base_id}__r{row_num}"
                    seen_ids.add(final_id)

                    raw_aud_ref = row.get(chosen_aud_col) if chosen_aud_col else None
                    raw_ref_str = "" if raw_aud_ref is None else str(raw_aud_ref).strip()

                    trn_val: Optional[str] = None
                    has_trn = False
                    if chosen_trn_col:
                        has_trn = chosen_trn_col in row
                        if row.get(chosen_trn_col) is not None:
                            trn_val = str(row.get(chosen_trn_col))

                    spk_val: Optional[str] = None
                    if chosen_spk_col and row.get(chosen_spk_col) is not None:
                        s_spk = str(row.get(chosen_spk_col)).strip()
                        spk_val = s_spk or None

                    lbl_val: Optional[str] = None
                    has_lbl = False
                    if chosen_lbl_col:
                        has_lbl = chosen_lbl_col in row
                        if row.get(chosen_lbl_col) is not None:
                            lbl_val = str(row.get(chosen_lbl_col))

                    matched_rel, disk_path, ref_err = (None, None, "null_reference")
                    if raw_ref_str and raw_ref_str.lower() not in NULL_AUDIO_TOKENS:
                        matched_rel, disk_path, ref_err = _resolve_image_reference(
                            raw_aud_ref, extracted_dir, rel_lookup, basename_lookup
                        )

                    use_url_flow = (
                        disk_path is None
                        and (is_url_only_table or is_http_or_https_url(raw_ref_str) or "://" in raw_ref_str)
                    )

                    if use_url_flow:
                        if not raw_ref_str or raw_ref_str.lower() in NULL_AUDIO_TOKENS:
                            records.append(
                                PreprocessedAudioRecord(
                                    record_id=final_id,
                                    row_number=row_num,
                                    relative_path=None,
                                    filename=f"missing_url_{row_num}",
                                    audio_exists=False,
                                    is_readable=False,
                                    is_corrupted=False,
                                    source_url=raw_ref_str,
                                    fetch_status="empty_url",
                                    transcript=trn_val,
                                    has_transcript_field=has_trn,
                                    speaker_id=spk_val,
                                    label=lbl_val,
                                    has_label_field=has_lbl,
                                    error_reason="empty_url: Audio URL reference is null or empty.",
                                    raw_record=dict(row),
                                )
                            )
                            continue

                        fres = url_results.get(raw_ref_str)
                        parsed_path = urlsplit(fres.final_url or raw_ref_str).path if fres else urlsplit(raw_ref_str).path
                        url_basename = posixpath.basename(parsed_path) or f"url_audio_{row_num}"
                        url_path_ext = Path(parsed_path).suffix.lower().lstrip(".") or None

                        if fres and fres.ok and fres.cached_disk_path is not None and fres.cached_disk_path.is_file():
                            meta = inspect_single_audio_file(
                                fres.cached_disk_path,
                                declared_extension=url_path_ext or "",
                            )
                            cached_rel = f"url_cache/{fres.cached_filename}"
                            q_metrics = dict(meta.get("quality_metrics") or {})
                            q_metrics["url_fetch"] = {
                                "final_url": fres.final_url,
                                "http_status": fres.http_status,
                                "content_type": fres.content_type,
                            }
                            records.append(
                                PreprocessedAudioRecord(
                                    record_id=final_id,
                                    row_number=row_num,
                                    relative_path=cached_rel,
                                    filename=url_basename[:255],
                                    audio_exists=bool(meta["audio_exists"]),
                                    is_readable=bool(meta["is_readable"]),
                                    is_corrupted=bool(meta["is_corrupted"]),
                                    file_size=int(meta.get("file_size", 0)),
                                    sha256_hash=meta.get("sha256_hash"),
                                    audio_fingerprint=meta.get("audio_fingerprint"),
                                    duration_seconds=meta.get("duration_seconds"),
                                    sample_rate=meta.get("sample_rate"),
                                    channels=meta.get("channels"),
                                    bit_depth=meta.get("bit_depth"),
                                    detected_format=meta.get("detected_format"),
                                    declared_extension=url_path_ext,
                                    codec_info=meta.get("codec_info"),
                                    peak_amplitude=meta.get("peak_amplitude"),
                                    rms_volume_db=meta.get("rms_volume_db"),
                                    silence_pct=meta.get("silence_pct"),
                                    clipping_pct=meta.get("clipping_pct"),
                                    noise_floor_db=meta.get("noise_floor_db"),
                                    waveform_peaks=list(meta.get("waveform_peaks") or []),
                                    transcript=trn_val,
                                    has_transcript_field=has_trn,
                                    speaker_id=spk_val,
                                    label=lbl_val,
                                    has_label_field=has_lbl,
                                    error_reason=meta.get("error_reason"),
                                    raw_record=dict(row),
                                    quality_metrics=q_metrics,
                                    source_url=raw_ref_str,
                                    fetch_status="fetched",
                                )
                            )
                        else:
                            err_cat = fres.error_category if fres else "invalid_url"
                            err_det = fres.error_detail if fres else "Malformed or unreachable URL."
                            records.append(
                                PreprocessedAudioRecord(
                                    record_id=final_id,
                                    row_number=row_num,
                                    relative_path=raw_ref_str[:512],
                                    filename=url_basename[:255],
                                    audio_exists=False,
                                    is_readable=False,
                                    is_corrupted=False,
                                    declared_extension=url_path_ext,
                                    transcript=trn_val,
                                    has_transcript_field=has_trn,
                                    speaker_id=spk_val,
                                    label=lbl_val,
                                    has_label_field=has_lbl,
                                    error_reason=f"{err_cat}: {err_det}",
                                    raw_record=dict(row),
                                    quality_metrics={
                                        "url_fetch": {
                                            "final_url": fres.final_url if fres else None,
                                            "http_status": fres.http_status if fres else None,
                                            "content_type": fres.content_type if fres else None,
                                        }
                                    },
                                    source_url=raw_ref_str,
                                    fetch_status=err_cat,
                                )
                            )
                        continue

                    if disk_path is not None and disk_path.is_file():
                        if matched_rel:
                            matched_local_rels.add(matched_rel)
                        ext = Path(disk_path).suffix.lower().lstrip(".")
                        meta = inspect_single_audio_file(disk_path, declared_extension=ext)
                        records.append(
                            PreprocessedAudioRecord(
                                record_id=final_id,
                                row_number=row_num,
                                relative_path=matched_rel,
                                filename=posixpath.basename(matched_rel or raw_aud_ref or f"record_{row_num}"),
                                audio_exists=bool(meta["audio_exists"]),
                                is_readable=bool(meta["is_readable"]),
                                is_corrupted=bool(meta["is_corrupted"]),
                                file_size=int(meta.get("file_size", 0)),
                                sha256_hash=meta.get("sha256_hash"),
                                audio_fingerprint=meta.get("audio_fingerprint"),
                                duration_seconds=meta.get("duration_seconds"),
                                sample_rate=meta.get("sample_rate"),
                                channels=meta.get("channels"),
                                bit_depth=meta.get("bit_depth"),
                                detected_format=meta.get("detected_format"),
                                declared_extension=meta.get("declared_extension"),
                                codec_info=meta.get("codec_info"),
                                peak_amplitude=meta.get("peak_amplitude"),
                                rms_volume_db=meta.get("rms_volume_db"),
                                silence_pct=meta.get("silence_pct"),
                                clipping_pct=meta.get("clipping_pct"),
                                noise_floor_db=meta.get("noise_floor_db"),
                                waveform_peaks=list(meta.get("waveform_peaks") or []),
                                transcript=trn_val,
                                has_transcript_field=has_trn,
                                speaker_id=spk_val,
                                label=lbl_val,
                                has_label_field=has_lbl,
                                error_reason=meta.get("error_reason"),
                                raw_record=dict(row),
                                quality_metrics=dict(meta.get("quality_metrics") or {}),
                            )
                        )
                    else:
                        disp_name = posixpath.basename(str(raw_aud_ref)) if raw_aud_ref else f"missing_row_{row_num}"
                        records.append(
                            PreprocessedAudioRecord(
                                record_id=final_id,
                                row_number=row_num,
                                relative_path=str(raw_aud_ref).strip() if raw_aud_ref is not None else None,
                                filename=disp_name,
                                audio_exists=False,
                                is_readable=False,
                                is_corrupted=False,
                                declared_extension=Path(disp_name).suffix.lower().lstrip(".") or None,
                                transcript=trn_val,
                                has_transcript_field=has_trn,
                                speaker_id=spk_val,
                                label=lbl_val,
                                has_label_field=has_lbl,
                                error_reason=ref_err or "missing_audio_file",
                                raw_record=dict(row),
                            )
                        )
        else:
            # Pure audio mode: stream-process all extracted recordings cleanly
            for batch in _iter_batches(list(enumerate(sorted(extracted_audio), start=1)), batch_size):
                for row_num, rel_path in batch:
                    disk_path = resolve_safe_audio_member_path(extracted_dir, rel_path)
                    ext = Path(rel_path).suffix.lower().lstrip(".")
                    parts = [p for p in rel_path.replace("\\", "/").split("/") if p]
                    folder_label = parts[-2] if len(parts) >= 2 else None
                    meta = inspect_single_audio_file(disk_path, declared_extension=ext)
                    records.append(
                        PreprocessedAudioRecord(
                            record_id=f"aud_{row_num}",
                            row_number=row_num,
                            relative_path=rel_path,
                            filename=posixpath.basename(rel_path),
                            audio_exists=bool(meta["audio_exists"]),
                            is_readable=bool(meta["is_readable"]),
                            is_corrupted=bool(meta["is_corrupted"]),
                            file_size=int(meta.get("file_size", 0)),
                            sha256_hash=meta.get("sha256_hash"),
                            audio_fingerprint=meta.get("audio_fingerprint"),
                            duration_seconds=meta.get("duration_seconds"),
                            sample_rate=meta.get("sample_rate"),
                            channels=meta.get("channels"),
                            bit_depth=meta.get("bit_depth"),
                            detected_format=meta.get("detected_format"),
                            declared_extension=meta.get("declared_extension"),
                            codec_info=meta.get("codec_info"),
                            peak_amplitude=meta.get("peak_amplitude"),
                            rms_volume_db=meta.get("rms_volume_db"),
                            silence_pct=meta.get("silence_pct"),
                            clipping_pct=meta.get("clipping_pct"),
                            noise_floor_db=meta.get("noise_floor_db"),
                            waveform_peaks=list(meta.get("waveform_peaks") or []),
                            transcript=None,
                            has_transcript_field=False,
                            error_reason=meta.get("error_reason"),
                            raw_record={},
                            quality_metrics=dict(meta.get("quality_metrics") or {}),
                            folder_label=folder_label,
                        )
                    )

        if not records and non_audio_files:
            for row_num, rel_path in enumerate(sorted(non_audio_files), start=1):
                ext = Path(rel_path).suffix.lower().lstrip(".")
                p = resolve_safe_audio_member_path(extracted_dir, rel_path)
                records.append(
                    PreprocessedAudioRecord(
                        record_id=f"file_{row_num}",
                        row_number=row_num,
                        relative_path=rel_path,
                        filename=posixpath.basename(rel_path),
                        audio_exists=True,
                        is_readable=False,
                        is_corrupted=False,
                        file_size=p.stat().st_size if p.is_file() else 0,
                        declared_extension=ext or None,
                        error_reason=f"Unsupported audio format '.{ext}'.",
                    )
                )

        stats = _compute_audio_stats(records)
        stats["non_audio_files_count"] = len(non_audio_files)
        if extracted_metadata:
            unmatched_local = [p for p in sorted(extracted_audio) if p not in matched_local_rels]
            missing_refs = [
                (r.relative_path or r.filename) for r in records if not r.audio_exists
            ]
            stats["matched_audio_files"] = len(matched_local_rels)
            stats["unmatched_audio_files_count"] = len(unmatched_local)
            stats["unmatched_audio_files"] = unmatched_local[:25]
            stats["missing_audio_refs"] = missing_refs[:25]
        return PreprocessedAudioDataset(
            dataset_mode=dataset_mode,
            source_type=source_type,
            bundle_id=bundle_id,
            extracted_dir=extracted_dir,
            records=records,
            available_columns=available_columns,
            selected_audio_column=chosen_aud_col,
            selected_transcript_column=chosen_trn_col,
            selected_speaker_column=chosen_spk_col,
            selected_label_column=chosen_lbl_col,
            metadata_filename=meta_filename,
            metadata_file_type=meta_file_type,
            audio_stats=stats,
            non_audio_files=non_audio_files,
        )
    except Exception:
        shutil.rmtree(bundle_dir, ignore_errors=True)
        raise
