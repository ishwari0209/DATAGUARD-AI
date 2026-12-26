"""Agent 4: Audio Metadata & Format Consistency Agent."""

from __future__ import annotations

from collections import Counter
import statistics
from typing import Any, Dict, List, Optional

from app.services.audio_preprocessing import AUDIO_EXT_TO_CANONICAL, PreprocessedAudioRecord


class AudioMetadataAgent:
    """Detects inconsistent sample rates, channels, formats, duration outliers, and invalid audio/label/transcript metadata."""

    agent_name = "Audio Metadata Agent"
    issue_category = "audio_metadata"

    def detect(
        self,
        records: List[PreprocessedAudioRecord],
        *,
        dataset_mode: str = "audio",
        transcript_column: Optional[str] = None,
        speaker_column: Optional[str] = None,
        label_column: Optional[str] = None,
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        cfg = dict(config or {})
        target_sample_rate = cfg.get("target_sample_rate")
        target_channels = cfg.get("target_channels")
        target_format = (cfg.get("target_format") or "").strip().upper() or None
        valid_labels = [str(v).strip() for v in (cfg.get("valid_labels") or []) if str(v).strip()]
        valid_labels_lower = {v.lower(): v for v in valid_labels}
        check_duration_outliers = bool(cfg.get("check_duration_outliers", True))

        issues: List[Dict[str, Any]] = []
        counts: Dict[str, int] = {
            "inconsistent_sample_rate": 0,
            "inconsistent_channels": 0,
            "inconsistent_audio_format": 0,
            "extension_format_mismatch": 0,
            "duration_outlier": 0,
            "invalid_metadata_duration": 0,
            "missing_transcript": 0,
            "missing_speaker_metadata": 0,
            "missing_label": 0,
            "invalid_label": 0,
            "inconsistent_label_format": 0,
        }

        readable = [r for r in records if r.audio_exists and r.is_readable and not r.is_corrupted]

        sr_counts = Counter(r.sample_rate for r in readable if r.sample_rate)
        ch_counts = Counter(r.channels for r in readable if r.channels)
        fmt_counts = Counter(r.detected_format for r in readable if r.detected_format)

        dominant_sr = int(target_sample_rate) if target_sample_rate else (sr_counts.most_common(1)[0][0] if sr_counts else None)
        dominant_ch = int(target_channels) if target_channels else (ch_counts.most_common(1)[0][0] if ch_counts else None)
        dominant_fmt = target_format or (fmt_counts.most_common(1)[0][0] if fmt_counts else None)

        # Duration outlier bounds via robust median/IQR when >= 4 readable recordings exist
        durations = [float(r.duration_seconds) for r in readable if r.duration_seconds is not None and r.duration_seconds > 0]
        dur_median = statistics.median(durations) if len(durations) >= 4 else None
        dur_upper: Optional[float] = None
        if dur_median is not None and len(durations) >= 4:
            sorted_d = sorted(durations)
            q1 = sorted_d[len(sorted_d) // 4]
            q3 = sorted_d[(3 * len(sorted_d)) // 4]
            iqr = max(q3 - q1, dur_median * 0.5, 1.0)
            dur_upper = max(dur_median * 4.0, q3 + 3.0 * iqr)

        # Canonical label casing map when labels exist
        label_casing_counts: Dict[str, Counter] = {}
        if label_column:
            for r in records:
                if r.label is not None and r.label.strip():
                    norm = r.label.strip().lower()
                    label_casing_counts.setdefault(norm, Counter())[r.label.strip()] += 1

        for rec in records:
            audio_path = rec.source_url or rec.relative_path or rec.filename
            raw = rec.raw_record or {}

            if rec.audio_exists and rec.is_readable and not rec.is_corrupted:
                # 1. Sample rate consistency
                if dominant_sr and rec.sample_rate and rec.sample_rate != dominant_sr and (len(sr_counts) > 1 or target_sample_rate):
                    counts["inconsistent_sample_rate"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "inconsistent_sample_rate",
                            "severity": "medium",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "audio_path": audio_path,
                            "field_name": "sample_rate",
                            "observed_value": f"{rec.sample_rate} Hz",
                            "matched_record_id": None,
                            "matched_audio_path": None,
                            "similarity_score": None,
                            "suggested_action": "resample_audio",
                            "explanation": (
                                f"Audio '{audio_path}' sample rate is {rec.sample_rate} Hz, inconsistent with "
                                f"dataset standard {dominant_sr} Hz."
                            ),
                            "details": {
                                "observed_sample_rate": rec.sample_rate,
                                "target_sample_rate": dominant_sr,
                            },
                        }
                    )

                # 2. Channel consistency
                if dominant_ch and rec.channels and rec.channels != dominant_ch and (len(ch_counts) > 1 or target_channels):
                    counts["inconsistent_channels"] += 1
                    ch_name = "mono" if dominant_ch == 1 else ("stereo" if dominant_ch == 2 else f"{dominant_ch}ch")
                    obs_name = "mono" if rec.channels == 1 else ("stereo" if rec.channels == 2 else f"{rec.channels}ch")
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "inconsistent_channels",
                            "severity": "medium",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "audio_path": audio_path,
                            "field_name": "channels",
                            "observed_value": obs_name,
                            "matched_record_id": None,
                            "matched_audio_path": None,
                            "similarity_score": None,
                            "suggested_action": "convert_channels",
                            "explanation": (
                                f"Audio '{audio_path}' uses {obs_name} ({rec.channels} ch) while dataset standard "
                                f"is {ch_name} ({dominant_ch} ch)."
                            ),
                            "details": {
                                "observed_channels": rec.channels,
                                "target_channels": dominant_ch,
                            },
                        }
                    )

                # 3. Extension vs Detected Format Mismatch
                decl_ext = (rec.declared_extension or "").lower().strip()
                decl_canon = AUDIO_EXT_TO_CANONICAL.get(decl_ext)
                if decl_canon and rec.detected_format and decl_canon != rec.detected_format:
                    counts["extension_format_mismatch"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "extension_format_mismatch",
                            "severity": "medium",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "audio_path": audio_path,
                            "field_name": "format",
                            "observed_value": f".{decl_ext} ({rec.detected_format})",
                            "matched_record_id": None,
                            "matched_audio_path": None,
                            "similarity_score": None,
                            "suggested_action": "convert_format",
                            "explanation": (
                                f"Audio '{audio_path}' has extension '.{decl_ext}' ({decl_canon}), but actual container "
                                f"signature is {rec.detected_format}."
                            ),
                            "details": {
                                "declared_extension": decl_ext,
                                "actual_format": rec.detected_format,
                                "target_format": dominant_fmt or rec.detected_format,
                            },
                        }
                    )

                # 4. Dataset Format Consistency
                if dominant_fmt and rec.detected_format and rec.detected_format != dominant_fmt and (len(fmt_counts) > 1 or target_format):
                    counts["inconsistent_audio_format"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "inconsistent_audio_format",
                            "severity": "low",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "audio_path": audio_path,
                            "field_name": "format",
                            "observed_value": rec.detected_format,
                            "matched_record_id": None,
                            "matched_audio_path": None,
                            "similarity_score": None,
                            "suggested_action": "convert_format",
                            "explanation": (
                                f"Audio '{audio_path}' is {rec.detected_format}, inconsistent with dataset standard {dominant_fmt}."
                            ),
                            "details": {
                                "observed_format": rec.detected_format,
                                "target_format": dominant_fmt,
                            },
                        }
                    )

                # 5. Duration Outlier
                if check_duration_outliers and dur_upper is not None and rec.duration_seconds is not None:
                    if float(rec.duration_seconds) > dur_upper:
                        counts["duration_outlier"] += 1
                        issues.append(
                            {
                                "agent_name": self.agent_name,
                                "issue_category": self.issue_category,
                                "issue_type": "duration_outlier",
                                "severity": "low",
                                "record_id": rec.record_id,
                                "row_number": rec.row_number,
                                "audio_path": audio_path,
                                "field_name": "duration_seconds",
                                "observed_value": f"{rec.duration_seconds:.2f}s",
                                "matched_record_id": None,
                                "matched_audio_path": None,
                                "similarity_score": None,
                                "suggested_action": "manual_review",
                                "explanation": (
                                    f"Audio '{audio_path}' duration ({rec.duration_seconds:.2f}s) is an outlier "
                                    f"compared to dataset median ({dur_median:.2f}s)."
                                ),
                                "details": {
                                    "observed_duration": rec.duration_seconds,
                                    "median_duration": round(float(dur_median), 3),
                                    "upper_bound": round(float(dur_upper), 3),
                                },
                            }
                        )

                # 6. Declared Metadata Duration Discrepancy
                for dur_key in ("duration", "duration_seconds", "duration_sec"):
                    if dur_key in raw and raw[dur_key] is not None and str(raw[dur_key]).strip() != "":
                        try:
                            decl_dur = float(raw[dur_key])
                            if decl_dur <= 0 or (
                                rec.duration_seconds is not None
                                and rec.duration_seconds > 0
                                and abs(decl_dur - rec.duration_seconds) / max(rec.duration_seconds, 0.25) > 0.25
                                and abs(decl_dur - rec.duration_seconds) > 0.25
                            ):
                                counts["invalid_metadata_duration"] += 1
                                issues.append(
                                    {
                                        "agent_name": self.agent_name,
                                        "issue_category": self.issue_category,
                                        "issue_type": "invalid_metadata_duration",
                                        "severity": "medium",
                                        "record_id": rec.record_id,
                                        "row_number": rec.row_number,
                                        "audio_path": audio_path,
                                        "field_name": dur_key,
                                        "observed_value": str(raw[dur_key]),
                                        "matched_record_id": None,
                                        "matched_audio_path": None,
                                        "similarity_score": None,
                                        "suggested_action": "edit_metadata",
                                        "suggested_correction": round(float(rec.duration_seconds), 3) if rec.duration_seconds else None,
                                        "explanation": (
                                            f"Metadata '{dur_key}' ({raw[dur_key]}) disagrees with actual decoded "
                                            f"audio duration ({rec.duration_seconds:.3f}s)."
                                        ),
                                        "details": {
                                            "declared_duration": decl_dur,
                                            "actual_duration": rec.duration_seconds,
                                        },
                                    }
                                )
                        except (TypeError, ValueError):
                            counts["invalid_metadata_duration"] += 1
                            issues.append(
                                {
                                    "agent_name": self.agent_name,
                                    "issue_category": self.issue_category,
                                    "issue_type": "invalid_metadata_duration",
                                    "severity": "medium",
                                    "record_id": rec.record_id,
                                    "row_number": rec.row_number,
                                    "audio_path": audio_path,
                                    "field_name": dur_key,
                                    "observed_value": str(raw[dur_key]),
                                    "matched_record_id": None,
                                    "matched_audio_path": None,
                                    "similarity_score": None,
                                    "suggested_action": "edit_metadata",
                                    "suggested_correction": round(float(rec.duration_seconds), 3) if rec.duration_seconds else None,
                                    "explanation": (
                                        f"Metadata '{dur_key}' value '{raw[dur_key]}' is not a valid numeric duration."
                                    ),
                                    "details": {"actual_duration": rec.duration_seconds},
                                }
                            )
                        break

            # 7. Multimodal Transcript / Speaker / Label metadata checks
            if dataset_mode == "multimodal" and transcript_column:
                if rec.transcript is None or rec.transcript.strip() == "":
                    counts["missing_transcript"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "missing_transcript",
                            "severity": "medium",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "audio_path": audio_path,
                            "field_name": transcript_column,
                            "observed_value": None,
                            "matched_record_id": None,
                            "matched_audio_path": None,
                            "similarity_score": None,
                            "suggested_action": "edit_transcript",
                            "explanation": (
                                f"Multimodal audio record '{rec.record_id}' has a missing or empty transcript in '{transcript_column}'."
                            ),
                            "details": {"transcript_column": transcript_column},
                        }
                    )

            if dataset_mode == "multimodal" and speaker_column:
                if rec.speaker_id is None or rec.speaker_id.strip() == "":
                    counts["missing_speaker_metadata"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "missing_speaker_metadata",
                            "severity": "low",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "audio_path": audio_path,
                            "field_name": speaker_column,
                            "observed_value": None,
                            "matched_record_id": None,
                            "matched_audio_path": None,
                            "similarity_score": None,
                            "suggested_action": "edit_metadata",
                            "explanation": (
                                f"Multimodal audio record '{rec.record_id}' is missing speaker metadata in '{speaker_column}'."
                            ),
                            "details": {"speaker_column": speaker_column},
                        }
                    )

            if label_column:
                lbl = rec.label
                if lbl is None or lbl.strip() == "":
                    counts["missing_label"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "missing_label",
                            "severity": "medium",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "audio_path": audio_path,
                            "field_name": label_column,
                            "observed_value": None,
                            "matched_record_id": None,
                            "matched_audio_path": None,
                            "similarity_score": None,
                            "suggested_action": "edit_label",
                            "explanation": f"Audio record '{rec.record_id}' is missing a label in '{label_column}'.",
                            "details": {"label_column": label_column},
                        }
                    )
                else:
                    clean_lbl = lbl.strip()
                    norm_lbl = clean_lbl.lower()
                    if valid_labels_lower and norm_lbl not in valid_labels_lower:
                        counts["invalid_label"] += 1
                        issues.append(
                            {
                                "agent_name": self.agent_name,
                                "issue_category": self.issue_category,
                                "issue_type": "invalid_label",
                                "severity": "high",
                                "record_id": rec.record_id,
                                "row_number": rec.row_number,
                                "audio_path": audio_path,
                                "field_name": label_column,
                                "observed_value": clean_lbl,
                                "matched_record_id": None,
                                "matched_audio_path": None,
                                "similarity_score": None,
                                "suggested_action": "edit_label",
                                "explanation": (
                                    f"Label '{clean_lbl}' on '{rec.record_id}' is not in configured valid labels "
                                    f"({', '.join(valid_labels[:8])})."
                                ),
                                "details": {"valid_labels": valid_labels},
                            }
                        )
                    else:
                        canonical = (
                            valid_labels_lower.get(norm_lbl)
                            or label_casing_counts.get(norm_lbl, Counter()).most_common(1)[0][0]
                        )
                        if lbl != canonical:
                            counts["inconsistent_label_format"] += 1
                            issues.append(
                                {
                                    "agent_name": self.agent_name,
                                    "issue_category": self.issue_category,
                                    "issue_type": "inconsistent_label_format",
                                    "severity": "low",
                                    "record_id": rec.record_id,
                                    "row_number": rec.row_number,
                                    "audio_path": audio_path,
                                    "field_name": label_column,
                                    "observed_value": lbl,
                                    "matched_record_id": None,
                                    "matched_audio_path": None,
                                    "similarity_score": None,
                                    "suggested_action": "normalize_label",
                                    "explanation": (
                                        f"Label '{lbl}' on '{rec.record_id}' differs in casing/whitespace from canonical '{canonical}'."
                                    ),
                                    "details": {"canonical_label": canonical},
                                }
                            )

        return {
            "agent_name": self.agent_name,
            "status": "completed",
            "issues": issues,
            "summary": {
                "total_checked": len(records),
                "total_issues": len(issues),
                "dominant_sample_rate": dominant_sr,
                "dominant_channels": dominant_ch,
                "dominant_format": dominant_fmt,
                "counts": counts,
            },
        }
