"""Agent 3: Audio Signal Quality Detection Agent (Silence, Clipping, Volume, Noise, Distortion, Duration Bounds)."""

from __future__ import annotations

from typing import Any, Dict, List

from app.services.audio_preprocessing import PreprocessedAudioRecord


class AudioSignalQualityAgent:
    """Detects silence, clipping, distortion indicators, abnormal volume, excessive background noise, and duration bounds."""

    agent_name = "Audio Signal Quality Agent"
    issue_category = "audio_signal"

    def detect(
        self,
        records: List[PreprocessedAudioRecord],
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        cfg = dict(config or {})
        silence_threshold_pct = float(cfg.get("silence_threshold_pct", 85.0))
        clipping_threshold_pct = float(cfg.get("clipping_threshold_pct", 0.5))
        min_rms_db = float(cfg.get("min_rms_db", -38.0))
        max_rms_db = float(cfg.get("max_rms_db", -3.0))
        max_noise_floor_db = float(cfg.get("max_noise_floor_db", -25.0))
        min_snr_db = float(cfg.get("min_snr_db", 8.0))
        min_clarity_score = float(cfg.get("min_clarity_score", 52.0))
        min_duration_seconds = float(cfg.get("min_duration_seconds", 0.15))
        max_duration_seconds = float(cfg.get("max_duration_seconds", 600.0))

        issues: List[Dict[str, Any]] = []
        counts: Dict[str, int] = {
            "excessive_silence": 0,
            "audio_clipping": 0,
            "abnormal_low_volume": 0,
            "abnormal_high_volume": 0,
            "high_background_noise": 0,
            "low_signal_clarity": 0,
            "distortion_detected": 0,
            "too_short_audio": 0,
            "too_long_audio": 0,
        }

        for rec in records:
            if not rec.audio_exists or not rec.is_readable or rec.is_corrupted:
                continue

            audio_path = rec.source_url or rec.relative_path or rec.filename
            qm = dict(rec.quality_metrics or {})
            sil = rec.silence_pct if rec.silence_pct is not None else qm.get("silence_pct")
            clip = rec.clipping_pct if rec.clipping_pct is not None else qm.get("clipping_pct")
            rms_db = rec.rms_volume_db if rec.rms_volume_db is not None else qm.get("rms_volume_db")
            loudness_lufs = qm.get("loudness_lufs")
            peak = rec.peak_amplitude if rec.peak_amplitude is not None else qm.get("peak_amplitude")
            noise_db = rec.noise_floor_db if rec.noise_floor_db is not None else qm.get("noise_floor_db")
            snr_db = qm.get("estimated_snr_db")
            clarity = qm.get("clarity_score")
            low_mud_ratio = qm.get("low_mud_ratio")
            presence_ratio = qm.get("presence_ratio")
            upper_clarity_ratio = qm.get("upper_clarity_ratio")
            is_pure_tone = bool(qm.get("is_pure_tone"))
            dur = rec.duration_seconds if rec.duration_seconds is not None else qm.get("duration_seconds")

            is_completely_silent = sil is not None and float(sil) >= 99.0

            # 1. Silence check
            if sil is not None and float(sil) >= silence_threshold_pct:
                sil_val = float(sil)
                counts["excessive_silence"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "excessive_silence",
                        "severity": "high" if sil_val >= 98.0 else "medium",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "audio_path": audio_path,
                        "field_name": None,
                        "observed_value": f"{sil_val:.1f}% silence",
                        "matched_record_id": None,
                        "matched_audio_path": None,
                        "similarity_score": None,
                        "suggested_action": "remove_row" if is_completely_silent else "trim_silence",
                        "explanation": (
                            f"Audio '{audio_path}' is effectively silent ({sil_val:.1f}% silence)."
                            if is_completely_silent
                            else f"Audio '{audio_path}' contains excessive silence ({sil_val:.1f}% >= {silence_threshold_pct:.0f}%)."
                        ),
                        "details": {
                            "silence_pct": sil_val,
                            "threshold_pct": silence_threshold_pct,
                            "is_completely_silent": is_completely_silent,
                            "rms_volume_db": rms_db,
                            "duration_seconds": dur,
                        },
                    }
                )

            # 2. Clipping & Distortion indicators
            clip_val = float(clip) if clip is not None else 0.0
            if clip is not None and clip_val >= clipping_threshold_pct:
                counts["audio_clipping"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "audio_clipping",
                        "severity": "high" if clip_val >= 5.0 else "medium",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "audio_path": audio_path,
                        "field_name": None,
                        "observed_value": f"{clip_val:.2f}% clipped samples",
                        "matched_record_id": None,
                        "matched_audio_path": None,
                        "similarity_score": None,
                        "suggested_action": "manual_review",
                        "explanation": (
                            f"Audio '{audio_path}' exhibits peak clipping ({clip_val:.2f}% of samples >= 0.99, "
                            f"peak={peak}). Lost clipped waveform information cannot reliably be recovered; "
                            "manual review or audio replacement is recommended."
                        ),
                        "details": {
                            "clipping_pct": clip_val,
                            "peak_amplitude": peak,
                            "threshold_pct": clipping_threshold_pct,
                            "rms_volume_db": rms_db,
                            "loudness_lufs": loudness_lufs,
                            "noise_floor_db": noise_db,
                            "clarity_score": clarity,
                        },
                    }
                )

            # 3. Abnormal Volume (Low / High RMS) — skip low-volume duplicate flag if already completely silent
            if rms_db is not None and not is_completely_silent:
                rms_val = float(rms_db)
                if rms_val < min_rms_db:
                    counts["abnormal_low_volume"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "abnormal_low_volume",
                            "severity": "medium",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "audio_path": audio_path,
                            "field_name": None,
                            "observed_value": f"{rms_val:.1f} dBFS",
                            "matched_record_id": None,
                            "matched_audio_path": None,
                            "similarity_score": None,
                            "suggested_action": "normalize_volume",
                            "explanation": (
                                f"Audio '{audio_path}' has abnormally low loudness ({rms_val:.1f} dBFS < "
                                f"{min_rms_db:.1f} dBFS). Safe loudness normalization to -20.0 LUFS recommended."
                            ),
                            "details": {
                                "rms_volume_db": rms_val,
                                "loudness_lufs": loudness_lufs,
                                "peak_amplitude": peak,
                                "min_rms_db": min_rms_db,
                                "target_lufs": -20.0,
                                "target_rms_db": -20.0,
                                "noise_floor_db": noise_db,
                                "estimated_snr_db": snr_db,
                                "clarity_score": clarity,
                            },
                        }
                    )
                elif rms_val > max_rms_db:
                    counts["abnormal_high_volume"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "abnormal_high_volume",
                            "severity": "medium",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "audio_path": audio_path,
                            "field_name": None,
                            "observed_value": f"{rms_val:.1f} dBFS",
                            "matched_record_id": None,
                            "matched_audio_path": None,
                            "similarity_score": None,
                            "suggested_action": "normalize_volume",
                            "explanation": (
                                f"Audio '{audio_path}' has excessively hot loudness ({rms_val:.1f} dBFS > "
                                f"{max_rms_db:.1f} dBFS). Safe headroom attenuation to -20.0 LUFS without clipping recommended."
                            ),
                            "details": {
                                "rms_volume_db": rms_val,
                                "loudness_lufs": loudness_lufs,
                                "peak_amplitude": peak,
                                "max_rms_db": max_rms_db,
                                "target_lufs": -20.0,
                                "target_rms_db": -20.0,
                                "noise_floor_db": noise_db,
                                "estimated_snr_db": snr_db,
                                "clarity_score": clarity,
                            },
                        }
                    )

            # 4. Background Noise / Low SNR
            if noise_db is not None and rms_db is not None and not is_completely_silent:
                nf_val = float(noise_db)
                rms_val = float(rms_db)
                snr_est = round(rms_val - nf_val, 2)
                is_flat_continuous_signal = (sil is None or float(sil) < 1.0) and abs(snr_est) < 0.10
                if not is_flat_continuous_signal and (
                    nf_val > max_noise_floor_db or (snr_est < min_snr_db and nf_val > -45.0)
                ):
                    counts["high_background_noise"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "high_background_noise",
                            "severity": "medium",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "audio_path": audio_path,
                            "field_name": None,
                            "observed_value": f"noise_floor={nf_val:.1f} dBFS (SNR~{snr_est:.1f} dB)",
                            "matched_record_id": None,
                            "matched_audio_path": None,
                            "similarity_score": None,
                            "suggested_action": "denoise_and_normalize",
                            "explanation": (
                                f"Audio '{audio_path}' shows elevated background noise floor ({nf_val:.1f} dBFS, "
                                f"estimated SNR {snr_est:.1f} dB)."
                            ),
                            "details": {
                                "noise_floor_db": nf_val,
                                "rms_volume_db": rms_val,
                                "loudness_lufs": loudness_lufs,
                                "estimated_snr_db": snr_est,
                                "clarity_score": clarity,
                                "max_noise_floor_db": max_noise_floor_db,
                                "min_snr_db": min_snr_db,
                            },
                        }
                    )

            # 4b. Low Signal Clarity (muffled/rumble-heavy or attenuated articulation band; skip pure test tones & fully silent clips)
            if (
                clarity is not None
                and not is_completely_silent
                and not is_pure_tone
                and float(clarity) < min_clarity_score
                and (
                    (low_mud_ratio is not None and float(low_mud_ratio) >= 0.52)
                    or (upper_clarity_ratio is not None and float(upper_clarity_ratio) <= 0.14)
                )
            ):
                clarity_val = float(clarity)
                counts["low_signal_clarity"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "low_signal_clarity",
                        "severity": "medium",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "audio_path": audio_path,
                        "field_name": None,
                        "observed_value": f"clarity={clarity_val:.1f}/100 (low_mud={float(low_mud_ratio or 0):.0%})",
                        "matched_record_id": None,
                        "matched_audio_path": None,
                        "similarity_score": None,
                        "suggested_action": "enhance_clarity",
                        "explanation": (
                            f"Audio '{audio_path}' exhibits low signal clarity (score={clarity_val:.1f}/100, "
                            f"low-frequency mud={float(low_mud_ratio or 0):.0%}, presence={float(presence_ratio or 0):.0%}). "
                            "Conservative high-pass rumble cleanup and presence enhancement recommended."
                        ),
                        "details": {
                            "clarity_score": clarity_val,
                            "min_clarity_score": min_clarity_score,
                            "low_mud_ratio": low_mud_ratio,
                            "presence_ratio": presence_ratio,
                            "upper_clarity_ratio": upper_clarity_ratio,
                            "rms_volume_db": rms_val,
                            "loudness_lufs": loudness_lufs,
                            "noise_floor_db": noise_db,
                            "estimated_snr_db": snr_db,
                        },
                    }
                )

            # 5. Severe Distortion Indicator (heavy clipping combined with compressed/hot RMS or elevated noise)
            if (
                clip_val >= max(2.5, clipping_threshold_pct * 3.0)
                and rms_db is not None
                and float(rms_db) > -10.0
            ):
                counts["distortion_detected"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "distortion_detected",
                        "severity": "high",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "audio_path": audio_path,
                        "field_name": None,
                        "observed_value": f"clipping={clip_val:.2f}%, rms={float(rms_db):.1f} dBFS",
                        "matched_record_id": None,
                        "matched_audio_path": None,
                        "similarity_score": None,
                        "suggested_action": "manual_review",
                        "explanation": (
                            f"Audio '{audio_path}' shows strong nonlinear distortion indicators "
                            f"({clip_val:.2f}% clipped samples at {float(rms_db):.1f} dBFS RMS)."
                        ),
                        "details": {
                            "clipping_pct": clip_val,
                            "rms_volume_db": rms_db,
                            "peak_amplitude": peak,
                        },
                    }
                )

            # 6. Duration Bounds
            if dur is not None:
                dur_val = float(dur)
                if dur_val < min_duration_seconds:
                    counts["too_short_audio"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "too_short_audio",
                            "severity": "medium",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "audio_path": audio_path,
                            "field_name": None,
                            "observed_value": f"{dur_val:.3f}s",
                            "matched_record_id": None,
                            "matched_audio_path": None,
                            "similarity_score": None,
                            "suggested_action": "remove_row",
                            "explanation": (
                                f"Audio '{audio_path}' duration ({dur_val:.3f}s) is shorter than minimum "
                                f"threshold ({min_duration_seconds:.2f}s)."
                            ),
                            "details": {"duration_seconds": dur_val, "min_duration_seconds": min_duration_seconds},
                        }
                    )
                elif dur_val > max_duration_seconds:
                    counts["too_long_audio"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "too_long_audio",
                            "severity": "low",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "audio_path": audio_path,
                            "field_name": None,
                            "observed_value": f"{dur_val:.2f}s",
                            "matched_record_id": None,
                            "matched_audio_path": None,
                            "similarity_score": None,
                            "suggested_action": "manual_review",
                            "explanation": (
                                f"Audio '{audio_path}' duration ({dur_val:.2f}s) exceeds configured maximum "
                                f"({max_duration_seconds:.1f}s)."
                            ),
                            "details": {"duration_seconds": dur_val, "max_duration_seconds": max_duration_seconds},
                        }
                    )

        return {
            "agent_name": self.agent_name,
            "status": "completed",
            "issues": issues,
            "summary": {
                "total_readable_checked": sum(1 for r in records if r.audio_exists and r.is_readable and not r.is_corrupted),
                "total_issues": len(issues),
                "counts": counts,
            },
        }
