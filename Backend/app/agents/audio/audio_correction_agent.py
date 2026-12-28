"""Agent 5: Audio Correction Agent — generates explainable, evidence-backed audio & multimodal correction proposals."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.services.audio_preprocessing import PreprocessedAudioRecord


class AudioCorrectionAgent:
    """Synthesizes explainable correction suggestions without ever modifying original uploaded audio files."""

    agent_name = "Audio Correction Agent"

    def generate_suggestions(
        self,
        issues: List[Dict[str, Any]],
        records: List[PreprocessedAudioRecord],
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        del config
        suggestions: List[Dict[str, Any]] = []
        by_category: Dict[str, int] = {}
        safe_bulk_count = 0
        manual_review_count = 0

        rec_by_id = {r.record_id: r for r in records}

        for idx, issue in enumerate(issues):
            sugg = self._build_suggestion(
                issue=issue,
                issue_index=idx,
                record=rec_by_id.get(str(issue.get("record_id", ""))),
            )
            if sugg is None:
                continue
            suggestions.append(sugg)
            cat = sugg["issue_category"]
            by_category[cat] = by_category.get(cat, 0) + 1
            if sugg["requires_manual_review"]:
                manual_review_count += 1
            else:
                safe_bulk_count += 1

        return {
            "agent_name": self.agent_name,
            "status": "completed",
            "suggestions": suggestions,
            "summary": {
                "total_suggestions": len(suggestions),
                "safe_bulk_eligible": safe_bulk_count,
                "manual_review_required": manual_review_count,
                "by_category": by_category,
            },
        }

    def _build_suggestion(
        self,
        issue: Dict[str, Any],
        issue_index: int,
        record: Optional[PreprocessedAudioRecord] = None,
    ) -> Optional[Dict[str, Any]]:
        cat = str(issue.get("issue_category", ""))
        itype = str(issue.get("issue_type", ""))
        severity = str(issue.get("severity", "medium"))
        rec_id = str(issue.get("record_id", "aud_0"))
        row_num = issue.get("row_number")
        audio_path = issue.get("audio_path")
        field_name = issue.get("field_name")
        observed = issue.get("observed_value")
        matched_id = issue.get("matched_record_id")
        matched_audio = issue.get("matched_audio_path")
        sim_score = issue.get("similarity_score")
        details = dict(issue.get("details") or {})
        explanation = str(issue.get("explanation", ""))

        is_url_record = bool(
            details.get("is_url_record")
            or (record is not None and (record.source_url is not None or record.fetch_status))
        )
        if is_url_record and record is not None:
            details.setdefault("is_url_record", True)
            if record.source_url is not None:
                details.setdefault("source_url", record.source_url)
            if record.fetch_status is not None:
                details.setdefault("fetch_status", record.fetch_status)

        recommended_action = str(issue.get("suggested_action") or "manual_review")
        suggested_value: Optional[str] = None
        confidence = 0.75
        requires_manual_review = True
        expected_impact = "Improves cleaned audio dataset quality without modifying original uploaded files."
        available_actions: List[Dict[str, str]] = [
            {"key": "remove_row", "label": "Remove Row"},
            {"key": "skip_record", "label": "Skip (Keep Unchanged)"},
            {"key": "dismiss_issue", "label": "Mark as False Positive / Dismiss Issue"},
            {"key": "reject", "label": "Reject"},
        ]

        if cat == "missing_audio":
            if is_url_record:
                recommended_action = "edit_url"
                confidence = 0.85
                requires_manual_review = True
                expected_impact = "Replaces or fixes the broken audio URL in cleaned export, or removes/skips the record."
                available_actions = [
                    {"key": "edit_url", "label": "Edit URL"},
                    {"key": "replace_url", "label": "Replace URL"},
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "skip_record", "label": "Skip Record"},
                ]
            else:
                recommended_action = "replace_audio"
                confidence = 0.85
                requires_manual_review = True
                expected_impact = "Restores audio integrity via replacement upload or removes/skips the broken recording."
                available_actions = [
                    {"key": "replace_audio", "label": "Replace Audio"},
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "skip_record", "label": "Skip Record"},
                ]

        elif cat == "duplicate_audio":
            if itype == "exact_audio_duplicate":
                recommended_action = "keep_original_delete_copy"
                confidence = 0.97
                requires_manual_review = False
                expected_impact = "Removes byte-identical SHA-256 duplicate copy from cleaned export while keeping original."
                available_actions = [
                    {"key": "keep_original_delete_copy", "label": "Keep Original & Remove Copy"},
                    {"key": "keep_both", "label": "Keep Both"},
                    {"key": "delete_both", "label": "Remove Both"},
                ]
            else:
                recommended_action = "manual_review"
                confidence = round(min(float(sim_score or 0.85), 0.84), 3)
                requires_manual_review = True
                expected_impact = "Flags DSP near-duplicate pair for human review before removal."
                available_actions = [
                    {"key": "keep_both", "label": "Keep Both"},
                    {"key": "keep_original_delete_copy", "label": "Keep Original & Remove Copy"},
                    {"key": "delete_both", "label": "Remove Both"},
                ]

        elif cat == "audio_signal":
            if itype == "excessive_silence":
                is_full = bool(details.get("is_completely_silent"))
                if is_full:
                    recommended_action = "remove_row"
                    confidence = 0.91
                    requires_manual_review = True
                    expected_impact = "Removes completely silent recording from cleaned export or allows replacement."
                else:
                    recommended_action = "trim_silence"
                    suggested_value = "-45.0 dBFS"
                    confidence = 0.89
                    requires_manual_review = True
                    expected_impact = (
                        "Detects unnecessary leading/trailing/long internal silence and trims with user approval while preserving original audio."
                    )
                available_actions = [
                    {"key": "trim_silence", "label": "Trim Unnecessary Silence"},
                    {"key": "replace_audio", "label": "Replace Audio"},
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "skip_record", "label": "Keep Original / Skip"},
                ]
            elif itype == "abnormal_low_volume":
                recommended_action = "normalize_volume"
                suggested_value = "-20.0 LUFS"
                confidence = 0.91
                requires_manual_review = False
                expected_impact = (
                    "Applies safe loudness normalization (-20.0 LUFS, -1.0 dBFS peak ceiling) to enhanced copy."
                )
                available_actions = [
                    {"key": "normalize_volume", "label": "Normalize Loudness (-20 LUFS)"},
                    {"key": "skip_record", "label": "Skip Record"},
                    {"key": "reject", "label": "Reject"},
                ]
            elif itype == "abnormal_high_volume":
                recommended_action = "normalize_volume"
                suggested_value = "-20.0 LUFS"
                confidence = 0.91
                requires_manual_review = False
                expected_impact = (
                    "Safely reduces loudness (-20.0 LUFS, -1.0 dBFS peak ceiling) without clipping on enhanced copy."
                )
                available_actions = [
                    {"key": "normalize_volume", "label": "Reduce Loudness (-20 LUFS)"},
                    {"key": "skip_record", "label": "Skip Record"},
                    {"key": "reject", "label": "Reject"},
                ]
            elif itype == "audio_clipping":
                recommended_action = "manual_review"
                suggested_value = None
                confidence = 0.72
                requires_manual_review = True
                expected_impact = (
                    "Flags clipped audio for manual review or replacement because lost peak information cannot reliably be recovered."
                )
                available_actions = [
                    {"key": "manual_review", "label": "Flag for Manual Review"},
                    {"key": "replace_audio", "label": "Replace Audio"},
                    {"key": "declip_normalize", "label": "Attenuate Headroom Only (-1.5 dBFS; unrecovered peaks)"},
                    {"key": "skip_record", "label": "Keep Original / Skip"},
                    {"key": "remove_row", "label": "Remove Row"},
                ]
            elif itype == "high_background_noise":
                recommended_action = "denoise_and_normalize"
                suggested_value = "spectral_denoise (-20 LUFS)"
                confidence = 0.88
                requires_manual_review = False
                expected_impact = (
                    "Applies spectral noise reduction, high-pass rumble removal, and -20.0 LUFS loudness normalization on enhanced copy."
                )
                available_actions = [
                    {"key": "denoise_and_normalize", "label": "Apply Noise Reduction (-20 LUFS)"},
                    {"key": "replace_audio", "label": "Replace Audio"},
                    {"key": "skip_record", "label": "Skip Record"},
                    {"key": "remove_row", "label": "Remove Row"},
                ]
            elif itype == "low_signal_clarity":
                recommended_action = "enhance_clarity"
                suggested_value = "conservative_eq (-20 LUFS)"
                confidence = 0.86
                requires_manual_review = False
                expected_impact = (
                    "Applies conservative high-pass cleanup and gentle presence EQ without artificial distortion on enhanced copy."
                )
                available_actions = [
                    {"key": "enhance_clarity", "label": "Apply Conservative Clarity Enhancement"},
                    {"key": "replace_audio", "label": "Replace Audio"},
                    {"key": "skip_record", "label": "Skip Record"},
                    {"key": "remove_row", "label": "Remove Row"},
                ]
            elif itype == "too_short_audio":
                recommended_action = "remove_row"
                confidence = 0.86
                requires_manual_review = True
                expected_impact = "Removes non-viable ultra-short clip or skips after review."
                available_actions = [
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "replace_audio", "label": "Replace Audio"},
                    {"key": "skip_record", "label": "Skip Record"},
                ]
            else:
                recommended_action = "manual_review"
                confidence = 0.68
                requires_manual_review = True
                expected_impact = "Requires manual listening or signal review before modifying cleaned dataset."
                available_actions = [
                    {"key": "declip_normalize", "label": "Declip & Normalize"},
                    {"key": "replace_audio", "label": "Replace Audio"},
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "skip_record", "label": "Skip Record"},
                ]

        elif cat == "audio_metadata":
            if itype == "inconsistent_sample_rate":
                sr = details.get("target_sample_rate")
                recommended_action = "resample_audio"
                suggested_value = str(sr) if sr else "16000"
                confidence = 0.93
                requires_manual_review = False
                expected_impact = f"Resamples cleaned copy to {suggested_value} Hz without modifying original."
                available_actions = [
                    {"key": "resample_audio", "label": f"Resample to {suggested_value} Hz"},
                    {"key": "skip_record", "label": "Skip Record"},
                ]
            elif itype == "inconsistent_channels":
                ch = details.get("target_channels")
                recommended_action = "convert_channels"
                suggested_value = str(ch) if ch else "1"
                confidence = 0.92
                requires_manual_review = False
                expected_impact = f"Converts cleaned copy to {suggested_value} channel(s)."
                available_actions = [
                    {"key": "convert_channels", "label": f"Convert to {suggested_value}ch"},
                    {"key": "skip_record", "label": "Skip Record"},
                ]
            elif itype in {"inconsistent_audio_format", "extension_format_mismatch"}:
                fmt = str(details.get("target_format") or details.get("actual_format") or "WAV")
                recommended_action = "convert_format"
                suggested_value = fmt
                confidence = 0.92 if itype == "extension_format_mismatch" else 0.88
                requires_manual_review = False
                expected_impact = f"Standardizes cleaned copy container format to {fmt}."
                available_actions = [
                    {"key": "convert_format", "label": f"Convert to {fmt}"},
                    {"key": "skip_record", "label": "Skip Record"},
                ]
            elif itype == "audio_label_conflict":
                recommended_action = "manual_review"
                confidence = 0.65
                requires_manual_review = True
                expected_impact = "Resolves conflicting labels on identical audio only after manual review."
                available_actions = [
                    {"key": "edit_label", "label": "Edit Label"},
                    {"key": "keep_both", "label": "Keep Both"},
                    {"key": "remove_row", "label": "Remove Duplicate Row"},
                ]
            elif itype == "inconsistent_label_format":
                canonical = details.get("canonical_label")
                recommended_action = "normalize_label"
                suggested_value = str(canonical) if canonical is not None else None
                confidence = 0.91
                requires_manual_review = False
                expected_impact = f"Standardizes label casing/whitespace to '{canonical}'."
                available_actions = [
                    {"key": "normalize_label", "label": "Normalize Label"},
                    {"key": "edit_label", "label": "Edit Label"},
                    {"key": "skip_record", "label": "Skip Record"},
                ]
            elif itype == "invalid_metadata_duration":
                corr = issue.get("suggested_correction")
                recommended_action = "edit_metadata"
                suggested_value = str(corr) if corr is not None else None
                confidence = 0.90
                requires_manual_review = corr is None
                expected_impact = "Synchronizes metadata duration with decoded audio duration."
                available_actions = [
                    {"key": "edit_metadata", "label": "Update Metadata Duration"},
                    {"key": "skip_record", "label": "Skip Record"},
                ]
            elif itype in {"missing_transcript", "missing_speaker_metadata", "missing_label", "invalid_label"}:
                recommended_action = "edit_transcript" if itype == "missing_transcript" else (
                    "edit_label" if "label" in itype else "edit_metadata"
                )
                confidence = 0.72
                requires_manual_review = True
                expected_impact = "Updates missing/invalid multimodal metadata in cleaned export or removes row."
                available_actions = [
                    {"key": recommended_action, "label": "Edit Value"},
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "skip_record", "label": "Skip Record"},
                ]
            else:
                recommended_action = "manual_review"
                confidence = 0.68
                requires_manual_review = True
                available_actions = [
                    {"key": "skip_record", "label": "Skip (Keep Unchanged)"},
                    {"key": "remove_row", "label": "Remove Row"},
                ]

        elif cat == "text_metadata":
            if itype == "exact_duplicate":
                recommended_action = "keep_original_delete_copy"
                confidence = 0.94
                requires_manual_review = False
                expected_impact = "Removes duplicate multimodal transcript record while keeping original."
            else:
                recommended_action = "keep_both"
                confidence = 0.74
                requires_manual_review = True
                expected_impact = "Preserves near-matching transcript unless reviewer removes duplicate."
            available_actions = [
                {"key": "keep_both", "label": "Keep Both"},
                {"key": "keep_original_delete_copy", "label": "Keep Original & Remove Copy"},
                {"key": "skip_record", "label": "Skip Record"},
            ]

        elif cat == "tabular_metadata":
            suggested_value = None if issue.get("suggested_correction") is None else str(issue.get("suggested_correction"))
            conflicting_cols = list(details.get("conflicting_columns") or [])
            distinct_id_cols = list(details.get("distinct_identifier_columns") or [])
            upstream_action = str(issue.get("suggested_action") or "").strip()
            has_conflict_or_distinct = bool(conflicting_cols or distinct_id_cols or upstream_action == "manual_review")

            if itype in {"missing_value", "invalid_value"} and suggested_value is not None:
                recommended_action = "edit_metadata"
                confidence = 0.80
                requires_manual_review = True
                expected_impact = "Updates structured metadata cell value in cleaned export."
                available_actions = [
                    {"key": "edit_metadata", "label": "Apply / Edit Value"},
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "skip_record", "label": "Skip Record"},
                    {"key": "dismiss_issue", "label": "Mark as False Positive / Dismiss Issue"},
                ]
            elif itype == "potential_key_conflict" or (
                itype in {"key_based_duplicate", "composite_key_duplicate"} and has_conflict_or_distinct
            ):
                recommended_action = "manual_review"
                confidence = 0.65
                requires_manual_review = True
                expected_impact = (
                    "Preserves records without automatic deletion until reviewer resolves key conflict or dismisses false positive."
                )
                available_actions = [
                    {"key": "dismiss_issue", "label": "Mark as False Positive / Dismiss Issue"},
                    {"key": "keep_both", "label": "Keep Both"},
                    {"key": "manual_review", "label": "Review Manually"},
                ]
            elif itype in {"exact_duplicate", "key_based_duplicate", "composite_key_duplicate"}:
                recommended_action = "keep_original_delete_copy"
                confidence = 0.88 if itype == "exact_duplicate" else 0.75
                requires_manual_review = itype != "exact_duplicate"
                expected_impact = "Removes redundant structured record from cleaned multimodal export."
                available_actions = [
                    {"key": "keep_original_delete_copy", "label": "Keep Original & Remove Copy"},
                    {"key": "keep_both", "label": "Keep Both"},
                    {"key": "dismiss_issue", "label": "Mark as False Positive / Dismiss Issue"},
                ]
            else:
                recommended_action = "manual_review"
                confidence = 0.65
                requires_manual_review = True
                available_actions = [
                    {"key": "edit_metadata", "label": "Edit Metadata Value"},
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "skip_record", "label": "Skip Record"},
                    {"key": "dismiss_issue", "label": "Mark as False Positive / Dismiss Issue"},
                ]

        evidence = {
            "detection_method": issue.get("agent_name", "Audio Agent"),
            "rule_applied": f"{cat}:{itype}",
            "reference_values": details,
            "duplicate_group": (
                {
                    "group_id": details.get("group_id"),
                    "duplicate_type": details.get("duplicate_type"),
                    "duplicate_method": details.get("duplicate_method"),
                    "similarity_score": details.get("similarity_score", sim_score),
                    "hamming_distance": details.get("hamming_distance"),
                    "audio_paths": details.get("audio_paths"),
                    "hashes": details.get("hashes"),
                }
                if (cat == "duplicate_audio" or itype == "audio_label_conflict")
                else None
            ),
            "calculation": (
                f"similarity={sim_score:.2%}"
                if sim_score is not None
                else (observed or details.get("target_sample_rate") or details.get("target_format"))
            ),
            "explanation": explanation,
            "confidence": confidence,
            "requires_manual_review": requires_manual_review,
            "explanation_source": "Python DSP & Metadata Rules",
            "available_actions": available_actions,
            "expected_impact": expected_impact,
        }

        return {
            "issue_index": issue_index,
            "agent_name": self.agent_name,
            "issue_category": cat,
            "issue_type": itype,
            "severity": severity,
            "record_id": rec_id,
            "row_number": row_num,
            "audio_path": audio_path,
            "field_name": field_name,
            "original_value": None if observed is None else str(observed),
            "suggested_value": suggested_value,
            "matched_record_id": matched_id,
            "matched_audio_path": matched_audio,
            "recommended_action": recommended_action,
            "reasoning": explanation,
            "evidence": evidence,
            "expected_impact": expected_impact,
            "confidence": confidence,
            "requires_manual_review": requires_manual_review,
        }
