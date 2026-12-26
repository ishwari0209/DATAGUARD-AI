"""Agent 1: Audio Integrity Detection Agent (Missing, Null, Broken, Corrupted & Invalid Audio)."""

from __future__ import annotations

from typing import Any, Dict, List

from app.services.audio_preprocessing import AUDIO_EXT_TO_CANONICAL, PreprocessedAudioRecord


class AudioIntegrityAgent:
    """Detects missing audio files, null/broken references, invalid URLs, and corrupted/unreadable recordings."""

    agent_name = "Audio Integrity Agent"
    issue_category = "missing_audio"

    def detect(
        self,
        records: List[PreprocessedAudioRecord],
        *,
        dataset_mode: str = "audio",
        has_annotations: bool = False,
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        del config
        issues: List[Dict[str, Any]] = []
        counts: Dict[str, int] = {
            "null_audio_reference": 0,
            "broken_audio_path": 0,
            "missing_audio_file": 0,
            "missing_multimodal_audio": 0,
            "missing_annotation_audio": 0,
            "invalid_audio_url": 0,
            "unsafe_audio_url": 0,
            "broken_audio_url": 0,
            "inaccessible_audio_url": 0,
            "non_audio_url_response": 0,
            "corrupted_audio": 0,
            "invalid_audio_signature": 0,
        }

        for rec in records:
            err = (rec.error_reason or "").lower()
            is_url = bool(rec.source_url is not None or rec.fetch_status)
            fstatus = (rec.fetch_status or "").lower()
            display_ref = rec.source_url if is_url and rec.source_url else (rec.relative_path or rec.filename)

            if not rec.audio_exists:
                if (
                    "null_reference" in err
                    or "empty_or_null" in err
                    or fstatus == "empty_url"
                    or (not rec.relative_path and not rec.source_url)
                ):
                    issue_type = "null_audio_reference"
                    explanation = (
                        f"Record '{rec.record_id}' (row {rec.row_number}) has a null or empty audio "
                        f"{'URL' if is_url else 'path'} reference."
                    )
                elif fstatus == "invalid_url":
                    issue_type = "invalid_audio_url"
                    explanation = (
                        f"Record '{rec.record_id}' (row {rec.row_number}) has an invalid audio URL "
                        f"('{rec.source_url}'): {rec.error_reason}"
                    )
                elif fstatus == "unsafe_url_ssrf":
                    issue_type = "unsafe_audio_url"
                    explanation = (
                        f"Record '{rec.record_id}' (row {rec.row_number}) uses a blocked/unsafe audio URL "
                        f"('{rec.source_url}'): {rec.error_reason}"
                    )
                elif fstatus == "http_error":
                    issue_type = "broken_audio_url"
                    explanation = (
                        f"Broken audio URL for '{rec.record_id}' (row {rec.row_number}): {rec.error_reason}"
                    )
                elif fstatus == "html_or_non_audio":
                    issue_type = "non_audio_url_response"
                    explanation = (
                        f"Audio URL for '{rec.record_id}' returned HTML or non-audio payload: {rec.error_reason}"
                    )
                elif fstatus in {"timeout", "inaccessible_url", "size_limit_exceeded"}:
                    issue_type = "inaccessible_audio_url"
                    explanation = (
                        f"Inaccessible audio URL for '{rec.record_id}' (row {rec.row_number}): {rec.error_reason}"
                    )
                elif dataset_mode == "multimodal":
                    issue_type = "missing_multimodal_audio"
                    explanation = (
                        f"Multimodal record '{rec.record_id}' (row {rec.row_number}) references missing audio "
                        f"'{rec.relative_path}'."
                    )
                elif has_annotations:
                    issue_type = "missing_annotation_audio"
                    explanation = (
                        f"Annotation record '{rec.record_id}' (row {rec.row_number}) references missing audio "
                        f"'{rec.relative_path}'."
                    )
                elif "broken" in err or "unsafe" in err:
                    issue_type = "broken_audio_path"
                    explanation = (
                        f"Broken or invalid audio path '{rec.relative_path}' for record '{rec.record_id}'."
                    )
                else:
                    issue_type = "missing_audio_file"
                    explanation = (
                        f"Expected audio file '{rec.relative_path or rec.filename}' could not be found."
                    )

                counts[issue_type] = counts.get(issue_type, 0) + 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": issue_type,
                        "severity": "high",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "audio_path": display_ref,
                        "field_name": "audio_url" if is_url else ("audio_path" if dataset_mode == "multimodal" else None),
                        "observed_value": rec.source_url if is_url else rec.relative_path,
                        "matched_record_id": None,
                        "matched_audio_path": None,
                        "similarity_score": None,
                        "suggested_action": "edit_url" if is_url else "replace_audio",
                        "explanation": explanation,
                        "details": {
                            "error_reason": rec.error_reason,
                            "dataset_mode": dataset_mode,
                            "is_url_record": is_url,
                            "source_url": rec.source_url,
                            "fetch_status": rec.fetch_status,
                        },
                    }
                )
                continue

            if rec.is_corrupted or not rec.is_readable:
                is_unsupported_or_sig = "unsupported" in err or "signature" in err or fstatus == "unsupported_or_invalid_audio"
                issue_type = "invalid_audio_signature" if (is_unsupported_or_sig and not rec.is_corrupted) else "corrupted_audio"
                counts[issue_type] = counts.get(issue_type, 0) + 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": issue_type,
                        "severity": "high",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "audio_path": display_ref,
                        "field_name": "audio_url" if is_url else None,
                        "observed_value": display_ref,
                        "matched_record_id": None,
                        "matched_audio_path": None,
                        "similarity_score": None,
                        "suggested_action": "edit_url" if is_url else "replace_audio",
                        "explanation": (
                            f"Audio file '{display_ref}' (record '{rec.record_id}') is corrupted or unreadable: "
                            f"{rec.error_reason or 'invalid audio stream or container header'}."
                        ),
                        "details": {
                            "file_size": rec.file_size,
                            "declared_extension": rec.declared_extension,
                            "detected_format": rec.detected_format,
                            "error_reason": rec.error_reason,
                            "is_url_record": is_url,
                            "source_url": rec.source_url,
                            "fetch_status": rec.fetch_status,
                        },
                    }
                )
                continue

            # Readable file whose extension does not match an audio extension or is malformed
            decl_ext = (rec.declared_extension or "").lower().strip()
            if decl_ext and decl_ext not in AUDIO_EXT_TO_CANONICAL and not rec.detected_format:
                counts["invalid_audio_signature"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "invalid_audio_signature",
                        "severity": "high",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "audio_path": display_ref,
                        "field_name": None,
                        "observed_value": decl_ext,
                        "matched_record_id": None,
                        "matched_audio_path": None,
                        "similarity_score": None,
                        "suggested_action": "remove_row",
                        "explanation": (
                            f"Record '{rec.record_id}' has unsupported audio format '.{decl_ext}'."
                        ),
                        "details": {"declared_extension": decl_ext},
                    }
                )

        return {
            "agent_name": self.agent_name,
            "status": "completed",
            "issues": issues,
            "summary": {
                "total_records": len(records),
                "total_issues": len(issues),
                "counts": counts,
            },
        }
