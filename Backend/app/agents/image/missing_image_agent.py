"""Agent 1: Missing & Corrupted Image Detection Agent."""

from __future__ import annotations

from typing import Any, Dict, List

from app.services.image_preprocessing import PreprocessedImageRecord


class MissingImageAgent:
    """Detects missing files, null/empty references, broken paths, and corrupted/unreadable images."""

    agent_name = "Missing Image Agent"
    issue_category = "missing_image"

    def detect(
        self,
        records: List[PreprocessedImageRecord],
        *,
        dataset_mode: str = "image",
        has_annotations: bool = False,
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        issues: List[Dict[str, Any]] = []
        counts = {
            "null_image_reference": 0,
            "broken_image_path": 0,
            "missing_image_file": 0,
            "missing_multimodal_image": 0,
            "missing_annotation_image": 0,
            "invalid_image_url": 0,
            "unsafe_image_url": 0,
            "broken_image_url": 0,
            "inaccessible_image_url": 0,
            "non_image_url_response": 0,
            "corrupted_image": 0,
        }

        for rec in records:
            err = (rec.error_reason or "").lower()
            is_url = bool(rec.source_url is not None or rec.fetch_status)
            fstatus = (rec.fetch_status or "").lower()

            if not rec.image_exists:
                if "null_reference" in err or "empty_or_null" in err or fstatus == "empty_url" or (not rec.relative_path and not rec.source_url):
                    issue_type = "null_image_reference"
                    explanation = (
                        f"Record '{rec.record_id}' (row {rec.row_number}) has a null or empty image {'URL' if is_url else 'path'} reference."
                    )
                elif fstatus == "invalid_url":
                    issue_type = "invalid_image_url"
                    explanation = (
                        f"Record '{rec.record_id}' (row {rec.row_number}) has an invalid image URL format ('{rec.source_url}'): {rec.error_reason}"
                    )
                elif fstatus == "unsafe_url_ssrf":
                    issue_type = "unsafe_image_url"
                    explanation = (
                        f"Record '{rec.record_id}' (row {rec.row_number}) uses a blocked/unsafe URL ('{rec.source_url}'): {rec.error_reason}"
                    )
                elif fstatus == "http_error":
                    issue_type = "broken_image_url"
                    explanation = (
                        f"Broken image URL for '{rec.record_id}' (row {rec.row_number}): {rec.error_reason}"
                    )
                elif fstatus == "html_or_non_image":
                    issue_type = "non_image_url_response"
                    explanation = (
                        f"Image URL for '{rec.record_id}' returned HTML or non-image content instead of an image: {rec.error_reason}"
                    )
                elif fstatus in {"timeout", "inaccessible_url", "size_limit_exceeded"}:
                    issue_type = "inaccessible_image_url"
                    explanation = (
                        f"Inaccessible image URL for '{rec.record_id}' (row {rec.row_number}): {rec.error_reason}"
                    )
                elif dataset_mode == "multimodal":
                    issue_type = "missing_multimodal_image"
                    explanation = (
                        f"Multimodal record '{rec.record_id}' (row {rec.row_number}) references missing image "
                        f"'{rec.relative_path}'."
                    )
                elif has_annotations:
                    issue_type = "missing_annotation_image"
                    explanation = (
                        f"Annotation record '{rec.record_id}' (row {rec.row_number}) references missing image "
                        f"'{rec.relative_path}'."
                    )
                elif "broken" in err or "unsafe" in err:
                    issue_type = "broken_image_path"
                    explanation = (
                        f"Broken or invalid image path '{rec.relative_path}' for record '{rec.record_id}'."
                    )
                else:
                    issue_type = "missing_image_file"
                    explanation = (
                        f"Expected image file '{rec.relative_path or rec.filename}' could not be found."
                    )

                display_ref = rec.source_url if is_url and rec.source_url else (rec.relative_path or rec.filename)
                counts[issue_type] = counts.get(issue_type, 0) + 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": issue_type,
                        "severity": "high",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "image_path": display_ref,
                        "field_name": "image_url" if is_url else ("image_path" if dataset_mode == "multimodal" else None),
                        "observed_value": rec.source_url if is_url else rec.relative_path,
                        "matched_record_id": None,
                        "matched_image_path": None,
                        "similarity_score": None,
                        "suggested_action": "edit_url" if is_url else "replace_image",
                        "explanation": explanation,
                        "details": {
                            "error_reason": rec.error_reason,
                            "dataset_mode": dataset_mode,
                            "is_url_record": is_url,
                            "source_url": rec.source_url,
                            "fetch_status": rec.fetch_status,
                            "url_fetch": (rec.quality_metrics or {}).get("url_fetch"),
                            "available_actions": (
                                ["edit_url", "replace_url", "remove_row", "reject"]
                                if is_url
                                else ["replace_image", "remove_row", "reject"]
                            ),
                            "requires_manual_review": True,
                        },
                    }
                )
                continue

            if rec.is_corrupted or (rec.image_exists and not rec.is_readable and "unsupported" not in err):
                display_ref = rec.source_url if is_url and rec.source_url else (rec.relative_path or rec.filename)
                counts["corrupted_image"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "corrupted_image",
                        "severity": "high",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "image_path": display_ref,
                        "field_name": "image_url" if is_url else ("image_path" if dataset_mode == "multimodal" else None),
                        "observed_value": rec.source_url if is_url else (rec.error_reason or "Unreadable image bytes"),
                        "matched_record_id": None,
                        "matched_image_path": None,
                        "similarity_score": None,
                        "suggested_action": "edit_url" if is_url else "replace_image",
                        "explanation": (
                            f"Image '{display_ref}' (record '{rec.record_id}') is corrupted "
                            f"or unreadable: {rec.error_reason or 'decoder verification failed'}."
                        ),
                        "details": {
                            "error_reason": rec.error_reason,
                            "file_size": rec.file_size,
                            "sha256_hash": rec.sha256_hash,
                            "is_url_record": is_url,
                            "source_url": rec.source_url,
                            "fetch_status": rec.fetch_status,
                            "available_actions": (
                                ["edit_url", "replace_url", "remove_row", "reject"]
                                if is_url
                                else ["replace_image", "remove_row", "reject"]
                            ),
                            "requires_manual_review": True,
                        },
                    }
                )

        return {
            "agent_name": self.agent_name,
            "status": "completed",
            "issues": issues,
            "summary": {
                "total_issues": len(issues),
                "breakdown": counts,
            },
        }
