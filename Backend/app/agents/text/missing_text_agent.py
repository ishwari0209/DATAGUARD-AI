"""Agent 1: Missing Text Detection Agent (Phase 1 read-only detection)."""

from __future__ import annotations

from typing import Any, Dict, List

from app.services.text_preprocessing import PreprocessedTextRecord

NULL_PLACEHOLDERS = {
    "null",
    "none",
    "n/a",
    "na",
    "nan",
    "nil",
    "undefined",
    "missing",
    "-",
    "--",
}


class MissingTextAgent:
    """Detects missing fields, null values, empty strings, whitespace-only text, and empty documents."""

    agent_name = "Missing Text Agent"
    issue_category = "missing_text"

    def detect(
        self,
        records: List[PreprocessedTextRecord],
        file_type: str = "csv",
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        issues: List[Dict[str, Any]] = []
        counts = {
            "missing_field": 0,
            "null_value": 0,
            "empty_string": 0,
            "empty_document": 0,
            "whitespace_only": 0,
            "null_placeholder": 0,
        }

        is_single_doc_txt = file_type == "txt" and len(records) == 1

        for rec in records:
            if rec.is_missing_field:
                counts["missing_field"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "missing_field",
                        "severity": "high",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "field_name": rec.field_name,
                        "original_text": None,
                        "matched_record_id": None,
                        "matched_text": None,
                        "similarity_score": None,
                        "suggested_correction": None,
                        "explanation": (
                            f"Field '{rec.field_name}' is absent from record '{rec.record_id}'."
                        ),
                        "details": {"reason": "missing_key"},
                    }
                )
                continue

            if rec.original_text is None:
                counts["null_value"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "null_value",
                        "severity": "high",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "field_name": rec.field_name,
                        "original_text": None,
                        "matched_record_id": None,
                        "matched_text": None,
                        "similarity_score": None,
                        "suggested_correction": None,
                        "explanation": (
                            f"Field '{rec.field_name}' contains a NULL value in record '{rec.record_id}'."
                        ),
                        "details": {"reason": "null"},
                    }
                )
                continue

            if rec.original_text == "":
                issue_type = "empty_document" if is_single_doc_txt else "empty_string"
                counts[issue_type] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": issue_type,
                        "severity": "high",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "field_name": rec.field_name,
                        "original_text": rec.original_text,
                        "matched_record_id": None,
                        "matched_text": None,
                        "similarity_score": None,
                        "suggested_correction": None,
                        "explanation": (
                            f"Record '{rec.record_id}' has an empty text value in '{rec.field_name}'."
                        ),
                        "details": {"char_count": 0},
                    }
                )
                continue

            if rec.original_text.strip() == "":
                counts["whitespace_only"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "whitespace_only",
                        "severity": "medium",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "field_name": rec.field_name,
                        "original_text": rec.original_text,
                        "matched_record_id": None,
                        "matched_text": None,
                        "similarity_score": None,
                        "suggested_correction": None,
                        "explanation": (
                            f"Record '{rec.record_id}' contains only whitespace characters ({len(rec.original_text)} chars)."
                        ),
                        "details": {"char_count": len(rec.original_text)},
                    }
                )
                continue

            stripped_lower = rec.original_text.strip().lower()
            if stripped_lower in NULL_PLACEHOLDERS:
                counts["null_placeholder"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "null_placeholder",
                        "severity": "medium",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "field_name": rec.field_name,
                        "original_text": rec.original_text,
                        "matched_record_id": None,
                        "matched_text": None,
                        "similarity_score": None,
                        "suggested_correction": None,
                        "explanation": (
                            f"Record '{rec.record_id}' contains null-like placeholder token '{rec.original_text.strip()}'."
                        ),
                        "details": {"placeholder_token": stripped_lower},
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
