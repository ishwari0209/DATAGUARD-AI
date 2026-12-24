"""Agent 5: Text Structure & Label Validation Agent (Phase 1 read-only detection)."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

from app.services.text_preprocessing import PreprocessedTextRecord


class TextStructureAgent:
    """Validates formatting consistency, encoding integrity, text length bounds, malformed inputs, and labels."""

    agent_name = "Text Structure & Label Agent"
    issue_category = "structure_label"

    def detect(
        self,
        records: List[PreprocessedTextRecord],
        encoding_issues: List[Dict[str, Any]] | None = None,
        malformed_records: List[Dict[str, Any]] | None = None,
        label_column: Optional[str] = None,
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        cfg = dict(config or {})
        issues: List[Dict[str, Any]] = []
        counts = {
            "malformed_record": 0,
            "encoding_inconsistency": 0,
            "extremely_short_text": 0,
            "unusually_long_text": 0,
            "inconsistent_formatting": 0,
            "missing_label": 0,
            "invalid_label": 0,
            "inconsistent_category": 0,
        }

        min_len = int(cfg.get("min_length_threshold", 3))
        max_len = int(cfg.get("max_length_threshold", 5000))
        valid_labels_raw: List[str] = [
            str(lbl) for lbl in (cfg.get("valid_labels") or []) if str(lbl).strip() != ""
        ]
        valid_labels_exact = set(valid_labels_raw)
        valid_labels_lower: Dict[str, str] = {lbl.strip().lower(): lbl for lbl in valid_labels_raw}

        # 1. Malformed parsed records (e.g. broken JSON/JSONL lines, unaligned CSV rows)
        for mal in malformed_records or []:
            counts["malformed_record"] += 1
            row_num = mal.get("row_number")
            issues.append(
                {
                    "agent_name": self.agent_name,
                    "issue_category": self.issue_category,
                    "issue_type": "malformed_record",
                    "severity": "high",
                    "record_id": f"malformed_row_{row_num}" if row_num is not None else "malformed_file",
                    "row_number": row_num,
                    "field_name": None,
                    "original_text": mal.get("raw_snippet"),
                    "matched_record_id": None,
                    "matched_text": None,
                    "similarity_score": None,
                    "suggested_correction": None,
                    "explanation": str(mal.get("error", "Malformed input record.")),
                    "details": mal,
                }
            )

        # 2. Encoding inconsistencies at file level (skip purely informational UTF-8 BOM marker unless problematic)
        for enc_issue in encoding_issues or []:
            issue_type = str(enc_issue.get("issue_type", ""))
            if issue_type == "bom_detected":
                continue
            counts["encoding_inconsistency"] += 1
            issues.append(
                {
                    "agent_name": self.agent_name,
                    "issue_category": self.issue_category,
                    "issue_type": "encoding_inconsistency",
                    "severity": str(enc_issue.get("severity", "medium")),
                    "record_id": "dataset_encoding",
                    "row_number": None,
                    "field_name": None,
                    "original_text": None,
                    "matched_record_id": None,
                    "matched_text": None,
                    "similarity_score": None,
                    "suggested_correction": "Re-encode source file cleanly as UTF-8 without mixed line endings.",
                    "explanation": str(enc_issue.get("description", "Encoding inconsistency detected.")),
                    "details": enc_issue,
                }
            )

        # Pre-compute label variant clusters when label_column is present (for inconsistent category names)
        label_variant_counts: Dict[str, Counter] = defaultdict(Counter)
        if label_column:
            for rec in records:
                if rec.label is not None and rec.label.strip() != "":
                    norm_lbl = rec.label.strip().lower()
                    label_variant_counts[norm_lbl][rec.label] += 1

        canonical_variant_map: Dict[str, str] = {}
        for norm_lbl, variant_counter in label_variant_counts.items():
            if len(variant_counter) > 1:
                canonical_variant_map[norm_lbl] = variant_counter.most_common(1)[0][0]

        for rec in records:
            text = rec.original_text
            if text is not None and text.strip() != "":
                stripped_len = len(text.strip())
                if 0 < min_len and stripped_len < min_len:
                    counts["extremely_short_text"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "extremely_short_text",
                            "severity": "low",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "field_name": rec.field_name,
                            "original_text": text,
                            "matched_record_id": None,
                            "matched_text": None,
                            "similarity_score": None,
                            "suggested_correction": None,
                            "explanation": (
                                f"Text length ({stripped_len} char(s)) is below the minimum threshold ({min_len})."
                            ),
                            "details": {"char_length": stripped_len, "min_threshold": min_len},
                        }
                    )

                if len(text) > max_len:
                    counts["unusually_long_text"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "unusually_long_text",
                            "severity": "medium",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "field_name": rec.field_name,
                            "original_text": text[:500] + ("..." if len(text) > 500 else ""),
                            "matched_record_id": None,
                            "matched_text": None,
                            "similarity_score": None,
                            "suggested_correction": None,
                            "explanation": (
                                f"Text length ({len(text)} chars) exceeds maximum expected threshold ({max_len})."
                            ),
                            "details": {"char_length": len(text), "max_threshold": max_len},
                        }
                    )

                # Formatting consistency: ALL CAPS shouting or unbalanced structural brackets/quotes
                alpha_chars = [c for c in text if c.isalpha()]
                if len(alpha_chars) >= 12 and all(c.isupper() for c in alpha_chars):
                    counts["inconsistent_formatting"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "inconsistent_formatting",
                            "severity": "low",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "field_name": rec.field_name,
                            "original_text": text,
                            "matched_record_id": None,
                            "matched_text": None,
                            "similarity_score": None,
                            "suggested_correction": None,
                            "explanation": (
                                f"Record uses all-uppercase formatting across {len(alpha_chars)} alphabetic characters."
                            ),
                            "details": {"formatting_pattern": "all_uppercase"},
                        }
                    )

            # Label validation ONLY when label_column is configured/selected
            if label_column:
                if rec.label is None or rec.label.strip() == "":
                    counts["missing_label"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "missing_label",
                            "severity": "high",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "field_name": label_column,
                            "original_text": rec.label,
                            "matched_record_id": None,
                            "matched_text": None,
                            "similarity_score": None,
                            "suggested_correction": None,
                            "explanation": (
                                f"Label column '{label_column}' is missing or empty for record '{rec.record_id}'."
                            ),
                            "details": {"label_column": label_column},
                        }
                    )
                    continue

                raw_lbl = rec.label
                norm_lbl = raw_lbl.strip().lower()

                if valid_labels_exact:
                    if raw_lbl not in valid_labels_exact:
                        canonical = valid_labels_lower.get(norm_lbl)
                        if canonical is not None:
                            counts["inconsistent_category"] += 1
                            issues.append(
                                {
                                    "agent_name": self.agent_name,
                                    "issue_category": self.issue_category,
                                    "issue_type": "inconsistent_category",
                                    "severity": "medium",
                                    "record_id": rec.record_id,
                                    "row_number": rec.row_number,
                                    "field_name": label_column,
                                    "original_text": raw_lbl,
                                    "matched_record_id": None,
                                    "matched_text": None,
                                    "similarity_score": None,
                                    "suggested_correction": canonical,
                                    "explanation": (
                                        f"Label '{raw_lbl}' differs in casing/whitespace from configured label '{canonical}'."
                                    ),
                                    "details": {
                                        "label_column": label_column,
                                        "canonical_label": canonical,
                                    },
                                }
                            )
                        else:
                            counts["invalid_label"] += 1
                            issues.append(
                                {
                                    "agent_name": self.agent_name,
                                    "issue_category": self.issue_category,
                                    "issue_type": "invalid_label",
                                    "severity": "high",
                                    "record_id": rec.record_id,
                                    "row_number": rec.row_number,
                                    "field_name": label_column,
                                    "original_text": raw_lbl,
                                    "matched_record_id": None,
                                    "matched_text": None,
                                    "similarity_score": None,
                                    "suggested_correction": None,
                                    "explanation": (
                                        f"Label '{raw_lbl}' is not in the configured valid label set: {valid_labels_raw}."
                                    ),
                                    "details": {
                                        "label_column": label_column,
                                        "valid_labels": valid_labels_raw,
                                    },
                                }
                            )
                elif norm_lbl in canonical_variant_map:
                    canonical = canonical_variant_map[norm_lbl]
                    if raw_lbl != canonical:
                        counts["inconsistent_category"] += 1
                        issues.append(
                            {
                                "agent_name": self.agent_name,
                                "issue_category": self.issue_category,
                                "issue_type": "inconsistent_category",
                                "severity": "medium",
                                "record_id": rec.record_id,
                                "row_number": rec.row_number,
                                "field_name": label_column,
                                "original_text": raw_lbl,
                                "matched_record_id": None,
                                "matched_text": None,
                                "similarity_score": None,
                                "suggested_correction": canonical,
                                "explanation": (
                                    f"Inconsistent category formatting '{raw_lbl}'; majority dataset variant is '{canonical}'."
                                ),
                                "details": {
                                    "label_column": label_column,
                                    "majority_variant": canonical,
                                },
                            }
                        )

        return {
            "agent_name": self.agent_name,
            "status": "completed",
            "issues": issues,
            "summary": {
                "total_issues": len(issues),
                "label_column": label_column,
                "valid_labels": valid_labels_raw,
                "breakdown": counts,
            },
        }
