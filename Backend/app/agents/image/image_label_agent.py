"""Agent 5: Image Label & Annotation Validation Agent."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

from app.services.image_preprocessing import PreprocessedImageRecord


class ImageLabelAgent:
    """Validates image labels/annotations ONLY when labels exist; skips safely when unlabeled."""

    agent_name = "Image Label Agent"
    issue_category = "image_label"

    def detect(
        self,
        records: List[PreprocessedImageRecord],
        *,
        label_column: Optional[str] = None,
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        cfg = dict(config or {})
        issues: List[Dict[str, Any]] = []
        counts = {
            "missing_label": 0,
            "empty_label": 0,
            "invalid_label": 0,
            "inconsistent_label_format": 0,
        }

        has_any_labels = bool(label_column) or any(
            rec.has_label_field or (rec.label is not None and str(rec.label).strip() != "")
            for rec in records
        )
        if not has_any_labels:
            return {
                "agent_name": self.agent_name,
                "status": "completed",
                "issues": [],
                "summary": {
                    "total_issues": 0,
                    "skipped": True,
                    "skip_reason": "No label or annotation column present in dataset.",
                    "breakdown": counts,
                },
            }

        valid_labels_raw: List[str] = [
            str(lbl) for lbl in (cfg.get("valid_labels") or []) if str(lbl).strip() != ""
        ]
        valid_labels_exact = set(valid_labels_raw)
        valid_labels_lower: Dict[str, str] = {lbl.strip().lower(): lbl for lbl in valid_labels_raw}

        variant_counts: Dict[str, Counter] = defaultdict(Counter)
        for rec in records:
            if rec.label is not None and rec.label.strip() != "":
                variant_counts[rec.label.strip().lower()][rec.label] += 1

        canonical_variant_map: Dict[str, str] = {}
        for norm_lbl, counter in variant_counts.items():
            if len(counter) > 1:
                canonical_variant_map[norm_lbl] = counter.most_common(1)[0][0]

        field_name = label_column or "label"

        for rec in records:
            img_path = rec.relative_path or rec.filename
            if rec.label is None:
                counts["missing_label"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "missing_label",
                        "severity": "high",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "image_path": img_path,
                        "field_name": field_name,
                        "observed_value": None,
                        "matched_record_id": None,
                        "matched_image_path": None,
                        "similarity_score": None,
                        "suggested_action": "edit_label",
                        "explanation": (
                            f"Label '{field_name}' is missing (null) for image record '{rec.record_id}' ({img_path})."
                        ),
                        "details": {"label_column": field_name},
                    }
                )
                continue

            raw_lbl = str(rec.label)
            if raw_lbl.strip() == "":
                counts["empty_label"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "empty_label",
                        "severity": "high",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "image_path": img_path,
                        "field_name": field_name,
                        "observed_value": raw_lbl,
                        "matched_record_id": None,
                        "matched_image_path": None,
                        "similarity_score": None,
                        "suggested_action": "edit_label",
                        "explanation": (
                            f"Label '{field_name}' is empty for image record '{rec.record_id}' ({img_path})."
                        ),
                        "details": {"label_column": field_name},
                    }
                )
                continue

            norm_lbl = raw_lbl.strip().lower()
            if valid_labels_exact:
                if raw_lbl not in valid_labels_exact:
                    canonical = valid_labels_lower.get(norm_lbl)
                    if canonical is not None:
                        counts["inconsistent_label_format"] += 1
                        issues.append(
                            {
                                "agent_name": self.agent_name,
                                "issue_category": self.issue_category,
                                "issue_type": "inconsistent_label_format",
                                "severity": "medium",
                                "record_id": rec.record_id,
                                "row_number": rec.row_number,
                                "image_path": img_path,
                                "field_name": field_name,
                                "observed_value": raw_lbl,
                                "matched_record_id": None,
                                "matched_image_path": None,
                                "similarity_score": None,
                                "suggested_action": "normalize_label",
                                "explanation": (
                                    f"Label '{raw_lbl}' differs in casing/whitespace from configured label '{canonical}'."
                                ),
                                "details": {
                                    "label_column": field_name,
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
                                "image_path": img_path,
                                "field_name": field_name,
                                "observed_value": raw_lbl,
                                "matched_record_id": None,
                                "matched_image_path": None,
                                "similarity_score": None,
                                "suggested_action": "edit_label",
                                "explanation": (
                                    f"Label '{raw_lbl}' is not in the configured valid label list: {valid_labels_raw}."
                                ),
                                "details": {
                                    "label_column": field_name,
                                    "valid_labels": valid_labels_raw,
                                },
                            }
                        )
            elif norm_lbl in canonical_variant_map:
                canonical = canonical_variant_map[norm_lbl]
                if raw_lbl != canonical:
                    counts["inconsistent_label_format"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "inconsistent_label_format",
                            "severity": "medium",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "image_path": img_path,
                            "field_name": field_name,
                            "observed_value": raw_lbl,
                            "matched_record_id": None,
                            "matched_image_path": None,
                            "similarity_score": None,
                            "suggested_action": "normalize_label",
                            "explanation": (
                                f"Inconsistent label formatting '{raw_lbl}'; majority dataset variant is '{canonical}'."
                            ),
                            "details": {
                                "label_column": field_name,
                                "canonical_label": canonical,
                            },
                        }
                    )

        return {
            "agent_name": self.agent_name,
            "status": "completed",
            "issues": issues,
            "summary": {
                "total_issues": len(issues),
                "skipped": False,
                "label_column": field_name,
                "valid_labels": valid_labels_raw,
                "breakdown": counts,
            },
        }
