from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd

DQS_WEIGHTS = {
    "completeness": 0.30,
    "uniqueness": 0.25,
    "validity": 0.25,
    "consistency": 0.20,
}

SCORING_FORMULA_NOTES = (
    "Data Quality Score (0–100) = 0.30 × Completeness + 0.25 × Uniqueness + "
    "0.25 × Validity + 0.20 × Consistency. "
    "Completeness = 100 × (1 - missing_cells / total_cells); "
    "Uniqueness = 100 × (1 - exact_duplicate_rows / total_rows) minus up to 10 pts for partial key duplicates; "
    "Validity = 100 × (1 - min(1, (anomaly_rows + invalid_cells) / total_rows)); "
    "Consistency = 100 × (1 - min(1, inconsistent_format_cells / total_cells)). "
    "Note: This score measures structural, statistical, and formatting quality—not real-world factual accuracy."
)

TEXT_SCORING_FORMULA_NOTES = (
    "Data Quality Score (0–100) = 0.30 × Completeness + 0.25 × Uniqueness + "
    "0.25 × Validity + 0.20 × Consistency. "
    "Each detected issue type maps exclusively to one dimension and is deduplicated per unique record "
    "so no single record or issue is double-counted."
)

TEXT_METRIC_DEFINITIONS = {
    "completeness": {
        "label": "Completeness",
        "weight": 0.30,
        "definition": (
            "Percentage of records containing meaningful, non-empty primary text "
            "(excludes null values, missing fields, empty strings/documents, whitespace-only text, and null placeholders)."
        ),
    },
    "uniqueness": {
        "label": "Uniqueness",
        "weight": 0.25,
        "definition": (
            "Percentage of unique records accounting for duplicate severity and chosen duplicate policy "
            "(exact copies = 1.0 penalty, normalized formatting duplicates = 0.6, intra-record repetition = 0.4, "
            "semantic matches = 0.25 advisory penalty; semantic/normalized pairs resolved via applied Keep Both policy are not penalized)."
        ),
    },
    "validity": {
        "label": "Validity",
        "weight": 0.25,
        "definition": (
            "Percentage of distinct records satisfying content and validation rules "
            "(free from HTML tags, encoding corruption, OCR artifacts, excessive symbol noise, "
            "spelling/grammar errors, malformed parsing, length violations, and invalid/missing labels)."
        ),
    },
    "consistency": {
        "label": "Consistency",
        "weight": 0.20,
        "definition": (
            "Percentage of distinct records following expected formatting and structural uniformity rules "
            "(free from excessive whitespace, punctuation spacing errors, accidental repeated words, "
            "inconsistent text casing, and non-canonical category labels)."
        ),
    },
}

_TEXT_COMPLETENESS_TYPES = {
    "missing_field",
    "null_value",
    "empty_string",
    "empty_document",
    "whitespace_only",
    "null_placeholder",
}

_TEXT_VALIDITY_TYPES = {
    "html_tags",
    "corrupted_text",
    "ocr_artifacts",
    "excessive_special_chars",
    "repeated_characters",
    "spelling_error",
    "grammar_error",
    "malformed_record",
    "encoding_inconsistency",
    "invalid_label",
    "missing_label",
    "extremely_short_text",
    "unusually_long_text",
}

_TEXT_CONSISTENCY_TYPES = {
    "excessive_whitespace",
    "spacing_error",
    "repeated_word",
    "inconsistent_formatting",
    "inconsistent_category",
}

_DUPLICATE_PENALTY_BY_TYPE = {
    "exact_duplicate": 1.0,
    "normalized_duplicate": 0.6,
    "intra_record_sentence": 0.4,
    "semantic_duplicate": 0.25,
}


def compute_weighted_dqs(
    completeness: float,
    uniqueness: float,
    validity: float,
    consistency: float,
) -> float:
    """Compute canonical DataGuard AI Data Quality Score (0-100, 1 decimal) using shared weights."""
    raw = (
        DQS_WEIGHTS["completeness"] * completeness
        + DQS_WEIGHTS["uniqueness"] * uniqueness
        + DQS_WEIGHTS["validity"] * validity
        + DQS_WEIGHTS["consistency"] * consistency
    )
    return round(max(0.0, min(100.0, raw)), 1)


def compute_quality_scores(
    df: pd.DataFrame,
    missing_report: Dict[str, Any],
    duplicate_report: Dict[str, Any],
    anomaly_report: Dict[str, Any],
    consistency_metrics: Dict[str, Any],
    all_findings: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute overall and 4-dimension Data Quality Scores plus column-wise quality breakdown."""
    total_rows = max(1, int(len(df)))
    total_cols = max(1, int(len(df.columns)))
    total_cells = max(1, total_rows * total_cols)

    # 1. Completeness
    missing_cells = int(missing_report.get("total_missing_cells", 0))
    completeness = round(max(0.0, min(100.0, 100.0 * (1.0 - (missing_cells / total_cells)))), 1)

    # 2. Uniqueness
    exact_dups = int(duplicate_report.get("exact_duplicate_count", 0))
    partial_pct = float(duplicate_report.get("partial_duplicate_percentage", 0.0))
    uniqueness_raw = 100.0 * (1.0 - (exact_dups / total_rows)) - min(10.0, partial_pct * 0.5)
    uniqueness = round(max(0.0, min(100.0, uniqueness_raw)), 1)

    # 3. Validity (Isolation Forest outliers + invalid domain values)
    anomaly_count = int(anomaly_report.get("anomaly_count", 0))
    invalid_cells = int(consistency_metrics.get("invalid_value_cells", 0))
    validity_raw = 100.0 * (1.0 - min(1.0, (anomaly_count + invalid_cells) / total_rows))
    validity = round(max(0.0, min(100.0, validity_raw)), 1)

    # 4. Consistency (mixed text casing / whitespace / mixed date formats)
    inconsistent_cells = int(consistency_metrics.get("inconsistent_cells", 0))
    consistency_raw = 100.0 * (1.0 - min(1.0, inconsistent_cells / total_cells))
    consistency = round(max(0.0, min(100.0, consistency_raw)), 1)

    overall = compute_weighted_dqs(completeness, uniqueness, validity, consistency)

    severity_breakdown = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
    for f in all_findings:
        sev = f.get("severity", "Low")
        if sev in severity_breakdown:
            severity_breakdown[sev] += 1

    # Column-wise quality breakdown
    missing_by_col = {
        c["column"]: c for c in missing_report.get("column_stats", [])
    }
    anomaly_by_col = anomaly_report.get("column_anomaly_counts", {})
    format_by_col: Dict[str, int] = {}
    for f in all_findings:
        col = f.get("column_name")
        if col and f.get("issue_type") in {
            "inconsistent_text",
            "date_format_inconsistency",
            "invalid_date",
            "invalid_negative_value",
        }:
            format_by_col[col] = format_by_col.get(col, 0) + int(f.get("affected_count", 0))

    column_quality: List[Dict[str, Any]] = []
    for col in df.columns:
        col_name = str(col)
        m_info = missing_by_col.get(col_name, {})
        m_count = int(m_info.get("missing_count", 0))
        m_pct = float(m_info.get("missing_percentage", 0.0))
        a_count = int(anomaly_by_col.get(col_name, 0))
        f_count = int(format_by_col.get(col_name, 0))

        col_penalty = m_pct + ((a_count + f_count) / total_rows) * 100.0
        col_score = round(max(0.0, min(100.0, 100.0 - col_penalty)), 1)
        status = (
            "Healthy"
            if col_score >= 95.0
            else "Needs Review"
            if col_score >= 80.0
            else "At Risk"
        )
        column_quality.append(
            {
                "column": col_name,
                "dtype": str(df[col].dtype),
                "missing_count": m_count,
                "missing_percentage": m_pct,
                "anomaly_count": a_count,
                "format_issues": f_count,
                "quality_score": col_score,
                "status": status,
            }
        )

    return {
        "quality_score": {
            "overall_score": overall,
            "completeness_score": completeness,
            "uniqueness_score": uniqueness,
            "validity_score": validity,
            "consistency_score": consistency,
            "severity_breakdown": severity_breakdown,
            "formula_notes": SCORING_FORMULA_NOTES,
        },
        "column_quality": column_quality,
    }


def _record_identity(issue: Dict[str, Any]) -> Tuple[str, str]:
    """Stable non-overlapping record key per issue to prevent double-counting within a dimension."""
    row_num = issue.get("row_number")
    rec_id = str(issue.get("record_id") or "")
    if row_num is not None:
        return ("row", str(row_num))
    return ("id", rec_id or "dataset")


def compute_text_quality_scores(
    total_records: int,
    issues: List[Dict[str, Any]],
    *,
    stage: str = "before_correction",
    dataset_version: str = "original",
    policy_kept_pairs: Optional[Iterable[Tuple[str, str]]] = None,
    evaluated_at: Optional[str] = None,
    export_id: Optional[int] = None,
    export_filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute canonical 0-100 DQS and 4 adapted dimensions for a Text dataset without double-counting.

    DQS = 0.30 * Completeness + 0.25 * Uniqueness + 0.25 * Validity + 0.20 * Consistency
    """
    timestamp = evaluated_at or datetime.now(timezone.utc).isoformat()
    n_records = max(0, int(total_records or 0))
    kept_pair_set: Set[Tuple[str, str]] = set(policy_kept_pairs or ())

    if n_records == 0:
        return {
            "overall_score": 0.0,
            "completeness_score": 0.0,
            "uniqueness_score": 0.0,
            "validity_score": 0.0,
            "consistency_score": 0.0,
            "total_records": 0,
            "total_issues": len(issues),
            "is_empty": True,
            "stage": stage,
            "dataset_version": dataset_version,
            "export_id": export_id,
            "export_filename": export_filename,
            "evaluated_at": timestamp,
            "formula": "DQS = 0.30 * Completeness + 0.25 * Uniqueness + 0.25 * Validity + 0.20 * Consistency",
            "formula_notes": TEXT_SCORING_FORMULA_NOTES,
            "metric_definitions": TEXT_METRIC_DEFINITIONS,
            "breakdown": {
                "incomplete_records": 0,
                "duplicate_penalty_units": 0.0,
                "invalid_records": 0,
                "inconsistent_records": 0,
                "policy_kept_duplicates": 0,
            },
        }

    incomplete_keys: Set[Tuple[str, str]] = set()
    invalid_keys: Set[Tuple[str, str]] = set()
    inconsistent_keys: Set[Tuple[str, str]] = set()
    dup_penalty_by_key: Dict[Tuple[str, str], float] = {}
    policy_kept_count = 0

    for issue in issues:
        cat = str(issue.get("issue_category") or "")
        itype = str(issue.get("issue_type") or "")
        rec_key = _record_identity(issue)

        if cat == "missing_text" or itype in _TEXT_COMPLETENESS_TYPES:
            incomplete_keys.add(rec_key)
        elif cat == "duplicate_text":
            details = issue.get("details") or {}
            method = details.get("duplicate_method", "")
            if itype == "exact_duplicate" and method == "intra_record_sentence":
                penalty_key = "intra_record_sentence"
            else:
                penalty_key = itype

            if penalty_key in ("normalized_duplicate", "semantic_duplicate") and kept_pair_set:
                t_a = str(issue.get("original_text") or "").strip()
                t_b = str(issue.get("matched_text") or "").strip()
                pair_sig = tuple(sorted((t_a, t_b)))
                if pair_sig in kept_pair_set:
                    policy_kept_count += 1
                    continue

            weight = _DUPLICATE_PENALTY_BY_TYPE.get(penalty_key, 0.5)
            prev = dup_penalty_by_key.get(rec_key, 0.0)
            if weight > prev:
                dup_penalty_by_key[rec_key] = weight
        elif itype in _TEXT_VALIDITY_TYPES:
            invalid_keys.add(rec_key)
        elif itype in _TEXT_CONSISTENCY_TYPES:
            inconsistent_keys.add(rec_key)
        elif cat in ("text_noise", "spelling_grammar"):
            invalid_keys.add(rec_key)
        elif cat == "structure_label":
            inconsistent_keys.add(rec_key)

    incomplete_count = min(n_records, len(incomplete_keys))
    dup_penalty_sum = min(float(n_records), sum(dup_penalty_by_key.values()))
    invalid_count = min(n_records, len(invalid_keys))
    inconsistent_count = min(n_records, len(inconsistent_keys))

    completeness = round(max(0.0, min(100.0, 100.0 * (1.0 - (incomplete_count / n_records)))), 1)
    uniqueness = round(max(0.0, min(100.0, 100.0 * (1.0 - (dup_penalty_sum / n_records)))), 1)
    validity = round(max(0.0, min(100.0, 100.0 * (1.0 - (invalid_count / n_records)))), 1)
    consistency = round(max(0.0, min(100.0, 100.0 * (1.0 - (inconsistent_count / n_records)))), 1)
    overall = compute_weighted_dqs(completeness, uniqueness, validity, consistency)

    return {
        "overall_score": overall,
        "completeness_score": completeness,
        "uniqueness_score": uniqueness,
        "validity_score": validity,
        "consistency_score": consistency,
        "total_records": n_records,
        "total_issues": max(0, len(issues) - policy_kept_count),
        "is_empty": False,
        "stage": stage,
        "dataset_version": dataset_version,
        "export_id": export_id,
        "export_filename": export_filename,
        "evaluated_at": timestamp,
        "formula": "DQS = 0.30 * Completeness + 0.25 * Uniqueness + 0.25 * Validity + 0.20 * Consistency",
        "formula_notes": TEXT_SCORING_FORMULA_NOTES,
        "metric_definitions": TEXT_METRIC_DEFINITIONS,
        "breakdown": {
            "incomplete_records": incomplete_count,
            "duplicate_penalty_units": round(dup_penalty_sum, 2),
            "invalid_records": invalid_count,
            "inconsistent_records": inconsistent_count,
            "policy_kept_duplicates": policy_kept_count,
        },
    }


def build_text_quality_comparison(
    before_eval: Dict[str, Any],
    after_eval: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Build explicit Before vs After metric comparison deltas for Text datasets."""
    if not before_eval or not after_eval:
        return None

    dims = []
    for key, field_name in (
        ("completeness", "completeness_score"),
        ("uniqueness", "uniqueness_score"),
        ("validity", "validity_score"),
        ("consistency", "consistency_score"),
    ):
        b_val = float(before_eval.get(field_name, 0.0))
        a_val = float(after_eval.get(field_name, 0.0))
        dims.append(
            {
                "key": key,
                "label": TEXT_METRIC_DEFINITIONS[key]["label"],
                "weight_pct": int(round(TEXT_METRIC_DEFINITIONS[key]["weight"] * 100)),
                "before": round(b_val, 1),
                "after": round(a_val, 1),
                "delta": round(a_val - b_val, 1),
                "definition": TEXT_METRIC_DEFINITIONS[key]["definition"],
            }
        )

    b_overall = float(before_eval.get("overall_score", 0.0))
    a_overall = float(after_eval.get("overall_score", 0.0))
    overall_delta = round(a_overall - b_overall, 1)
    if overall_delta > 0:
        outcome = "improved"
    elif overall_delta < 0:
        outcome = "declined"
    else:
        outcome = "unchanged"

    return {
        "overall_before": round(b_overall, 1),
        "overall_after": round(a_overall, 1),
        "overall_delta": overall_delta,
        "outcome": outcome,
        "records_before": int(before_eval.get("total_records", 0)),
        "records_after": int(after_eval.get("total_records", 0)),
        "issues_before": int(before_eval.get("total_issues", 0)),
        "issues_after": int(after_eval.get("total_issues", 0)),
        "issues_resolved": int(before_eval.get("total_issues", 0)) - int(after_eval.get("total_issues", 0)),
        "dimensions": dims,
        "export_id": after_eval.get("export_id"),
        "export_filename": after_eval.get("export_filename"),
        "evaluated_at": after_eval.get("evaluated_at"),
    }
