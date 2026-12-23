from typing import Any, Dict, List

import pandas as pd

SCORING_FORMULA_NOTES = (
    "Data Quality Score (0–100) = 0.30 × Completeness + 0.25 × Uniqueness + "
    "0.25 × Validity + 0.20 × Consistency. "
    "Completeness = 100 × (1 - missing_cells / total_cells); "
    "Uniqueness = 100 × (1 - exact_duplicate_rows / total_rows) minus up to 10 pts for partial key duplicates; "
    "Validity = 100 × (1 - min(1, (anomaly_rows + invalid_cells) / total_rows)); "
    "Consistency = 100 × (1 - min(1, inconsistent_format_cells / total_cells)). "
    "Note: This score measures structural, statistical, and formatting quality—not real-world factual accuracy."
)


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

    overall = round(
        max(
            0.0,
            min(
                100.0,
                0.30 * completeness
                + 0.25 * uniqueness
                + 0.25 * validity
                + 0.20 * consistency,
            ),
        ),
        1,
    )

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
