from typing import Any, Dict, List, Optional, Set

import pandas as pd

from app.agents.column_classifier import (
    classify_all_columns,
    compute_strategy_outcome,
    is_missing_mask,
)


def _extract_redundant_duplicate_indices(
    duplicate_report: Optional[Dict[str, Any]],
) -> Set[int]:
    """
    Collect 0-based row indices of confirmed redundant duplicate copies only,
    preserving primary canonical rows and legitimate repeated grouping values.
    """
    if not duplicate_report:
        return set()
    indices: Set[int] = set()
    dup_groups = duplicate_report.get("duplicate_groups")
    if isinstance(dup_groups, list):
        for grp in dup_groups:
            if grp.get("duplicate_type") != "exact_duplicate":
                continue
            for r in grp.get("redundant_rows") or []:
                if r is not None:
                    indices.add(int(r) - 1)
    if not indices:
        for r in duplicate_report.get("exact_duplicate_rows") or []:
            if r is not None:
                indices.add(int(r) - 1)
    return indices


def _is_missing_mask(series: pd.Series) -> pd.Series:
    """Return boolean mask where values are null, NaN, NaT, or empty/whitespace strings."""
    return is_missing_mask(series)


def _severity_for_missing_pct(pct: float) -> str:
    if pct >= 30.0:
        return "Critical"
    if pct >= 10.0:
        return "High"
    if pct >= 2.0:
        return "Medium"
    return "Low"


def run_missing_value_agent(
    df: pd.DataFrame,
    duplicate_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Intelligent Data-Type-Aware Missing Value Detection Agent:
    1. Classifies every column semantically (Numerical, Categorical, Date / DateTime,
       Identifier (ID), Email / Phone, Boolean, Free-text).
    2. Detects null, NaN, NaT, literal null strings, and empty values per column.
    3. Selects an analyst-grade remediation strategy per column (mean vs median,
       group-wise imputation, explicit 'Unknown'/'Not Provided', chronological fill,
       deterministic source recovery, or safe missingness preservation).
    4. Excludes confirmed redundant exact duplicate copies from reference statistics
       when `duplicate_report` is supplied.
    """
    work_df = df.reset_index(drop=True)
    total_rows = int(len(work_df))
    total_columns = int(len(work_df.columns))
    total_cells = max(1, total_rows * total_columns)
    redundant_dup_indices = _extract_redundant_duplicate_indices(duplicate_report) if total_columns >= 2 else set()

    col_classifications = classify_all_columns(work_df)

    column_stats: List[Dict[str, Any]] = []
    findings: List[Dict[str, Any]] = []
    affected_row_indices = set()
    total_missing_cells = 0

    for col in work_df.columns:
        col_name = str(col)
        series = work_df[col]
        mask = is_missing_mask(series)
        missing_count = int(mask.sum())
        total_missing_cells += missing_count
        missing_pct = round((missing_count / max(1, total_rows)) * 100.0, 2)

        row_positions = [int(i) + 1 for i, flag in enumerate(mask.tolist()) if flag]
        affected_row_indices.update(row_positions)

        col_class = col_classifications[col_name]
        semantic_type = col_class["semantic_type"]

        outcome = None
        if missing_count > 0:
            outcome = compute_strategy_outcome(
                df=work_df,
                col_name=col_name,
                col_class=col_class,
                col_classifications=col_classifications,
                excluded_indices=redundant_dup_indices if redundant_dup_indices else None,
            )
            if redundant_dup_indices and isinstance(outcome.get("supporting_stats"), dict):
                outcome["supporting_stats"]["excluded_duplicate_rows_count"] = len(redundant_dup_indices)

        col_entry: Dict[str, Any] = {
            "column": col_name,
            "semantic_type": semantic_type,
            "identifier_subtype": col_class.get("identifier_subtype"),
            "pandas_dtype": col_class.get("pandas_dtype"),
            "is_mixed_type": bool(col_class.get("is_mixed_type", False)),
            "classification_confidence": col_class.get("confidence", 0.90),
            "is_ambiguous": bool(col_class.get("is_ambiguous", False)),
            "ambiguity_reason": col_class.get("ambiguity_reason"),
            "candidate_types": col_class.get("candidate_types", [semantic_type]),
            "classification_signals": col_class.get("classification_signals", {}),
            "classification_reason": col_class.get("classification_reason"),
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
            "non_missing_count": total_rows - missing_count,
            "sample_row_numbers": row_positions[:25],
        }
        if outcome is not None:
            col_entry.update(
                {
                    "recommended_method": outcome["method_key"],
                    "recommended_strategy": outcome["strategy"],
                    "action_type": outcome["action_type"],
                    "proposed_value": outcome["proposed_value"],
                    "strategy_reason": outcome["reason"],
                    "available_methods": outcome["available_methods"],
                    "supporting_stats": outcome["supporting_stats"],
                    "confidence": outcome["confidence"],
                    "requires_manual_review": outcome["requires_manual_review"],
                    "per_row_proposals": outcome["per_row_proposals"],
                }
            )
        column_stats.append(col_entry)

        if missing_count > 0 and outcome is not None:
            severity = _severity_for_missing_pct(missing_pct)
            findings.append(
                {
                    "agent_name": "missing_value",
                    "issue_type": "missing_value",
                    "severity": severity,
                    "column_name": col_name,
                    "row_number": row_positions[0] if len(row_positions) == 1 else None,
                    "affected_count": missing_count,
                    "affected_percentage": missing_pct,
                    "observed_value": "null / empty",
                    "score_or_metric": missing_pct,
                    "title": f"{col_name} ({semantic_type}): {missing_count} missing {'value' if missing_count == 1 else 'values'}",
                    "description": (
                        f"Column '{col_name}' [{semantic_type}] contains {missing_count} missing, NaN, or empty "
                        f"values ({missing_pct}% of {total_rows} rows). Strategy: {outcome['strategy']}."
                    ),
                    "recommendation": outcome["reason"],
                    "details": {
                        "semantic_type": semantic_type,
                        "classification_confidence": col_class.get("confidence", 0.90),
                        "is_ambiguous": bool(col_class.get("is_ambiguous", False)),
                        "ambiguity_reason": col_class.get("ambiguity_reason"),
                        "recommended_method": outcome["method_key"],
                        "recommended_strategy": outcome["strategy"],
                        "proposed_value": outcome["proposed_value"],
                        "supporting_stats": outcome["supporting_stats"],
                        "available_methods": outcome["available_methods"],
                        "confidence": outcome["confidence"],
                        "requires_manual_review": outcome["requires_manual_review"],
                        "row_numbers": row_positions[:200],
                        "total_missing_in_column": missing_count,
                    },
                }
            )

    column_stats_sorted = sorted(
        column_stats, key=lambda item: item["missing_percentage"], reverse=True
    )
    highest_missing_columns = [
        c for c in column_stats_sorted if c["missing_count"] > 0
    ][:5]

    completeness_pct = round(
        max(0.0, 100.0 * (1.0 - (total_missing_cells / total_cells))), 2
    )

    return {
        "total_missing_cells": total_missing_cells,
        "total_cells": total_cells,
        "completeness_percentage": completeness_pct,
        "columns_with_missing": sum(1 for c in column_stats if c["missing_count"] > 0),
        "affected_rows": sorted(affected_row_indices),
        "affected_row_count": len(affected_row_indices),
        "column_semantics": col_classifications,
        "column_stats": column_stats_sorted,
        "highest_missing_columns": highest_missing_columns,
        "findings": findings,
        "summary": (
            f"Detected {total_missing_cells} missing cell(s) across "
            f"{sum(1 for c in column_stats if c['missing_count'] > 0)} column(s) with semantic strategy selection."
            if total_missing_cells > 0
            else "No missing, NaN, or empty values detected across any column."
        ),
    }
