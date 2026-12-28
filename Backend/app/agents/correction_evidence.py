import json
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

import pandas as pd
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.schemas.analysis import CorrectionEvidence


class GeminiSuggestionExplanation(BaseModel):
    """Validated Gemini explanation item for a single suggestion."""

    index: int
    explanation: str = Field(..., min_length=5, max_length=600)


class GeminiEnrichmentResponse(BaseModel):
    """Strict Pydantic contract for optional Gemini API JSON responses."""

    executive_summary: str = Field(..., min_length=5, max_length=1200)
    explanations: List[GeminiSuggestionExplanation] = Field(default_factory=list)
    potential_improvements: List[str] = Field(default_factory=list)
    semantic_inconsistencies: List[str] = Field(default_factory=list)


def _fmt_num(val: float) -> Any:
    if pd.isna(val):
        return None
    f = float(val)
    return int(f) if f.is_integer() else round(f, 4)


def compute_numeric_stats(series: pd.Series) -> Dict[str, Any]:
    """Compute real descriptive statistics from valid non-missing numeric values."""
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return {"valid_count": 0}
    return {
        "valid_count": int(len(numeric)),
        "median": _fmt_num(numeric.median()),
        "mean": _fmt_num(numeric.mean()),
        "min": _fmt_num(numeric.min()),
        "max": _fmt_num(numeric.max()),
        "q1": _fmt_num(numeric.quantile(0.25)),
        "q3": _fmt_num(numeric.quantile(0.75)),
        "std": _fmt_num(numeric.std()) if len(numeric) > 1 else 0.0,
    }


def compute_categorical_stats(series: pd.Series) -> Dict[str, Any]:
    """Compute real category counts and mode frequency from non-empty text values."""
    non_empty = series.dropna().astype(str).str.strip()
    non_empty = non_empty[non_empty != ""]
    if non_empty.empty:
        return {"valid_count": 0, "top_categories": {}, "most_frequent_value": None, "mode_frequency": 0}

    counts = non_empty.value_counts()
    top_mode = str(counts.index[0])
    mode_freq = int(counts.iloc[0])
    valid_count = int(len(non_empty))
    mode_pct = round((mode_freq / max(1, valid_count)) * 100.0, 2)
    top_categories = {str(k): int(v) for k, v in counts.head(5).items()}

    return {
        "valid_count": valid_count,
        "distinct_categories": int(counts.shape[0]),
        "most_frequent_value": top_mode,
        "mode_frequency": mode_freq,
        "mode_percentage": mode_pct,
        "top_categories": top_categories,
    }


def build_missing_numeric_evidence(
    col_name: str,
    total_rows: int,
    missing_count: int,
    stats: Dict[str, Any],
) -> CorrectionEvidence:
    valid_count = stats.get("valid_count", 0)
    median_val = stats.get("median")
    mean_val = stats.get("mean")
    q1 = stats.get("q1")
    q3 = stats.get("q3")

    coverage = valid_count / max(1, total_rows)
    confidence = round(max(0.45, min(0.90, coverage * 0.90)), 2)

    calculation = (
        f"Median of {valid_count} valid '{col_name}' values = {median_val} "
        f"(mean = {mean_val}, Q1 = {q1}, Q3 = {q3}, range = [{stats.get('min')}, {stats.get('max')}])"
    )
    explanation = (
        f"Column '{col_name}' is missing {missing_count} of {total_rows} value(s). "
        f"Median imputation ({median_val}) was selected from {valid_count} valid values because the "
        f"median is less sensitive to extreme values than the mean ({mean_val})."
    )
    return CorrectionEvidence(
        detection_method="Null / NaN / Empty Cell Inspection",
        rule_applied="Numeric Median Imputation Policy",
        reference_values={
            "column": col_name,
            "valid_values_count": valid_count,
            "missing_count": missing_count,
            "calculated_median": median_val,
            "calculated_mean": mean_val,
            "min": stats.get("min"),
            "max": stats.get("max"),
            "q1": q1,
            "q3": q3,
        },
        calculation=calculation,
        explanation=explanation,
        confidence=confidence,
        confidence_rationale=(
            f"Derived from {round(coverage * 100, 1)}% non-missing column coverage ({valid_count}/{total_rows} valid rows)."
        ),
        requires_manual_review=True,
        explanation_source="Python Rules",
    )


def build_missing_categorical_evidence(
    col_name: str,
    total_rows: int,
    missing_count: int,
    cat_stats: Dict[str, Any],
    proposed: str,
) -> CorrectionEvidence:
    valid_count = cat_stats.get("valid_count", 0)
    mode_freq = cat_stats.get("mode_frequency", 0)
    mode_pct = cat_stats.get("mode_percentage", 0.0)

    if valid_count > 0:
        confidence = round(max(0.40, min(0.88, (mode_freq / valid_count) * 0.85 + 0.15)), 2)
        calculation = (
            f"Mode('{col_name}') = '{proposed}' occurring {mode_freq} time(s) out of "
            f"{valid_count} valid entries ({mode_pct}%)"
        )
        explanation = (
            f"'{proposed}' is the most frequently occurring non-missing category in '{col_name}' "
            f"({mode_freq} of {valid_count} valid values, {mode_pct}%). Confirm before applying if missingness is meaningful."
        )
        rationale = f"Mode dominance is {mode_pct}% across {valid_count} valid categorical values."
    else:
        confidence = 0.4
        calculation = f"No non-missing values in '{col_name}'; fallback placeholder = '{proposed}'"
        explanation = (
            f"Column '{col_name}' has no valid non-missing categories to compute a mode, "
            f"so '{proposed}' is suggested as an explicit placeholder."
        )
        rationale = "Fallback placeholder used because zero non-missing values exist."

    return CorrectionEvidence(
        detection_method="Null / Empty String Inspection",
        rule_applied="Categorical Mode Imputation Policy" if valid_count > 0 else "Missing Placeholder Fallback",
        reference_values={
            "column": col_name,
            "valid_values_count": valid_count,
            "missing_count": missing_count,
            "most_frequent_value": proposed,
            "mode_frequency": mode_freq,
            "mode_percentage": mode_pct,
            "top_categories": cat_stats.get("top_categories", {}),
        },
        calculation=calculation,
        explanation=explanation,
        confidence=confidence,
        confidence_rationale=rationale,
        requires_manual_review=True,
        explanation_source="Python Rules",
    )


def build_intelligent_missing_evidence(
    outcome: Dict[str, Any],
    row_proposal: Optional[Dict[str, Any]] = None,
) -> CorrectionEvidence:
    """Build structured CorrectionEvidence from deterministic semantic missing-value outcome."""
    ref_vals: Dict[str, Any] = dict(outcome.get("supporting_stats") or {})
    if row_proposal and row_proposal.get("group_label"):
        ref_vals["row_group"] = row_proposal["group_label"]
    if row_proposal and row_proposal.get("proposed_value") is not None:
        ref_vals["row_proposed_value"] = row_proposal["proposed_value"]

    return CorrectionEvidence(
        detection_method=f"Semantic Type & Null Inspection ({outcome.get('semantic_type', 'Unknown')})",
        rule_applied=outcome.get("rule_applied") or outcome.get("strategy") or "Intelligent Missing Value Policy",
        reference_values=ref_vals,
        calculation=outcome.get("calculation"),
        explanation=outcome.get("reason") or "",
        confidence=outcome.get("confidence"),
        confidence_rationale=outcome.get("confidence_rationale"),
        requires_manual_review=bool(outcome.get("requires_manual_review", True)),
        explanation_source="Python Rules",
        semantic_type=outcome.get("semantic_type"),
        method_key=outcome.get("method_key"),
        available_methods=outcome.get("available_methods") or [],
    )


def build_anomaly_evidence(
    col_name: str,
    row_number: int,
    original_val: Any,
    proposed_median: Any,
    anomaly_score: float,
    robust_z: float,
    analyzed_features: List[str],
    col_stats: Dict[str, Any],
    model_config: Optional[Dict[str, Any]] = None,
    newly_discovered: bool = False,
    selected_method: str = "Isolation Forest",
    distribution_type: Optional[str] = None,
    method_selection_reason: Optional[str] = None,
    applicable_bounds: Optional[str] = None,
    other_methods_flagged: Optional[List[str]] = None,
    low_statistical_confidence: bool = False,
) -> CorrectionEvidence:
    valid_count = col_stats.get("valid_count", 0)
    median_val = col_stats.get("median", proposed_median)
    mean_val = col_stats.get("mean")
    q1 = col_stats.get("q1")
    q3 = col_stats.get("q3")
    other_list = list(other_methods_flagged or [])
    is_cat_rarity = selected_method == "Frequency Rarity"

    base_conf = 0.44 + min(0.20, abs(robust_z) * 0.02)
    if low_statistical_confidence:
        base_conf = min(base_conf, 0.48)
    confidence = round(max(0.30, min(0.68, base_conf)), 2)

    bounds_txt = applicable_bounds or f"score = {anomaly_score}; robust |z| = {robust_z}"
    if is_cat_rarity:
        calculation = f"Method: Frequency Rarity | {bounds_txt}; Core categories: {col_stats.get('core_categories', [])}"
    else:
        calculation = (
            f"Method: {selected_method} | {bounds_txt}; "
            f"Reference median of {valid_count} genuine '{col_name}' values = {median_val} "
            f"(IQR = [{q1}, {q3}], skew={col_stats.get('skewness', '—')})"
        )
    prefix = "Newly discovered on cleaned dataset: " if newly_discovered else ""
    other_note = (
        f" Independently corroborated by: {', '.join(other_list)} (agreement indicates extremity, not proof of error)."
        if other_list
        else ""
    )
    sel_note = f" {method_selection_reason}" if method_selection_reason else ""
    ref_note = (
        "Rare categories may represent valid edge cases rather than errors; keep original, mark as valid, or correct manually."
        if is_cat_rarity
        else f"The genuine reference median is {median_val}. Because extreme values may be legitimate domain observations, manual verification is recommended rather than automatically replacing this value."
    )
    explanation = (
        f"{prefix}{col_name} = {original_val} at row {row_number} was flagged as a statistical anomaly by "
        f"{selected_method} ({bounds_txt}).{sel_note}{other_note} {ref_note}"
    )
    rationale = (
        "Low statistical confidence due to small sample size; manual review required."
        if low_statistical_confidence
        else "Statistical extremity or rarity highlights unusual values, not confirmed validity errors."
    )

    optional_est = (
        col_stats.get("optional_statistical_estimate")
        if is_cat_rarity
        else (median_val if median_val is not None else proposed_median)
    )
    optional_est_method = (
        "Dominant Mode (Estimate Only)"
        if (is_cat_rarity and optional_est is not None)
        else ("Reference Median (Estimate Only)" if optional_est is not None else None)
    )

    return CorrectionEvidence(
        detection_method=selected_method,
        rule_applied=f"Adaptive Outlier Verification ({selected_method})",
        reference_values={
            "column": col_name,
            "row_number": row_number,
            "finding_classification": "anomaly",
            "selected_method": selected_method,
            "distribution_type": distribution_type,
            "applicable_bounds": bounds_txt,
            "other_methods_flagged": other_list,
            "anomaly_score": anomaly_score,
            "robust_z_score": robust_z,
            "analyzed_features": analyzed_features,
            "valid_values_count": valid_count,
            "reference_median": median_val,
            "reference_mean": mean_val,
            "std": col_stats.get("std"),
            "skewness": col_stats.get("skewness"),
            "kurtosis": col_stats.get("kurtosis"),
            "mad": col_stats.get("mad"),
            "iqr": col_stats.get("iqr"),
            "q1": q1,
            "q3": q3,
            "min": col_stats.get("min"),
            "max": col_stats.get("max"),
            "core_categories": col_stats.get("core_categories"),
            "core_coverage_pct": col_stats.get("core_coverage_pct"),
            "optional_statistical_estimate": optional_est,
            "optional_estimate_method": optional_est_method,
            "newly_discovered": newly_discovered,
            "model_config": model_config or {},
        },
        calculation=calculation,
        explanation=explanation,
        confidence=confidence,
        confidence_rationale=rationale,
        requires_manual_review=True,
        explanation_source="Python Rules",
        selected_method=selected_method,
        distribution_type=distribution_type,
        method_selection_reason=method_selection_reason,
        applicable_bounds=bounds_txt,
        other_methods_flagged=other_list,
        low_statistical_confidence=low_statistical_confidence,
    )


def build_invalid_negative_evidence(
    col_name: str,
    row_number: int,
    original_val: str,
    proposed_val: str,
    valid_non_neg_stats: Dict[str, Any],
    invalid_count: int,
) -> CorrectionEvidence:
    nn_count = valid_non_neg_stats.get("valid_count", 0)
    nn_median = valid_non_neg_stats.get("median", proposed_val)
    nn_min = valid_non_neg_stats.get("min", 0)
    nn_max = valid_non_neg_stats.get("max", 0)

    calculation = (
        f"Median of {nn_count} valid non-negative '{col_name}' values = {nn_median} "
        f"(valid range = [{nn_min}, {nn_max}])"
    )
    explanation = (
        f"Value '{original_val}' in '{col_name}' (row {row_number}) violates the configured business rule "
        f"that '{col_name}' cannot be negative. The median of {nn_count} valid non-negative records is "
        f"{nn_median}; review before applying so the original record is not silently overwritten."
    )
    return CorrectionEvidence(
        detection_method="Domain Sign Rule Evaluation",
        rule_applied=f"Configured Non-Negative Business Rule ('{col_name}' >= 0)",
        reference_values={
            "column": col_name,
            "row_number": row_number,
            "rule_source": "DataGuard Built-in Domain Rule (NON_NEGATIVE_COL_HINT)",
            "valid_non_negative_count": nn_count,
            "invalid_negative_count": invalid_count,
            "non_negative_median": nn_median,
            "non_negative_mean": valid_non_neg_stats.get("mean"),
            "valid_min": nn_min,
            "valid_max": nn_max,
        },
        calculation=calculation,
        explanation=explanation,
        confidence=0.86 if nn_count >= 3 else 0.65,
        confidence_rationale=(
            f"High rule certainty ({original_val} < 0); replacement median derived from {nn_count} valid non-negative entries."
        ),
        requires_manual_review=True,
        explanation_source="Python Rules",
    )


def build_invalid_value_evidence(finding: Dict[str, Any]) -> CorrectionEvidence:
    """Build structured CorrectionEvidence from an Invalid Value Agent finding."""
    v_cat = finding["validation_category"]
    col_name = finding["column_name"]
    row_num = finding["row_number"]
    orig = finding["original_value"]
    expected = finding["expected_constraint"]
    rule = finding["validation_rule"]
    reason = finding["reason"]
    ref_stats = dict(finding.get("reference_stats") or {})

    cat_labels = {
        "range": "Range Validation",
        "data_type": "Data Type Validation",
        "format": "Format Validation",
        "domain": "Domain Validation",
        "business_rule": "Business Rule Validation",
        "cross_column": "Cross-Column Validation",
        "reference": "Reference Lookup Validation",
    }
    det_method = f"Invalid Value Agent ({cat_labels.get(v_cat, v_cat.title())})"

    finding_cls = str(
        finding.get("finding_classification")
        or ref_stats.get("finding_classification")
        or "invalid"
    )
    ref_vals: Dict[str, Any] = {
        "column": col_name,
        "row_number": row_num,
        "finding_classification": finding_cls,
        "validation_category": v_cat,
        "expected_constraint": expected,
        "violated_value": orig,
        "validation_rule": rule,
        "suggested_candidate": finding.get("suggested_value"),
        "correction_method": ref_stats.get("correction_method") or finding.get("suggested_strategy", "manual_review"),
        "correction_basis": ref_stats.get("correction_basis") or "manual_verification_required",
        **ref_stats,
    }

    calc_parts = [f"Observed='{orig}' vs expected: {expected}"]
    if ref_stats.get("correction_method") and finding.get("suggested_value"):
        calc_parts.append(
            f"{ref_stats['correction_method']} -> {finding['suggested_value']} "
            f"(basis={ref_stats.get('correction_basis', 'statistical_estimation')})"
        )
    if ref_stats.get("non_negative_median") is not None:
        calc_parts.append(f"non-negative median={ref_stats['non_negative_median']} (n={ref_stats.get('valid_non_negative_count')})")
    elif ref_stats.get("median") is not None:
        calc_parts.append(
            f"valid median={ref_stats['median']}, mean={ref_stats.get('mean')}, "
            f"skewness={ref_stats.get('skewness')}, outliers={ref_stats.get('outlier_count')}"
        )
    elif ref_stats.get("expected_total") is not None:
        calc_parts.append(f"verified qty × unit_price = {ref_stats['expected_total']}")

    basis_label = ref_stats.get("correction_basis") or "manual_verification_required"
    conf_val = float(finding.get("confidence", 0.90))
    if basis_label == "statistical_estimation" and ref_stats.get("confidence") is not None:
        conf_val = float(ref_stats["confidence"])

    return CorrectionEvidence(
        detection_method=det_method,
        rule_applied=rule,
        reference_values=ref_vals,
        calculation="; ".join(calc_parts),
        explanation=reason,
        confidence=conf_val,
        confidence_rationale=(
            f"Deterministic {cat_labels.get(v_cat, v_cat)} check on row {row_num} ({basis_label})."
        ),
        requires_manual_review=bool(finding.get("requires_manual_review", True)),
        explanation_source="Python Rules",
        validation_category=v_cat,
        expected_constraint=expected,
        available_actions=[
            {"key": "replace_value", "label": "Replace / Edit Value"},
            {"key": "set_missing", "label": "Set to Missing (null)"},
            {"key": "remove_record", "label": "Remove Record"},
            {"key": "manual_review", "label": "Flag Manual Review"},
            {"key": "reject", "label": "Reject (Keep Original)"},
        ],
    )


def build_date_normalization_evidence(
    col_name: str,
    row_number: int,
    raw_val: str,
    iso_str: str,
    disambiguation_basis: str,
    inferred_from_peers: bool,
) -> CorrectionEvidence:
    confidence = 0.85 if inferred_from_peers else 0.96
    return CorrectionEvidence(
        detection_method="Date Parsing & Ambiguity Check",
        rule_applied="ISO 8601 Date Normalization (YYYY-MM-DD)",
        reference_values={
            "column": col_name,
            "row_number": row_number,
            "original_format_value": raw_val,
            "target_format": "YYYY-MM-DD",
            "normalized_value": iso_str,
            "disambiguation_basis": disambiguation_basis,
        },
        calculation=f"Parsed '{raw_val}' ({disambiguation_basis}) -> ISO 8601 '{iso_str}'",
        explanation=(
            f"Date '{raw_val}' in '{col_name}' (row {row_number}) was unambiguously parsed via "
            f"{disambiguation_basis.lower()} and normalized to ISO 8601 format '{iso_str}'."
        ),
        confidence=confidence,
        confidence_rationale=(
            "Inferred from unambiguous dates in the same column."
            if inferred_from_peers
            else "Unambiguous date components or named month parsed cleanly."
        ),
        requires_manual_review=inferred_from_peers,
        explanation_source="Python Rules",
    )


def build_text_standardization_evidence(
    col_name: str,
    row_number: int,
    raw_val: str,
    canonical: str,
    variant_frequencies: Dict[str, int],
    total_group_count: int,
    had_whitespace: bool,
    had_case_diff: bool,
) -> CorrectionEvidence:
    canonical_count = variant_frequencies.get(canonical, 1)
    if had_whitespace and not had_case_diff:
        transform_desc = "whitespace trimming"
        confidence = 0.95
    elif had_whitespace and had_case_diff:
        transform_desc = "whitespace trimming and capitalization standardization"
        confidence = 0.88
    else:
        transform_desc = "capitalization standardization"
        confidence = round(max(0.70, min(0.92, 0.65 + (canonical_count / max(1, total_group_count)) * 0.27)), 2)

    return CorrectionEvidence(
        detection_method="Case & Whitespace Normalization",
        rule_applied="Formatting Standardization (Non-Semantic Capitalization & Whitespace)",
        reference_values={
            "column": col_name,
            "row_number": row_number,
            "raw_value": raw_val,
            "canonical_value": canonical,
            "variant_frequencies": variant_frequencies,
            "group_occurrences": total_group_count,
            "transformation_type": transform_desc,
        },
        calculation=(
            f"Canonical '{canonical}' selected ({canonical_count} of {total_group_count} matching group occurrences)"
            if had_case_diff
            else f"Trimmed extra whitespace from '{raw_val}' -> '{canonical}'"
        ),
        explanation=(
            f"Formatting standardization only (not a semantic change): transforms '{raw_val}' in '{col_name}' "
            f"(row {row_number}) to '{canonical}' via {transform_desc}."
        ),
        confidence=confidence,
        confidence_rationale="Purely formatting transformation preserving underlying text meaning.",
        requires_manual_review=False,
        explanation_source="Python Rules",
    )


def build_duplicate_evidence(
    row_number: int,
    first_occurrence_row: Optional[int],
    total_columns: int,
    row_preview: str,
) -> CorrectionEvidence:
    return CorrectionEvidence(
        detection_method="Exact Full-Row Equality Comparison",
        rule_applied="Canonical First-Occurrence Deduplication",
        reference_values={
            "duplicate_row_number": row_number,
            "first_occurrence_row_number": first_occurrence_row,
            "matching_columns_count": total_columns,
            "row_preview": row_preview,
        },
        calculation=(
            f"Row {row_number} matches canonical Row {first_occurrence_row} across all {total_columns} column(s)"
            if first_occurrence_row
            else f"Row {row_number} is an exact duplicate across all {total_columns} column(s)"
        ),
        explanation=(
            f"Row {row_number} is identical across all {total_columns} columns to Row {first_occurrence_row}. "
            "Approving excludes this duplicate row from a separate cleaned export while keeping the original file intact."
        ),
        confidence=0.95,
        confidence_rationale="100% column-for-column match with an earlier row in the dataset.",
        requires_manual_review=True,
        explanation_source="Python Rules",
    )


def build_intelligent_duplicate_evidence(group: Dict[str, Any]) -> CorrectionEvidence:
    """Build complete explainable CorrectionEvidence for exact, key-based, fuzzy, or composite duplicate groups."""
    dup_type = group["duplicate_type"]
    row_nums = group.get("row_numbers", [])
    primary_row = group.get("primary_row")
    matching_cols = group.get("matching_columns", [])
    matching_vals = group.get("matching_values", {})
    conflicting_cols = group.get("conflicting_columns", [])
    sim_score = group.get("similarity_score", 1.0)
    rec_action = group.get("recommended_action", "manual_review")

    rule_map = {
        "exact_duplicate": "Canonical First-Occurrence Exact Deduplication",
        "key_based_duplicate": "Key-Based Duplicate & Conflict Inspection",
        "near_duplicate": "RapidFuzz Multi-Field Similarity Review (Human Approval Required)",
        "composite_key_duplicate": "Composite-Key Multi-Column Duplicate Inspection",
    }
    if conflicting_cols:
        rationale = (
            f"Grouped on {', '.join(matching_cols)}, but {len(conflicting_cols)} column(s) "
            f"({', '.join(conflicting_cols)}) have conflicting non-empty values."
        )
    elif dup_type == "near_duplicate":
        rationale = (
            f"RapidFuzz multi-field similarity is {round(float(sim_score) * 100, 1)}%; "
            f"human review prevents merging distinct entities."
        )
    else:
        rationale = "Matched across normalized key(s) with zero conflicting attribute values."

    return CorrectionEvidence(
        detection_method=group.get("detection_method", "Duplicate Detection Agent"),
        rule_applied=rule_map.get(dup_type, "Duplicate Review Policy"),
        reference_values={
            "duplicate_type": dup_type,
            "group_id": group.get("group_id"),
            "row_numbers": row_nums,
            "primary_row": primary_row,
            "redundant_rows": group.get("redundant_rows", []),
            "matching_columns": matching_cols,
            "matching_values": matching_vals,
            "similarity_score": sim_score,
            "conflicting_columns": conflicting_cols,
            "conflict_details": group.get("conflict_details", {}),
            "can_safe_merge": bool(group.get("can_safe_merge", False)),
        },
        calculation=(
            f"Group {group.get('group_id')}: rows {row_nums}, similarity={round(float(sim_score) * 100, 1)}%, "
            f"matching=[{', '.join(matching_cols)}], conflicts={conflicting_cols or 'None'}"
        ),
        explanation=group.get("reason", ""),
        confidence=group.get("confidence", 0.8),
        confidence_rationale=rationale,
        requires_manual_review=bool(group.get("requires_manual_review", True)),
        explanation_source="Python Rules",
        duplicate_type=dup_type,
        group_id=group.get("group_id"),
        row_numbers=row_nums,
        primary_row=primary_row,
        matching_columns=matching_cols,
        matching_values=matching_vals,
        similarity_score=sim_score,
        conflicting_columns=conflicting_cols,
        conflict_details=group.get("conflict_details", {}),
        recommended_action=rec_action,
        available_actions=group.get("available_actions", []),
        records=group.get("records", []),
        merged_preview=group.get("merged_preview"),
        can_safe_merge=bool(group.get("can_safe_merge", False)),
    )


def enrich_suggestions_with_gemini(
    filename: str,
    suggestions: List[Dict[str, Any]],
    missing_summary: str,
    duplicate_summary: str,
    anomaly_summary: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Optionally enrich top correction suggestions using Google Gemini API.
    Passes minimized, pre-computed Python statistics and validates output via Pydantic.
    Never crashes or invents statistics if the API key is missing, invalid, or fails.
    """
    settings = get_settings()
    api_key = (settings.GEMINI_API_KEY or "").strip()
    if not api_key:
        return suggestions, {
            "gemini_used": False,
            "gemini_status": "not_configured",
            "executive_summary": "",
            "potential_improvements": [],
            "semantic_inconsistencies": [],
        }

    if not suggestions:
        return suggestions, {
            "gemini_used": False,
            "gemini_status": "no_suggestions",
            "executive_summary": "",
            "potential_improvements": [],
            "semantic_inconsistencies": [],
        }

    try:
        from google import genai
    except Exception:
        return suggestions, {
            "gemini_used": False,
            "gemini_status": "sdk_unavailable",
            "executive_summary": "",
            "potential_improvements": [],
            "semantic_inconsistencies": [],
        }

    # Minimize and anonymize context: send only structured stats & rule metadata for top items
    top_items = suggestions[:12]
    minimized_items = []
    for i, item in enumerate(top_items):
        ev = item.get("evidence") or {}
        minimized_items.append(
            {
                "index": i,
                "category": item["issue_category"],
                "column": item["target_column"],
                "row": item["row_number"],
                "original_value": item["original_value"],
                "proposed_value": item["proposed_value"],
                "detection_method": ev.get("detection_method"),
                "rule_applied": ev.get("rule_applied"),
                "python_calculation": ev.get("calculation"),
                "requires_manual_review": ev.get("requires_manual_review", True),
            }
        )

    prompt = (
        f"You are DataGuard AI's Explainable Correction Assistant reviewing metadata for '{filename}'.\n"
        f"Agent findings:\n"
        f"- Missing Values: {missing_summary}\n"
        f"- Duplicates: {duplicate_summary}\n"
        f"- Anomalies: {anomaly_summary}\n\n"
        "STRICT RULES:\n"
        "1. Do NOT invent or recalculate any statistical numbers. Cite ONLY the exact numbers present in python_calculation.\n"
        "2. For anomalies (requires_manual_review=true), explicitly remind the user that an anomaly is not necessarily an error.\n"
        "3. Return ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "executive_summary": "2-sentence dataset quality overview",\n'
        '  "explanations": [{"index": 0, "explanation": "concise contextual explanation"}],\n'
        '  "potential_improvements": ["short recommendation"],\n'
        '  "semantic_inconsistencies": ["short note if any semantic pattern is suspected, else empty"]\n'
        "}\n\n"
        f"Structured items: {json.dumps(minimized_items)}"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=settings.GEMINI_MODEL or "gemini-2.5-flash",
            contents=prompt,
        )
        raw_text = (response.text or "").strip()
        if raw_text.startswith("```"):
            raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.DOTALL).strip()

        validated = GeminiEnrichmentResponse.model_validate_json(raw_text)

        for item in validated.explanations:
            if 0 <= item.index < len(top_items):
                suggestions[item.index]["explanation"] = item.explanation.strip()
                suggestions[item.index]["ai_generated"] = True
                suggestions[item.index]["explanation_source"] = "Gemini AI"
                if isinstance(suggestions[item.index].get("evidence"), dict):
                    suggestions[item.index]["evidence"]["explanation"] = item.explanation.strip()
                    suggestions[item.index]["evidence"]["explanation_source"] = "Gemini AI"

        return suggestions, {
            "gemini_used": True,
            "gemini_status": "active",
            "executive_summary": validated.executive_summary.strip(),
            "potential_improvements": validated.potential_improvements[:5],
            "semantic_inconsistencies": validated.semantic_inconsistencies[:5],
        }
    except Exception:
        # Graceful deterministic fallback on API failure, quota exhaustion, or invalid output
        return suggestions, {
            "gemini_used": False,
            "gemini_status": "fallback_on_error",
            "executive_summary": "",
            "potential_improvements": [],
            "semantic_inconsistencies": [],
        }
