"""
Adaptive Anomaly Detection Agent.

Automatically profiles every dataset column, filters ineligible types
(identifiers, contacts, categorical, boolean, constant, imputed-only, sparse),
computes rich statistical profiles (mean, median, std, variance, skewness,
kurtosis, Q1, Q3, IQR, MAD, min, max, valid count, missing %, unique count),
and deterministically selects appropriate detection algorithms per column:
  - Standard Z-Score (approximately symmetric distributions)
  - Modified Z-Score / IQR (skewed, heavy-tailed, multimodal, or small samples)
  - Multivariate Isolation Forest (strictly when >= 2 eligible numerical features
    have sufficient genuine non-imputed observations)

Aggregates overlapping detections for the same (row, column) observation cleanly
without creating duplicate correction suggestions or auto-replacing extremes.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from app.agents.column_classifier import classify_all_columns, is_missing_mask, is_structured_identifier_value
from app.core.config import get_settings

_NON_DOMAIN_CATEGORICAL_HINT = re.compile(
    r"(^|_)(name|first_name|last_name|full_name|employee_name|customer_name|user_name|username|title|description|comment|comments|note|notes|address|street|url|link|path)($|_)",
    re.IGNORECASE,
)
_CAT_JUNK_TOKENS = frozenset(
    {"?", "??", "???", "unknown", "unk", "invalid", "err", "error", "tbd", "xxx", "---", "...", "placeholder", "#n/a", "#value!", "#ref!"}
)
_CAT_SYMBOL_JUNK_RE = re.compile(r"^[\?\!\*\#\-\._~]+$")

DEFAULT_THRESHOLDS: Dict[str, Any] = {
    "symmetric_skew_max": 0.5,
    "strong_skew_min": 1.0,
    "heavy_tail_kurtosis_min": 2.0,
    "z_score_threshold": 3.0,
    "modified_z_threshold": 3.5,
    "iqr_multiplier": 1.5,
    "min_sample_size": 5,
    "small_sample_max": 12,
}


def _clean_num(val: Any) -> Any:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    if not np.isfinite(f):
        return None
    return int(f) if f.is_integer() else round(f, 4)


def _parse_contamination(raw_value: Any) -> Any:
    if isinstance(raw_value, (int, float)):
        val = float(raw_value)
        return val if 0.0 < val <= 0.5 else "auto"
    raw_str = str(raw_value or "auto").strip().lower()
    if raw_str == "auto":
        return "auto"
    try:
        val = float(raw_str)
        return val if 0.0 < val <= 0.5 else "auto"
    except ValueError:
        return "auto"


def _check_multimodality(series: pd.Series) -> Tuple[bool, Optional[float]]:
    """
    Heuristic multimodality check combining Sarle's bimodality coefficient (BC > 0.555)
    with a deterministic coarse histogram valley check for n >= 12.
    """
    n = int(len(series))
    if n < 12 or series.nunique() < 6:
        return False, None

    skew = float(series.skew())
    kurt = float(series.kurt())  # excess kurtosis
    denom = kurt + (3.0 * ((n - 1) ** 2)) / max(1, (n - 2) * (n - 3))
    bc = ((skew ** 2) + 1.0) / denom if denom > 1e-9 else 0.0
    bc = round(float(bc), 4)

    if bc <= 0.555:
        return False, bc

    # Histogram density valley check across 6 bins
    vals = series.to_numpy(dtype=float)
    hist, _ = np.histogram(vals, bins=6)
    peaks = sum(
        1
        for i in range(1, len(hist) - 1)
        if hist[i] > hist[i - 1] and hist[i] > hist[i + 1] and hist[i] >= 2
    )
    edge_left = hist[0] > hist[1] and hist[0] >= 2
    edge_right = hist[-1] > hist[-2] and hist[-1] >= 2
    total_modes = peaks + int(edge_left) + int(edge_right)
    return (total_modes >= 2 and bc > 0.62), bc


def _compute_full_statistical_profile(
    col_name: str,
    full_series: pd.Series,
    genuine_series: pd.Series,
    total_rows: int,
    missing_count: int,
    non_numeric_count: int,
    excluded_imputed_count: int,
    is_mixed_type: bool,
) -> Dict[str, Any]:
    """Calculate complete univariate statistics strictly on genuine non-imputed values."""
    valid_count = int(len(genuine_series))
    mean_v = float(genuine_series.mean())
    median_v = float(genuine_series.median())
    std_v = float(genuine_series.std(ddof=1)) if valid_count > 1 else 0.0
    var_v = float(genuine_series.var(ddof=1)) if valid_count > 1 else 0.0
    skew_v = float(genuine_series.skew()) if valid_count >= 3 and std_v > 0 else 0.0
    kurt_v = float(genuine_series.kurt()) if valid_count >= 4 and std_v > 0 else 0.0
    if pd.isna(skew_v) or not np.isfinite(skew_v):
        skew_v = 0.0
    if pd.isna(kurt_v) or not np.isfinite(kurt_v):
        kurt_v = 0.0

    q1_v = float(genuine_series.quantile(0.25))
    q3_v = float(genuine_series.quantile(0.75))
    iqr_v = float(q3_v - q1_v)
    mad_v = float((genuine_series - median_v).abs().median())
    min_v = float(genuine_series.min())
    max_v = float(genuine_series.max())
    is_multimodal, bimodality_coeff = _check_multimodality(genuine_series)

    return {
        "column": col_name,
        "valid_count": valid_count,
        "missing_count": missing_count,
        "missing_percentage": round((missing_count / max(1, total_rows)) * 100.0, 2),
        "unique_count": int(genuine_series.nunique()),
        "mean": _clean_num(mean_v),
        "median": _clean_num(median_v),
        "std": _clean_num(std_v),
        "variance": _clean_num(var_v),
        "skewness": _clean_num(skew_v),
        "kurtosis": _clean_num(kurt_v),
        "q1": _clean_num(q1_v),
        "q3": _clean_num(q3_v),
        "iqr": _clean_num(iqr_v),
        "mad": _clean_num(mad_v),
        "min": _clean_num(min_v),
        "max": _clean_num(max_v),
        "is_multimodal": is_multimodal,
        "bimodality_coefficient": bimodality_coeff,
        "is_mixed_type": is_mixed_type,
        "non_numeric_excluded_count": non_numeric_count,
        "excluded_imputed_count": excluded_imputed_count,
    }


def _select_adaptive_method(
    profile: Dict[str, Any],
    thresholds: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Deterministically select univariate statistical method and classify distribution shape.
    """
    n = int(profile["valid_count"])
    skew = float(profile.get("skewness") or 0.0)
    kurt = float(profile.get("kurtosis") or 0.0)
    mad = float(profile.get("mad") or 0.0)
    iqr = float(profile.get("iqr") or 0.0)
    is_multimodal = bool(profile.get("is_multimodal", False))

    sym_max = float(thresholds["symmetric_skew_max"])
    strong_min = float(thresholds["strong_skew_min"])
    kurt_min = float(thresholds["heavy_tail_kurtosis_min"])
    small_max = int(thresholds["small_sample_max"])

    is_small = n <= small_max
    abs_skew = abs(skew)

    if is_multimodal:
        dist_type = "Multimodal"
        method = "IQR" if iqr > 0 else "Modified Z-Score"
        reason = (
            f"Bimodality/multimodal peaks detected (BC={profile.get('bimodality_coefficient')}). "
            f"Standard Z-score can distort across distinct clusters, so robust {method} is selected."
        )
    elif abs_skew > strong_min:
        dist_type = "Right-Skewed" if skew > 0 else "Left-Skewed"
        method = "Modified Z-Score" if mad > 0 else "IQR"
        reason = (
            f"Distribution is strongly {dist_type.lower()} (|skewness|={round(abs_skew, 2)} > {strong_min}). "
            f"{method} avoids mean/std distortion from tail extremes."
        )
    elif kurt > kurt_min:
        dist_type = "Heavy-Tailed"
        method = "Modified Z-Score" if mad > 0 else "IQR"
        reason = (
            f"Excess kurtosis ({round(kurt, 2)} > {kurt_min}) indicates heavy tails; "
            f"robust {method} prevents outlier masking."
        )
    elif sym_max < abs_skew <= strong_min:
        dist_type = "Moderately Right-Skewed" if skew > 0 else "Moderately Left-Skewed"
        method = "IQR" if iqr > 0 else "Modified Z-Score"
        reason = (
            f"Moderate asymmetry (|skewness|={round(abs_skew, 2)} in ({sym_max}, {strong_min}]); "
            f"non-parametric {method} is selected over Standard Z-Score."
        )
    elif is_small:
        dist_type = "Approximately Symmetric (Small Sample)"
        method = "Modified Z-Score" if mad > 0 else "IQR"
        reason = (
            f"Small genuine sample size (n={n} <= {small_max}) reduces Standard Z-Score stability; "
            f"robust {method} selected with low statistical confidence advisory."
        )
    else:
        dist_type = "Approximately Symmetric"
        method = "Standard Z-Score"
        reason = (
            f"Distribution is approximately symmetric (|skewness|={round(abs_skew, 2)} <= {sym_max}, "
            f"kurtosis={round(kurt, 2)} <= {kurt_min}, n={n}); Standard Z-Score (|z| > {thresholds['z_score_threshold']}) applies cleanly."
        )

    if is_small and not reason.endswith("advisory."):
        reason += f" Note: small sample size (n={n}) lowers statistical confidence."

    return {
        "distribution_type": dist_type,
        "selected_method": method,
        "selection_reason": reason,
        "low_statistical_confidence": is_small,
    }


def _evaluate_univariate_detectors(
    series: pd.Series,
    profile: Dict[str, Any],
    thresholds: Dict[str, Any],
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """
    Evaluate Standard Z-Score, Modified Z-Score (MAD), and IQR fences independently
    using genuine reference statistics, returning row_num -> metric dict per method.
    """
    z_thresh = float(thresholds["z_score_threshold"])
    mod_z_thresh = float(thresholds["modified_z_threshold"])
    iqr_mult = float(thresholds["iqr_multiplier"])

    mean_v = float(profile["mean"] or 0.0)
    std_v = float(profile["std"] or 0.0)
    median_v = float(profile["median"] or 0.0)
    mad_v = float(profile["mad"] or 0.0)
    q1_v = float(profile["q1"] or 0.0)
    q3_v = float(profile["q3"] or 0.0)
    iqr_v = float(profile["iqr"] or 0.0)

    low_fence = q1_v - iqr_mult * iqr_v
    high_fence = q3_v + iqr_mult * iqr_v

    results: Dict[str, Dict[int, Dict[str, Any]]] = {
        "Standard Z-Score": {},
        "Modified Z-Score": {},
        "IQR": {},
    }

    for idx, val in series.items():
        if pd.isna(val) or not np.isfinite(float(val)):
            continue
        f_val = float(val)
        row_num = int(idx) + 1

        if std_v > 0:
            z_val = (f_val - mean_v) / std_v
            if abs(z_val) > z_thresh:
                results["Standard Z-Score"][row_num] = {
                    "score": round(abs(z_val), 3),
                    "signed_z": round(z_val, 3),
                    "bounds": f"|z|={round(abs(z_val), 2)} > {z_thresh} (mean={profile['mean']}, std={profile['std']})",
                }

        if mad_v > 0:
            mod_z = 0.6745 * (f_val - median_v) / mad_v
            if abs(mod_z) > mod_z_thresh:
                results["Modified Z-Score"][row_num] = {
                    "score": round(abs(mod_z), 3),
                    "signed_z": round(mod_z, 3),
                    "bounds": f"|mod_z|={round(abs(mod_z), 2)} > {mod_z_thresh} (median={profile['median']}, MAD={profile['mad']})",
                }

        if iqr_v > 0 and (f_val < low_fence or f_val > high_fence):
            dist = (low_fence - f_val) if f_val < low_fence else (f_val - high_fence)
            results["IQR"][row_num] = {
                "score": round(dist / max(1e-9, iqr_v), 3),
                "bounds": f"value={_clean_num(f_val)} outside [{_clean_num(low_fence)}, {_clean_num(high_fence)}] ({iqr_mult}x IQR)",
            }

    return results


def _classify_anomaly_severity(robust_z: float, decision_score: Optional[float] = None) -> str:
    if robust_z >= 4.5 or (decision_score is not None and decision_score <= -0.18):
        return "High"
    if robust_z >= 2.8 or (decision_score is not None and decision_score <= -0.08):
        return "Medium"
    return "Low"


def _extract_invalid_cells(
    invalid_report: Optional[Dict[str, Any]],
) -> Tuple[Set[Tuple[int, str]], Dict[str, Set[int]]]:
    cells: Set[Tuple[int, str]] = set()
    by_col: Dict[str, Set[int]] = {}
    for item in (invalid_report or {}).get("invalid_findings", []) or []:
        col = item.get("column_name")
        row_num = item.get("row_number")
        if col is None or row_num is None:
            continue
        try:
            r_int = int(row_num)
        except (TypeError, ValueError):
            continue
        c_str = str(col)
        cells.add((r_int, c_str))
        by_col.setdefault(c_str, set()).add(r_int)
    return cells, by_col


def run_anomaly_agent(
    df: pd.DataFrame,
    contamination: Optional[Any] = None,
    parent_anomaly_keys: Optional[List[Dict[str, Any]]] = None,
    corrected_cells_history: Optional[List[Dict[str, Any]]] = None,
    thresholds: Optional[Dict[str, Any]] = None,
    invalid_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Adaptive Anomaly Detection Agent:
    Profiles every column, enforces semantic/spread eligibility, selects tailored
    statistical methods per distribution, runs multivariate Isolation Forest strictly
    when >= 2 meaningful numerical features have sufficient genuine data, and aggregates
    evidence across methods without producing duplicate suggestions.
    """
    settings = get_settings()
    eff_thresholds: Dict[str, Any] = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    eff_contamination = _parse_contamination(
        contamination if contamination is not None else settings.ANOMALY_CONTAMINATION
    )
    n_estimators = int(settings.ANOMALY_N_ESTIMATORS)
    random_state = int(settings.ANOMALY_RANDOM_STATE)
    min_robust_z = float(settings.ANOMALY_MIN_ROBUST_Z)
    min_sample_size = int(eff_thresholds["min_sample_size"])

    work_df = df.reset_index(drop=True)
    total_rows = int(len(work_df))
    col_classifications = classify_all_columns(work_df)

    # Track previously imputed cells so imputed values are never treated as genuine reference data
    imputed_rows_by_col: Dict[str, Set[int]] = {}
    for entry in corrected_cells_history or []:
        if entry.get("action_type") == "impute_value" and entry.get("column") and entry.get("row_number"):
            imputed_rows_by_col.setdefault(str(entry["column"]), set()).add(int(entry["row_number"]))

    # Exclude confirmed rule/type/domain invalid cells so they do not skew reference stats
    # or produce duplicate statistical anomaly findings for the same cell.
    invalid_cells_set, invalid_rows_by_col = _extract_invalid_cells(invalid_report)

    eligible_cols: List[str] = []
    categorical_eligible_cols: List[str] = []
    categorical_profiles: Dict[str, Dict[str, Any]] = {}
    categorical_rows_map: Dict[str, List[Tuple[int, str]]] = {}
    excluded_columns: List[Dict[str, Any]] = []
    column_profiles: Dict[str, Dict[str, Any]] = {}
    column_distributions: Dict[str, Dict[str, Any]] = {}
    genuine_series_map: Dict[str, pd.Series] = {}

    for col in work_df.columns:
        col_name = str(col)
        cls = col_classifications[col_name]
        sem_type = cls["semantic_type"]

        # 1. Semantic type & low-confidence ambiguity exclusion
        if sem_type != "Numerical":
            if (
                sem_type == "Categorical"
                and not (cls.get("is_ambiguous") and float(cls.get("confidence", 1.0)) < 0.70)
                and not _NON_DOMAIN_CATEGORICAL_HINT.search(col_name)
            ):
                raw_cat_s = work_df[col]
                cat_miss = is_missing_mask(raw_cat_s)
                cat_rows: List[Tuple[int, str]] = []
                for idx in range(len(work_df)):
                    if cat_miss.iloc[idx]:
                        continue
                    r_num = idx + 1
                    if (r_num, col_name) in invalid_cells_set:
                        continue
                    s_val = str(raw_cat_s.iloc[idx]).strip()
                    if (
                        not s_val
                        or s_val.lower() in _CAT_JUNK_TOKENS
                        or _CAT_SYMBOL_JUNK_RE.match(s_val)
                        or is_structured_identifier_value(s_val)
                    ):
                        continue
                    cat_rows.append((r_num, s_val))
                n_cat = len(cat_rows)
                if n_cat >= 25:
                    cat_counts = Counter(v for _, v in cat_rows)
                    core_cats = sorted(v for v, c in cat_counts.items() if c >= max(3, int(0.03 * n_cat)))
                    core_cov = sum(cat_counts[v] for v in core_cats) / max(1, n_cat)
                    if 2 <= len(core_cats) <= 12 and core_cov >= 0.96:
                        top_mode = max(core_cats, key=lambda c: cat_counts[c])
                        mode_share = cat_counts[top_mode] / max(1, sum(cat_counts[c] for c in core_cats))
                        categorical_eligible_cols.append(col_name)
                        categorical_rows_map[col_name] = cat_rows
                        categorical_profiles[col_name] = {
                            "column": col_name,
                            "semantic_type": "Categorical",
                            "valid_count": n_cat,
                            "unique_count": len(cat_counts),
                            "core_categories": core_cats,
                            "core_coverage_pct": round(core_cov * 100.0, 2),
                            "top_category": top_mode,
                            "top_category_share": round(mode_share, 3),
                            "selected_method": "Frequency Rarity",
                            "distribution_type": f"Categorical ({len(core_cats)} dominant core levels, {round(core_cov * 100.0, 1)}% coverage)",
                        }
                        continue
            excluded_columns.append(
                {
                    "column": col_name,
                    "semantic_type": sem_type,
                    "classification_confidence": cls.get("confidence", 0.9),
                    "reason": cls.get("classification_reason") or f"{sem_type} column excluded from numerical outlier analysis.",
                }
            )
            continue

        if cls.get("is_ambiguous") and float(cls.get("confidence", 1.0)) < 0.70:
            excluded_columns.append(
                {
                    "column": col_name,
                    "semantic_type": sem_type,
                    "classification_confidence": cls.get("confidence"),
                    "is_ambiguous": True,
                    "reason": (
                        cls.get("ambiguity_reason")
                        or f"Ambiguous low-confidence column '{col_name}' excluded from automated numerical anomaly detection."
                    ),
                }
            )
            continue

        raw_series = work_df[col]
        miss_mask = is_missing_mask(raw_series)
        missing_count = int(miss_mask.sum())
        cleaned_str = raw_series[~miss_mask].astype(str).str.strip().str.replace(",", "", regex=False)
        parsed = pd.to_numeric(cleaned_str, errors="coerce")
        valid_num = parsed[parsed.notna() & np.isfinite(parsed)].astype(float)
        non_numeric_count = int(len(cleaned_str) - len(valid_num))
        is_mixed = non_numeric_count > 0 or bool(cls.get("is_mixed_type", False))

        imputed_row_set = imputed_rows_by_col.get(col_name, set())
        invalid_row_set = invalid_rows_by_col.get(col_name, set())
        excluded_imp_idx = {r - 1 for r in imputed_row_set}
        excluded_inv_idx = {r - 1 for r in invalid_row_set}
        excluded_ref_idx = excluded_imp_idx | excluded_inv_idx
        genuine = valid_num[~valid_num.index.isin(excluded_ref_idx)] if excluded_ref_idx else valid_num
        if len(genuine) < min_sample_size and excluded_inv_idx:
            genuine_imp_only = valid_num[~valid_num.index.isin(excluded_imp_idx)] if excluded_imp_idx else valid_num
            if len(genuine_imp_only) >= min_sample_size:
                genuine = genuine_imp_only
        excluded_imputed_count = int(len(valid_num[valid_num.index.isin(excluded_imp_idx)])) if excluded_imp_idx else 0

        # 2. Constant / insufficient observation checks
        if len(genuine) < min_sample_size:
            excluded_columns.append(
                {
                    "column": col_name,
                    "semantic_type": sem_type,
                    "reason": (
                        f"Insufficient genuine non-imputed observations ({len(genuine)} < {min_sample_size})"
                        + (f"; {excluded_imputed_count} imputed value(s) excluded." if excluded_imputed_count else ".")
                    ),
                }
            )
            continue

        if genuine.nunique() <= 1:
            excluded_columns.append(
                {
                    "column": col_name,
                    "semantic_type": sem_type,
                    "reason": f"Constant column skipped (unique_count={genuine.nunique()}, zero variance).",
                }
            )
            continue

        profile = _compute_full_statistical_profile(
            col_name=col_name,
            full_series=raw_series,
            genuine_series=genuine,
            total_rows=total_rows,
            missing_count=missing_count,
            non_numeric_count=non_numeric_count,
            excluded_imputed_count=excluded_imputed_count,
            is_mixed_type=is_mixed,
        )
        sel = _select_adaptive_method(profile, eff_thresholds)
        profile.update(sel)

        eligible_cols.append(col_name)
        genuine_series_map[col_name] = genuine
        column_profiles[col_name] = profile
        column_distributions[col_name] = {
            "valid_count": profile["valid_count"],
            "median": profile["median"],
            "mean": profile["mean"],
            "std": profile["std"],
            "variance": profile["variance"],
            "skewness": profile["skewness"],
            "kurtosis": profile["kurtosis"],
            "iqr": profile["iqr"],
            "mad": profile["mad"],
            "q1": profile["q1"],
            "q3": profile["q3"],
            "min": profile["min"],
            "max": profile["max"],
        }

    max_samples = min(10000, max(1, total_rows))
    multivariate_eligible = len(eligible_cols) >= 2 and total_rows >= min_sample_size
    model_config: Dict[str, Any] = {
        "algorithm": "Adaptive Univariate + IsolationForest" if multivariate_eligible else "Adaptive Univariate Statistical Profiling",
        "multivariate_enabled": multivariate_eligible,
        "multivariate_skip_reason": (
            None
            if multivariate_eligible
            else f"Isolation Forest requires >= 2 eligible numerical features (found {len(eligible_cols)})."
        ),
        "imputer": "SimpleImputer(strategy='median') on genuine observations",
        "scaler": "StandardScaler()",
        "contamination": eff_contamination,
        "n_estimators": n_estimators,
        "max_samples": max_samples,
        "random_state": random_state,
        "min_robust_z_threshold": min_robust_z,
        "thresholds": eff_thresholds,
    }

    if total_rows < min_sample_size or (not eligible_cols and not categorical_eligible_cols):
        return {
            "analyzed_columns": eligible_cols,
            "categorical_analyzed_columns": categorical_eligible_cols,
            "categorical_profiles": categorical_profiles,
            "excluded_columns": excluded_columns,
            "column_profiles": column_profiles,
            "column_distributions": column_distributions,
            "anomaly_count": 0,
            "affected_rows": [],
            "affected_row_count": 0,
            "anomalies": [],
            "newly_discovered_anomalies": [],
            "column_anomaly_counts": {},
            "findings_by_method": {},
            "model_config": model_config,
            "findings": [],
            "summary": (
                f"Skipped anomaly detection: insufficient eligible numerical or frequency-analyzable columns "
                f"(requires >= {min_sample_size} genuine observations)."
            ),
        }

    parent_key_set = {
        (str(item.get("column_name")), str(item.get("observed_value")))
        for item in (parent_anomaly_keys or [])
    }

    # Unified observation registry keyed by (row_number, column_name) to prevent duplicates
    obs_registry: Dict[Tuple[int, str], Dict[str, Any]] = {}

    # STEP 1: Adaptive Univariate Detection per eligible numerical column
    for col_name in eligible_cols:
        profile = column_profiles[col_name]
        g_series = genuine_series_map[col_name]
        method_results = _evaluate_univariate_detectors(g_series, profile, eff_thresholds)
        primary_method = profile["selected_method"]

        flagged_rows = method_results.get(primary_method, {})
        for row_num, det_info in flagged_rows.items():
            if (int(row_num), col_name) in invalid_cells_set:
                continue
            raw_val = float(g_series.loc[row_num - 1])
            observed_val = _clean_num(raw_val)
            other_methods = [
                m
                for m, m_rows in method_results.items()
                if m != primary_method and row_num in m_rows
            ]
            mad_v = float(profile["mad"] or 0.0)
            med_v = float(profile["median"] or 0.0)
            robust_z = (
                abs(0.6745 * (raw_val - med_v) / mad_v)
                if mad_v > 0
                else abs(float(det_info.get("score", 0.0)))
            )
            severity = _classify_anomaly_severity(robust_z)
            is_new = bool(
                parent_anomaly_keys is not None and (col_name, str(observed_val)) not in parent_key_set
            )

            obs_registry[(row_num, col_name)] = {
                "row_number": row_num,
                "column_name": col_name,
                "suspicious_value": observed_val,
                "selected_method": primary_method,
                "distribution_type": profile["distribution_type"],
                "method_selection_reason": profile["selection_reason"],
                "other_methods_flagged": other_methods,
                "applicable_bounds": det_info["bounds"],
                "anomaly_score": round(float(det_info["score"]), 4),
                "robust_z_score": round(float(robust_z), 2),
                "severity": severity,
                "low_statistical_confidence": profile["low_statistical_confidence"],
                "newly_discovered": is_new,
                "category": "Statistical anomaly",
            }

    # STEP 2: Multivariate Isolation Forest (ONLY when >= 2 eligible numerical features)
    if multivariate_eligible:
        # Build numeric matrix using genuine non-imputed values for reference fitting
        all_num_frame = pd.DataFrame(index=work_df.index)
        genuine_fit_mask = pd.Series(True, index=work_df.index)
        for col_name in eligible_cols:
            parsed_all = pd.to_numeric(
                work_df[col_name].astype(str).str.strip().str.replace(",", "", regex=False),
                errors="coerce",
            )
            all_num_frame[col_name] = parsed_all
            excl_rows = imputed_rows_by_col.get(col_name, set()) | invalid_rows_by_col.get(col_name, set())
            if excl_rows:
                fit_idx_excl = {r - 1 for r in excl_rows}
                genuine_fit_mask = genuine_fit_mask & ~work_df.index.isin(fit_idx_excl)

        fit_frame = all_num_frame[genuine_fit_mask]
        if len(fit_frame) < min_sample_size:
            fit_frame = all_num_frame

        # Mask confirmed invalid cells before IF scoring so one rule-violating value
        # (e.g. negative salary) does not distort IF distance and implicate neighbor columns.
        score_num_frame = all_num_frame.copy()
        for r_inv, c_inv in invalid_cells_set:
            if c_inv in score_num_frame.columns and 1 <= r_inv <= len(score_num_frame):
                score_num_frame.iloc[r_inv - 1, score_num_frame.columns.get_loc(c_inv)] = np.nan

        imputer = SimpleImputer(strategy="median")
        fit_imputed = imputer.fit_transform(fit_frame)
        scaler = StandardScaler()
        fit_scaled = scaler.fit_transform(fit_imputed)

        score_imputed = imputer.transform(score_num_frame)
        score_scaled = scaler.transform(score_imputed)

        model = IsolationForest(
            contamination=eff_contamination,
            n_estimators=n_estimators,
            max_samples=min(max_samples, len(fit_frame)),
            random_state=random_state,
        )
        model.fit(fit_scaled)
        predictions = model.predict(score_scaled)
        decision_scores = model.decision_function(score_scaled)

        # Robust z computed strictly from genuine profiles
        anomalous_indices = np.where(predictions == -1)[0].tolist()
        anomalous_indices.sort(key=lambda idx: float(decision_scores[idx]))

        for idx in anomalous_indices[:100]:
            row_num = int(idx) + 1
            d_score = round(float(decision_scores[idx]), 4)

            non_null_genuine_cols = [
                c
                for c in eligible_cols
                if pd.notna(all_num_frame.iloc[idx][c])
                and row_num not in imputed_rows_by_col.get(c, set())
                and (row_num, c) not in invalid_cells_set
            ]
            if not non_null_genuine_cols:
                continue

            col_z_map: Dict[str, float] = {}
            for c in non_null_genuine_cols:
                p = column_profiles[c]
                v = float(all_num_frame.iloc[idx][c])
                mad_v = float(p["mad"] or 0.0)
                med_v = float(p["median"] or 0.0)
                std_v = float(p["std"] or 0.0)
                mean_v = float(p["mean"] or 0.0)
                if mad_v > 0:
                    col_z_map[c] = abs(0.6745 * (v - med_v) / mad_v)
                elif std_v > 0:
                    col_z_map[c] = abs((v - mean_v) / std_v)
                else:
                    col_z_map[c] = 0.0

            top_col = max(non_null_genuine_cols, key=lambda c: col_z_map[c])
            top_z = col_z_map[top_col]

            if top_z < min_robust_z and d_score > -0.08:
                continue

            key = (row_num, top_col)
            if key in obs_registry:
                # Aggregate Isolation Forest as an independent corroborating detector (NO duplicate!)
                existing = obs_registry[key]
                if "Isolation Forest" not in existing["other_methods_flagged"]:
                    existing["other_methods_flagged"].append("Isolation Forest")
                existing["isolation_forest_score"] = d_score
                continue

            raw_val = float(all_num_frame.iloc[idx][top_col])
            observed_val = _clean_num(raw_val)
            p_top = column_profiles[top_col]
            severity = _classify_anomaly_severity(top_z, d_score)
            is_new = bool(
                parent_anomaly_keys is not None and (top_col, str(observed_val)) not in parent_key_set
            )

            obs_registry[key] = {
                "row_number": row_num,
                "column_name": top_col,
                "suspicious_value": observed_val,
                "selected_method": "Isolation Forest",
                "distribution_type": f"Multivariate ({len(eligible_cols)} features) / {p_top['distribution_type']}",
                "method_selection_reason": (
                    f"Selected Isolation Forest across {len(eligible_cols)} eligible numerical features "
                    f"to detect multivariate outliers missed by single-column bounds."
                ),
                "other_methods_flagged": [],
                "applicable_bounds": f"Isolation Forest decision_score={d_score} (contamination={eff_contamination})",
                "anomaly_score": d_score,
                "isolation_forest_score": d_score,
                "robust_z_score": round(float(top_z), 2),
                "severity": severity,
                "low_statistical_confidence": p_top["low_statistical_confidence"],
                "newly_discovered": is_new,
                "category": "Statistical anomaly",
            }

    # STEP 3: Frequency-Based Rarity for Eligible Dominated Categorical Columns
    for col_name in categorical_eligible_cols:
        cat_rows = categorical_rows_map[col_name]
        c_prof = categorical_profiles[col_name]
        n_cat = int(c_prof["valid_count"])
        core_set = set(c_prof["core_categories"])
        core_cov = float(c_prof["core_coverage_pct"])
        top_cat = c_prof["top_category"]
        mode_share = float(c_prof["top_category_share"])
        cat_counts = Counter(v for _, v in cat_rows)
        max_core_freq = max((cat_counts[c] for c in core_set), default=1)
        core_lower_alpha = {re.sub(r"[^a-z0-9]", "", c.lower()) for c in core_set}
        rare_cap = min(2, max(1, int(0.025 * n_cat)))

        for row_num, raw_s in cat_rows:
            if raw_s in core_set:
                continue
            v_freq = int(cat_counts[raw_s])
            share = v_freq / max(1, n_cat)
            if v_freq > rare_cap or share > 0.025:
                continue
            # Punctuation/case-noise around core labels belongs to validity/formatting checks, not rarity
            stripped_alpha = re.sub(r"[^a-z0-9]", "", raw_s.lower())
            if stripped_alpha and stripped_alpha in core_lower_alpha:
                continue
            key = (row_num, col_name)
            if key in obs_registry or key in invalid_cells_set:
                continue
            rarity_score = round(1.0 - share, 4)
            log_ratio = round(math.log1p(max_core_freq / max(1, v_freq)), 2)
            severity = "Medium" if (v_freq == 1 and core_cov >= 98.0) else "Low"
            is_new = bool(parent_anomaly_keys is not None and (col_name, str(raw_s)) not in parent_key_set)
            obs_registry[key] = {
                "row_number": row_num,
                "column_name": col_name,
                "suspicious_value": raw_s,
                "selected_method": "Frequency Rarity",
                "distribution_type": c_prof["distribution_type"],
                "method_selection_reason": (
                    f"Frequency-based categorical rarity detected '{raw_s}' occurring {v_freq}/{n_cat} "
                    f"time(s) ({round(share * 100.0, 2)}%) while core categories {c_prof['core_categories']} account for {core_cov}%."
                ),
                "other_methods_flagged": [],
                "applicable_bounds": f"count={v_freq}/{n_cat} ({round(share * 100.0, 2)}%); core coverage={core_cov}%",
                "anomaly_score": rarity_score,
                "robust_z_score": log_ratio,
                "severity": severity,
                "low_statistical_confidence": n_cat < 40,
                "newly_discovered": is_new,
                "category": "Statistical anomaly",
                "optional_statistical_estimate": top_cat if mode_share >= 0.55 else None,
                "optional_estimate_share": round(mode_share, 3) if mode_share >= 0.55 else None,
                "core_categories": c_prof["core_categories"],
            }

    anomalies = sorted(obs_registry.values(), key=lambda item: (item["row_number"], item["column_name"]))[:100]
    newly_discovered = [a for a in anomalies if a["newly_discovered"]]
    findings: List[Dict[str, Any]] = []
    findings_by_method: Dict[str, List[Dict[str, Any]]] = {}
    column_anomaly_counts: Dict[str, int] = {}
    affected_rows_set: Set[int] = set()

    for rec in anomalies:
        row_num = rec["row_number"]
        col_name = rec["column_name"]
        method = rec["selected_method"]
        observed_val = rec["suspicious_value"]
        affected_rows_set.add(row_num)
        column_anomaly_counts[col_name] = column_anomaly_counts.get(col_name, 0) + 1
        findings_by_method.setdefault(method, []).append(rec)

        other_str = (
            f" Also flagged independently by: {', '.join(rec['other_methods_flagged'])}."
            if rec["other_methods_flagged"]
            else ""
        )
        findings.append(
            {
                "agent_name": "anomaly",
                "issue_type": "statistical_anomaly",
                "severity": rec["severity"],
                "column_name": col_name,
                "row_number": row_num,
                "affected_count": 1,
                "affected_percentage": round((1 / max(1, total_rows)) * 100.0, 2),
                "observed_value": str(observed_val),
                "score_or_metric": float(rec["anomaly_score"]),
                "title": (
                    f"[Newly Discovered] Statistical outlier in '{col_name}' at row {row_num} ({method})"
                    if rec["newly_discovered"]
                    else f"Statistical outlier in '{col_name}' at row {row_num} ({method})"
                ),
                "description": (
                    f"{method} flagged '{col_name}' = {observed_val} at row {row_num} "
                    f"[{rec['applicable_bounds']}]. {rec['method_selection_reason']}{other_str} "
                    "Statistical extremity alone does not prove an error; manual verification is required."
                ),
                "recommendation": (
                    f"Manually verify whether {observed_val} in '{col_name}' (row {row_num}) is a legitimate "
                    "extreme value. Original values are preserved."
                ),
                "details": {**rec, "model_config": model_config},
            }
        )

    total_flagged = len(anomalies)
    return {
        "analyzed_columns": eligible_cols,
        "categorical_analyzed_columns": categorical_eligible_cols,
        "categorical_profiles": categorical_profiles,
        "excluded_columns": excluded_columns,
        "column_profiles": column_profiles,
        "column_distributions": column_distributions,
        "anomaly_count": total_flagged,
        "affected_rows": sorted(affected_rows_set),
        "affected_row_count": total_flagged,
        "anomalies": anomalies,
        "newly_discovered_anomalies": newly_discovered,
        "column_anomaly_counts": column_anomaly_counts,
        "findings_by_method": findings_by_method,
        "model_config": model_config,
        "findings": findings,
        "summary": (
            f"Profiled {len(eligible_cols)} numerical & {len(categorical_eligible_cols)} categorical column(s) "
            f"({len(excluded_columns)} excluded); flagged {total_flagged} statistical anomaly observation(s) across "
            f"{len(findings_by_method)} adaptive detection method(s) for manual verification."
            if total_flagged > 0
            else (
                f"Profiled {len(eligible_cols)} numerical & {len(categorical_eligible_cols)} categorical column(s); "
                "no statistical outliers exceeded configured thresholds."
            )
        ),
    }
