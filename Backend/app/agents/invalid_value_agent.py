"""
Intelligent Invalid Value Detection Agent.

Detects and reports invalid values using 7 structured validation layers without
mutating data or assuming unusual statistical extremes are automatically invalid:
  A. Range Validation (configurable min/max bounds per column or column family)
  B. Data Type Validation (non-numeric tokens in numeric fields, unparseable dates, invalid booleans)
  C. Format Validation (email, phone, postal code, custom regex patterns)
  D. Domain Validation (approved categorical value sets)
  E. Business Rule Validation (non-negative measures, discount caps, positive quantity toggles)
  F. Cross-Column Validation (start <= end date, joining <= termination date, total == qty * unit_price, employment age)
  G. Reference Validation (trusted lookup IDs / categories / departments)

Detection-only responsibility: passes rich invalid findings to the Data Correction Agent.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from app.agents.column_classifier import (
    classify_all_columns,
    is_missing_mask,
    is_structured_identifier_value,
)

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_POSTAL_RE = re.compile(r"^(?:\d{5}(?:-\d{4})?|\d{6})$")
_INTL_ALNUM_POSTAL_RE = re.compile(r"^(?:[A-Za-z]\d[A-Za-z][\s\-]?\d[A-Za-z]\d|[A-Za-z]{1,2}\d[A-Za-z\d]?\s?\d[A-Za-z]{2}|[A-Za-z0-9]{4,10}(?:[\s\-][A-Za-z0-9]{2,4})?)$")
_POSTAL_COL_HINT = re.compile(r"(^|_)(zip|zipcode|postal|postal_code|pincode|pin_code)($|_)", re.IGNORECASE)
_AGE_COL_HINT = re.compile(r"(^|_)(age|customer_age|user_age|employee_age)($|_)", re.IGNORECASE)
_SALARY_MONETARY_HINT = re.compile(
    r"(^|_)(salary|income|price|unit_price|cost|amount|purchase_amount|total|total_amount|revenue|spend|fee|tax|discount|qty|quantity|duration|years|fare|ticket_fare|freight|charge|charges|rate|weight|height|length|width|area|volume|distance|population|count|siblings|parents|children|spouses|sibsp|parch|seats|units|stock|inventory)($|_)",
    re.IGNORECASE,
)
_SIGNED_NUMERIC_HINT = re.compile(
    r"(^|_)(profit|loss|balance|delta|change|diff|offset|temp|temperature|latitude|longitude|lat|lon|lng|elevation|altitude|margin|growth|return|net_income|polarity|sentiment|z_score|residual|variance|skew)($|_)",
    re.IGNORECASE,
)
_PCT_COL_HINT = re.compile(r"(^|_)(pct|percent|percentage|discount_pct|commission_pct)($|_)", re.IGNORECASE)
_BOOL_TRUE_TOKENS = frozenset({"true", "yes", "y", "t", "1", "1.0", "on"})
_BOOL_FALSE_TOKENS = frozenset({"false", "no", "n", "f", "0", "0.0", "off"})
_BOOL_ALLOWED = _BOOL_TRUE_TOKENS | _BOOL_FALSE_TOKENS
_CATEGORICAL_JUNK_TOKENS = frozenset(
    {
        "?",
        "??",
        "???",
        "unknown",
        "unk",
        "invalid",
        "err",
        "error",
        "tbd",
        "xxx",
        "---",
        "...",
        "placeholder",
        "#n/a",
        "#value!",
        "#ref!",
    }
)
_SYMBOL_ONLY_JUNK_RE = re.compile(r"^[\?\!\*\#\-\._~]+$")
_NON_DOMAIN_CATEGORICAL_COL_HINT = re.compile(
    r"(^|_)(name|first_name|last_name|full_name|employee_name|customer_name|user_name|username|title|description|comment|comments|note|notes|address|street|url|link|path)($|_)",
    re.IGNORECASE,
)


def _is_numeric_or_bool_token(val: str) -> bool:
    low = val.strip().lower()
    if low in _BOOL_ALLOWED:
        return True
    try:
        float(low.replace(",", ""))
        return True
    except (TypeError, ValueError):
        return False


def _count_doubled_letters(s: str) -> int:
    low = s.lower()
    return sum(1 for i in range(len(low) - 1) if low[i].isalpha() and low[i] == low[i + 1])


def _is_doubled_letter_insertion_variant(longer: str, shorter: str) -> bool:
    """Return True if removing one adjacent repeated letter from `longer` yields `shorter`."""
    l_low = longer.lower()
    s_low = shorter.lower()
    if len(l_low) != len(s_low) + 1:
        return False
    for idx in range(len(l_low) - 1):
        if l_low[idx].isalpha() and l_low[idx] == l_low[idx + 1]:
            if l_low[:idx] + l_low[idx + 1 :] == s_low:
                return True
    return False


def _is_indexed_or_coded_pair(a: str, b: str) -> bool:
    """Prevent ordinal/coded sibling categories like 'Grade A'/'Grade B' or 'Phase 1'/'Phase 2' from being flagged."""
    a_low = a.strip().lower()
    b_low = b.strip().lower()
    if re.sub(r"\d+", "#", a_low) == re.sub(r"\d+", "#", b_low):
        return True
    toks_a = a_low.split()
    toks_b = b_low.split()
    if len(toks_a) == len(toks_b) >= 2:
        diffs = [(ta, tb) for ta, tb in zip(toks_a, toks_b) if ta != tb]
        if diffs and all(len(ta) <= 2 and len(tb) <= 2 for ta, tb in diffs):
            return True
    return False


def _build_effective_rules(user_rules: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    rules = dict(user_rules or {})
    return {
        # Dict[col_name, {"min": float|None, "max": float|None, "greater_than_zero": bool}]
        "ranges": dict(rules.get("ranges") or {}),
        # Dict[col_name, List[str]]
        "domain_rules": dict(rules.get("domain_rules") or {}),
        # Dict[col_name, regex_pattern_str]
        "format_rules": dict(rules.get("format_rules") or {}),
        # Dict[col_name, List[Any]]
        "reference_lists": dict(rules.get("reference_lists") or {}),
        "business_rules": {
            "require_positive_quantity": bool((rules.get("business_rules") or {}).get("require_positive_quantity", False)),
            "max_discount_pct": (rules.get("business_rules") or {}).get("max_discount_pct", 100.0),
            "min_employment_age": (rules.get("business_rules") or {}).get("min_employment_age"),
            "default_age_max": float((rules.get("business_rules") or {}).get("default_age_max", 150.0)),
        },
        "cross_column_rules": {
            "check_date_order": bool((rules.get("cross_column_rules") or {}).get("check_date_order", True)),
            "check_total_amount_equation": bool(
                (rules.get("cross_column_rules") or {}).get("check_total_amount_equation", True)
            ),
            "tolerance": float((rules.get("cross_column_rules") or {}).get("tolerance", 0.05)),
        },
    }


def _clean_num(val: float) -> Any:
    f = float(val)
    if float(f).is_integer():
        return int(f)
    return round(f, 4)


def _compute_numeric_correction_candidate(
    valid_series: pd.Series,
    *,
    is_discrete_code: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Choose a distribution-aware statistical candidate for numeric invalid values:
      - Discrete mode for bounded integer code columns
      - Median when skewed (|skew| > 0.75) or outliers are present
      - Mean when reasonably balanced without outliers
    All statistical estimates remain marked requires_manual_review=True.
    """
    if valid_series is None:
        return None
    clean_s = pd.to_numeric(valid_series, errors="coerce").dropna()
    clean_s = clean_s[np.isfinite(clean_s)].astype(float)
    n_valid = int(len(clean_s))
    if n_valid < 3:
        return None

    med_f = float(clean_s.median())
    mean_f = float(clean_s.mean())
    skew_raw = float(clean_s.skew()) if n_valid >= 3 else 0.0
    skew_f = 0.0 if pd.isna(skew_raw) or not np.isfinite(skew_raw) else skew_raw
    q1 = float(clean_s.quantile(0.25))
    q3 = float(clean_s.quantile(0.75))
    iqr = q3 - q1
    if iqr > 0:
        outlier_cnt = int(((clean_s < q1 - 1.5 * iqr) | (clean_s > q3 + 1.5 * iqr)).sum())
    else:
        outlier_cnt = 0

    is_int_col = bool(all(float(v).is_integer() for v in clean_s.tolist()))
    mode_series = clean_s.mode()
    mode_f = float(mode_series.iloc[0]) if not mode_series.empty else med_f

    if is_discrete_code:
        chosen = _clean_num(mode_f)
        method = "statistical_discrete_mode"
        rationale = "Valid observations form a discrete code set; mode provides an integer-safe candidate."
        conf = 0.68
    elif n_valid < 8 or abs(skew_f) > 0.75 or outlier_cnt > 0:
        chosen_raw = float(round(med_f)) if is_int_col else med_f
        chosen = _clean_num(chosen_raw)
        method = "statistical_median"
        rationale = (
            f"Sample size is small (n={n_valid} < 8); robust median is preferred over mean."
            if n_valid < 8 and abs(skew_f) <= 0.75 and outlier_cnt == 0
            else (
                f"Distribution is {'skewed' if abs(skew_f) > 0.75 else 'outlier-prone'} "
                f"(|skewness|={round(abs(skew_f), 2)}, iqr_outliers={outlier_cnt}); median is preferred over mean."
            )
        )
        conf = 0.65
    else:
        chosen_raw = float(round(mean_f)) if is_int_col else mean_f
        chosen = _clean_num(chosen_raw)
        method = "statistical_mean"
        rationale = (
            f"Distribution is reasonably balanced (|skewness|={round(abs(skew_f), 2)}, iqr_outliers=0); "
            "mean provides a balanced central estimate."
        )
        conf = 0.66

    return {
        "proposed_value": str(chosen),
        "correction_method": method,
        "correction_basis": "statistical_estimation",
        "confidence": conf,
        "rationale": rationale,
        "valid_count": n_valid,
        "median": _clean_num(med_f),
        "mean": _clean_num(mean_f),
        "mode": _clean_num(mode_f),
        "skewness": round(skew_f, 3),
        "outlier_count": outlier_cnt,
    }


def _try_recover_date_string(raw_s: str) -> Optional[str]:
    """Safely recover malformed date formatting (whitespace, dot separators, ordinal suffixes) without inventing parts."""
    cleaned = raw_s.strip()
    if not cleaned:
        return None
    cleaned = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)\b", r"\1", cleaned, flags=re.IGNORECASE)
    if re.fullmatch(r"\d{4}\.\d{1,2}\.\d{1,2}", cleaned):
        cleaned = cleaned.replace(".", "-")
    if cleaned == raw_s.strip():
        return None
    parsed = pd.to_datetime(cleaned, errors="coerce", format="mixed")
    if pd.isna(parsed):
        return None
    return parsed.strftime("%Y-%m-%d")


def _find_col(df_cols: List[str], candidates: Tuple[str, ...]) -> Optional[str]:
    lower_map = {c.lower(): c for c in df_cols}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _extract_dup_indices(duplicate_report: Optional[Dict[str, Any]]) -> Set[int]:
    if not duplicate_report:
        return set()
    indices: Set[int] = set()
    for grp in duplicate_report.get("duplicate_groups") or []:
        if grp.get("duplicate_type") == "exact_duplicate":
            for r in grp.get("redundant_rows") or []:
                if r is not None:
                    indices.add(int(r) - 1)
    if not indices:
        for r in duplicate_report.get("exact_duplicate_rows") or []:
            if r is not None:
                indices.add(int(r) - 1)
    return indices


def run_invalid_value_agent(
    df: pd.DataFrame,
    validation_rules: Optional[Dict[str, Any]] = None,
    corrected_cells_history: Optional[List[Dict[str, Any]]] = None,
    duplicate_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Detect invalid values across Range, Data Type, Format, Domain, Business Rule,
    Cross-Column, and Reference validation layers. Never modifies `df`.
    """
    work_df = df.reset_index(drop=True)
    total_rows = max(1, int(len(work_df)))
    cols = [str(c) for c in work_df.columns]
    col_classifications = classify_all_columns(work_df)
    rules = _build_effective_rules(validation_rules)
    redundant_dup_idx = _extract_dup_indices(duplicate_report) if len(cols) >= 2 else set()

    imputed_rows_by_col: Dict[str, Set[int]] = {}
    for entry in corrected_cells_history or []:
        if entry.get("action_type") == "impute_value" and entry.get("column") and entry.get("row_number"):
            imputed_rows_by_col.setdefault(str(entry["column"]), set()).add(int(entry["row_number"]))

    invalid_findings: List[Dict[str, Any]] = []
    agent_findings: List[Dict[str, Any]] = []
    affected_rows: Set[int] = set()
    classification_counts: Dict[str, int] = {"invalid": 0, "uncertain": 0}
    category_counts: Dict[str, int] = {
        "range": 0,
        "data_type": 0,
        "format": 0,
        "domain": 0,
        "business_rule": 0,
        "cross_column": 0,
        "reference": 0,
    }
    seen_cell_rule: Set[Tuple[Optional[int], Optional[str], str]] = set()

    def _record_finding(
        *,
        validation_category: str,
        col_name: str,
        row_number: int,
        original_value: str,
        expected_constraint: str,
        validation_rule: str,
        reason: str,
        severity: str = "High",
        suggested_strategy: str = "manual_review",
        suggested_value: str = "Manual review required",
        reference_stats: Optional[Dict[str, Any]] = None,
        confidence: float = 0.90,
        requires_manual_review: bool = True,
        finding_classification: str = "invalid",
    ) -> None:
        key = (row_number, col_name, validation_category)
        if key in seen_cell_rule:
            return
        seen_cell_rule.add(key)
        affected_rows.add(row_number)
        category_counts[validation_category] = category_counts.get(validation_category, 0) + 1
        eff_cls = finding_classification if finding_classification in ("invalid", "uncertain") else "invalid"
        classification_counts[eff_cls] = classification_counts.get(eff_cls, 0) + 1
        merged_ref = dict(reference_stats or {})
        merged_ref.setdefault("finding_classification", eff_cls)
        invalid_findings.append(
            {
                "validation_category": validation_category,
                "finding_classification": eff_cls,
                "column_name": col_name,
                "row_number": row_number,
                "original_value": original_value,
                "expected_constraint": expected_constraint,
                "validation_rule": validation_rule,
                "reason": reason,
                "severity": severity,
                "suggested_strategy": suggested_strategy,
                "suggested_value": suggested_value,
                "reference_stats": merged_ref,
                "confidence": round(float(confidence), 2),
                "requires_manual_review": requires_manual_review,
            }
        )

    # =========================================================================
    # PER-COLUMN VALIDATIONS (A. Range, B. Data Type, C. Format, D. Domain,
    #                         E. Business Rules, G. Reference Lookup)
    # =========================================================================
    for col in cols:
        series = work_df[col]
        cls = col_classifications[col]
        sem_type = cls["semantic_type"]
        miss_mask = is_missing_mask(series)
        excluded_imp_idx = {r - 1 for r in imputed_rows_by_col.get(col, set())} | redundant_dup_idx

        # --- C. FORMAT VALIDATION (Email, Phone, Postal, Custom Regex) ---
        custom_regex = rules["format_rules"].get(col)
        if custom_regex:
            try:
                compiled = re.compile(custom_regex)
                for idx in range(len(work_df)):
                    if miss_mask.iloc[idx]:
                        continue
                    s_val = str(series.iloc[idx]).strip()
                    if not compiled.match(s_val):
                        _record_finding(
                            validation_category="format",
                            col_name=col,
                            row_number=idx + 1,
                            original_value=s_val,
                            expected_constraint=f"Must match format regex: {custom_regex}",
                            validation_rule=f"Configured Format Pattern ('{col}')",
                            reason=f"Value '{s_val}' in '{col}' (row {idx + 1}) does not match configured pattern '{custom_regex}'.",
                            suggested_strategy="manual_review",
                            suggested_value="Manual format verification required",
                            confidence=0.93,
                        )
            except re.error:
                pass

        if sem_type == "Email / Phone" and cls.get("contact_subtype") == "email":
            for idx in range(len(work_df)):
                if miss_mask.iloc[idx]:
                    continue
                s_val = str(series.iloc[idx]).strip()
                if not _EMAIL_RE.match(s_val):
                    _record_finding(
                        validation_category="format",
                        col_name=col,
                        row_number=idx + 1,
                        original_value=s_val,
                        expected_constraint="Standard email syntax (local@domain.tld)",
                        validation_rule="Standard Email Address Format (local@domain.tld)",
                        reason=f"'{s_val}' in '{col}' (row {idx + 1}) is not a valid email address. Manual source verification is required.",
                        suggested_strategy="manual_review",
                        suggested_value="Manual review required (invalid email)",
                        confidence=0.96,
                    )

        elif sem_type == "Email / Phone" and cls.get("contact_subtype") == "phone":
            for idx in range(len(work_df)):
                if miss_mask.iloc[idx]:
                    continue
                s_val = str(series.iloc[idx]).strip()
                digits = re.sub(r"\D", "", s_val)
                alpha_chars = re.findall(r"[A-Za-z]", s_val)
                if alpha_chars or len(digits) < 7 or len(digits) > 15:
                    _record_finding(
                        validation_category="format",
                        col_name=col,
                        row_number=idx + 1,
                        original_value=s_val,
                        expected_constraint="Valid phone number (7–15 numeric digits)",
                        validation_rule="Valid Phone Number Format (7-15 digits)",
                        reason=f"'{s_val}' in '{col}' (row {idx + 1}) has {len(digits)} digit(s) or invalid characters; valid phones require 7-15 digits.",
                        suggested_strategy="manual_review",
                        suggested_value="Manual review required (invalid phone)",
                        reference_stats={"digit_count": len(digits)},
                        confidence=0.94,
                    )

        elif _POSTAL_COL_HINT.search(col) and not custom_regex:
            non_empty_postals = [
                (str(series.iloc[i]).strip()[:-2] if str(series.iloc[i]).strip().endswith(".0") and str(series.iloc[i]).strip()[:-2].isdigit() else str(series.iloc[i]).strip())
                for i in range(len(work_df))
                if not miss_mask.iloc[i]
            ]
            # Support alphanumeric postal formats (e.g. UK/Canadian) when dataset predominantly contains alpha+digit postal codes
            intl_hits = sum(
                1 for p in non_empty_postals
                if re.search(r"[A-Za-z]", p) and re.search(r"\d", p) and _INTL_ALNUM_POSTAL_RE.match(p)
            )
            use_intl_postal = bool(non_empty_postals) and (intl_hits / len(non_empty_postals)) >= 0.5
            for idx in range(len(work_df)):
                if miss_mask.iloc[idx]:
                    continue
                s_val = str(series.iloc[idx]).strip()
                if s_val.endswith(".0") and s_val[:-2].isdigit():
                    s_val = s_val[:-2]
                is_valid_postal = (
                    (_POSTAL_RE.match(s_val) or (re.search(r"[A-Za-z]", s_val) and re.search(r"\d", s_val) and _INTL_ALNUM_POSTAL_RE.match(s_val)))
                    if use_intl_postal
                    else _POSTAL_RE.match(s_val)
                )
                if not is_valid_postal:
                    _record_finding(
                        validation_category="format",
                        col_name=col,
                        row_number=idx + 1,
                        original_value=str(series.iloc[idx]).strip(),
                        expected_constraint="5-digit ZIP (12345), ZIP+4, 6-digit, or standard alphanumeric postal code",
                        validation_rule="Standard Postal / ZIP Code Format",
                        reason=f"Postal code '{s_val}' in '{col}' (row {idx + 1}) fails standard postal length/digit checks.",
                        suggested_strategy="manual_review",
                        suggested_value="Manual review required (invalid postal code)",
                        confidence=0.90,
                    )

        # --- B. DATA TYPE VALIDATION ---
        is_ambig_col = bool(cls.get("is_ambiguous", False))
        is_expected_numeric = (
            sem_type == "Numerical"
            or (
                sem_type == "Categorical"
                and not is_ambig_col
                and bool(_AGE_COL_HINT.search(col) or _SALARY_MONETARY_HINT.search(col) or _PCT_COL_HINT.search(col))
            )
        )
        if is_expected_numeric and sem_type != "Identifier (ID)" and (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            for idx in range(len(work_df)):
                if miss_mask.iloc[idx]:
                    continue
                raw_s = str(series.iloc[idx]).strip()
                cleaned_num_s = raw_s.replace(",", "").lstrip("$€£₹")
                num_check = pd.to_numeric(cleaned_num_s, errors="coerce")
                if pd.isna(num_check) or not np.isfinite(float(num_check)):
                    _record_finding(
                        validation_category="data_type",
                        col_name=col,
                        row_number=idx + 1,
                        original_value=raw_s,
                        expected_constraint=f"Numeric value in '{col}'",
                        validation_rule=f"Expected Numerical Data Type ('{col}')",
                        reason=(
                            f"Non-numeric value '{raw_s}' found in numerical field '{col}' at row {idx + 1}. "
                            + (
                                f"Column classification is ambiguous ({cls.get('ambiguity_reason')}); verify column type manually."
                                if is_ambig_col
                                else "Set to missing or correct manually."
                            )
                        ),
                        suggested_strategy="manual_review" if is_ambig_col else "set_missing",
                        suggested_value="Needs human review (uncertain column type)" if is_ambig_col else "[Set to Missing]",
                        confidence=0.72 if is_ambig_col else 0.92,
                        finding_classification="uncertain" if is_ambig_col else "invalid",
                    )
                elif raw_s != str(cleaned_num_s) and re.match(r"^\s*[$€£₹]", raw_s):
                    # Unambiguous currency symbol cleanup when rest is clean numeric
                    norm_num = _clean_num(float(num_check))
                    _record_finding(
                        validation_category="data_type",
                        col_name=col,
                        row_number=idx + 1,
                        original_value=raw_s,
                        expected_constraint=f"Pure numeric value in '{col}'",
                        validation_rule=f"Numeric Type Conversion ('{col}')",
                        reason=f"Value '{raw_s}' in numerical column '{col}' contains currency formatting and can be unambiguously converted to {norm_num}.",
                        severity="Medium",
                        suggested_strategy="replace_value",
                        suggested_value=str(norm_num),
                        confidence=0.94,
                        requires_manual_review=False,
                    )

        if sem_type == "Date / DateTime" and not pd.api.types.is_datetime64_any_dtype(series):
            for idx in range(len(work_df)):
                if miss_mask.iloc[idx]:
                    continue
                raw_s = str(series.iloc[idx]).strip()
                parsed_dt = pd.to_datetime(raw_s, errors="coerce", format="mixed")
                if pd.isna(parsed_dt):
                    recovered_dt = _try_recover_date_string(raw_s)
                    if recovered_dt is not None:
                        _record_finding(
                            validation_category="data_type",
                            col_name=col,
                            row_number=idx + 1,
                            original_value=raw_s,
                            expected_constraint="Valid ISO date (YYYY-MM-DD)",
                            validation_rule=f"Valid Date Normalization ('{col}')",
                            reason=(
                                f"Date entry '{raw_s}' in '{col}' (row {idx + 1}) has non-standard formatting "
                                f"and can be normalized to '{recovered_dt}'."
                            ),
                            severity="Medium",
                            suggested_strategy="replace_value",
                            suggested_value=recovered_dt,
                            reference_stats={
                                "correction_method": "rule_based_date_recovery",
                                "correction_basis": "rule_based_recovery",
                                "recovered_date": recovered_dt,
                            },
                            confidence=0.91,
                            requires_manual_review=True,
                        )
                    else:
                        _record_finding(
                            validation_category="data_type",
                            col_name=col,
                            row_number=idx + 1,
                            original_value=raw_s,
                            expected_constraint="Valid parseable calendar date (e.g. YYYY-MM-DD)",
                            validation_rule=f"Valid Date Type Parsing ('{col}')",
                            reason=f"Date entry '{raw_s}' in '{col}' (row {idx + 1}) cannot be parsed as a valid calendar date.",
                            suggested_strategy="set_missing",
                            suggested_value="[Set to Missing]",
                            reference_stats={
                                "correction_method": "set_missing",
                                "correction_basis": "rule_based_recovery",
                            },
                            confidence=0.95,
                        )

        # --- B2. BOOLEAN VALIDATION ---
        non_null_bool_strs = [
            str(series.iloc[i]).strip().lower()
            for i in range(len(work_df))
            if not miss_mask.iloc[i] and str(series.iloc[i]).strip()
        ]
        word_bool_hits = sum(
            1 for v in non_null_bool_strs if v in {"true", "false", "yes", "no", "y", "n", "t", "f"}
        )
        is_dominant_bool_col = (
            sem_type == "Boolean"
            or (len(non_null_bool_strs) >= 4 and (word_bool_hits / len(non_null_bool_strs)) >= 0.70)
        )
        if is_dominant_bool_col and not pd.api.types.is_bool_dtype(series):
            raw_bools = non_null_bool_strs
            tf_count = sum(1 for v in raw_bools if v in {"true", "false"})
            canonical_tf_dominant = bool(raw_bools) and (tf_count / len(raw_bools)) >= 0.70
            for idx in range(len(work_df)):
                if miss_mask.iloc[idx]:
                    continue
                raw_s = str(series.iloc[idx]).strip()
                low_b = raw_s.lower()
                if low_b not in _BOOL_ALLOWED:
                    _record_finding(
                        validation_category="data_type",
                        col_name=col,
                        row_number=idx + 1,
                        original_value=raw_s,
                        expected_constraint="Valid boolean value (true/false)",
                        validation_rule=f"Boolean Domain & Type Check ('{col}')",
                        reason=f"Value '{raw_s}' in boolean column '{col}' (row {idx + 1}) is not a recognizable boolean token.",
                        suggested_strategy="manual_review",
                        suggested_value="Manual review required (invalid boolean)",
                        reference_stats={
                            "correction_method": "manual_review",
                            "correction_basis": "manual_verification_required",
                        },
                        confidence=0.94,
                        requires_manual_review=True,
                    )
                elif canonical_tf_dominant and low_b not in {"true", "false"}:
                    mapped_b = "true" if low_b in _BOOL_TRUE_TOKENS else "false"
                    _record_finding(
                        validation_category="format",
                        col_name=col,
                        row_number=idx + 1,
                        original_value=raw_s,
                        expected_constraint="Canonical boolean ('true' or 'false')",
                        validation_rule=f"Boolean Representation Normalization ('{col}')",
                        reason=(
                            f"Value '{raw_s}' in boolean column '{col}' (row {idx + 1}) is a recognizable "
                            f"variant and maps cleanly to '{mapped_b}'."
                        ),
                        severity="Medium",
                        suggested_strategy="replace_value",
                        suggested_value=mapped_b,
                        reference_stats={
                            "correction_method": "rule_based_boolean_mapping",
                            "correction_basis": "rule_based_recovery",
                            "canonical_boolean": mapped_b,
                        },
                        confidence=0.95,
                        requires_manual_review=False,
                    )

        # --- C2. IDENTIFIER STRUCTURAL FORMAT VALIDATION (Never statistical mean/median/mode!) ---
        if sem_type == "Identifier (ID)" and not rules["reference_lists"].get(col) and not custom_regex:
            non_null_ids = [
                (i + 1, str(series.iloc[i]).strip())
                for i in range(len(work_df))
                if not miss_mask.iloc[i]
            ]
            if len(non_null_ids) >= 10:
                pos_digit_hits = sum(1 for _, v in non_null_ids if re.fullmatch(r"\d+(?:\.0)?", v))
                dominant_numeric_id = (pos_digit_hits / len(non_null_ids)) >= 0.95
                for r_id_num, raw_id in non_null_ids:
                    id_low = raw_id.lower()
                    if id_low in _CATEGORICAL_JUNK_TOKENS or _SYMBOL_ONLY_JUNK_RE.match(raw_id):
                        _record_finding(
                            validation_category="format",
                            col_name=col,
                            row_number=r_id_num,
                            original_value=raw_id,
                            expected_constraint=f"Valid identifier in '{col}'",
                            validation_rule=f"Identifier Integrity Check ('{col}')",
                            reason=f"Placeholder/junk identifier '{raw_id}' in '{col}' (row {r_id_num}) requires source verification.",
                            suggested_strategy="manual_review",
                            suggested_value="Manual review required (invalid identifier)",
                            reference_stats={
                                "correction_method": "manual_review",
                                "correction_basis": "manual_verification_required",
                            },
                            confidence=0.94,
                            requires_manual_review=True,
                        )
                    elif dominant_numeric_id and not re.fullmatch(r"\d+(?:\.0)?", raw_id):
                        _record_finding(
                            validation_category="format",
                            col_name=col,
                            row_number=r_id_num,
                            original_value=raw_id,
                            expected_constraint=f"Positive integer identifier in '{col}'",
                            validation_rule=f"Identifier Structural Consistency ('{col}')",
                            reason=f"Identifier '{raw_id}' in '{col}' (row {r_id_num}) violates dominant numeric ID format.",
                            suggested_strategy="manual_review",
                            suggested_value="Manual review required (invalid identifier)",
                            reference_stats={
                                "correction_method": "manual_review",
                                "correction_basis": "manual_verification_required",
                            },
                            confidence=0.91,
                            requires_manual_review=True,
                        )

        # --- A & E. RANGE & BUSINESS RULE VALIDATION (Numerical) ---
        if sem_type != "Identifier (ID)" and (pd.api.types.is_numeric_dtype(series) or is_expected_numeric) and not pd.api.types.is_bool_dtype(series):
            num_series = pd.to_numeric(
                series.astype(str).str.strip().str.replace(",", "", regex=False).str.lstrip("$€£₹"),
                errors="coerce",
            )
            custom_range = rules["ranges"].get(col)
            valid_pos_series = num_series[(num_series >= 0) & (~num_series.index.isin(excluded_imp_idx))].dropna()
            if valid_pos_series.empty:
                valid_pos_series = num_series[num_series >= 0].dropna()

            if custom_range is not None:
                min_b = custom_range.get("min")
                max_b = custom_range.get("max")
                gt_zero = bool(custom_range.get("greater_than_zero", False))
                in_bounds_mask = pd.Series(True, index=work_df.index)
                if min_b is not None:
                    in_bounds_mask &= (num_series > float(min_b)) if gt_zero else (num_series >= float(min_b))
                if max_b is not None:
                    in_bounds_mask &= num_series <= float(max_b)
                valid_range_series = num_series[in_bounds_mask & (~num_series.index.isin(excluded_imp_idx))].dropna()
                cand_stat = _compute_numeric_correction_candidate(valid_range_series)
                for idx in range(len(work_df)):
                    val = num_series.iloc[idx]
                    if pd.isna(val) or not np.isfinite(float(val)):
                        continue
                    f_val = float(val)
                    violated = (
                        (min_b is not None and ((gt_zero and f_val <= float(min_b)) or (not gt_zero and f_val < float(min_b))))
                        or (max_b is not None and f_val > float(max_b))
                    )
                    if violated:
                        bound_desc = f"[{'> ' if gt_zero else ''}{min_b if min_b is not None else '-∞'}, {max_b if max_b is not None else '+∞'}]"
                        ref_info: Dict[str, Any] = {"min_bound": min_b, "max_bound": max_b}
                        if cand_stat:
                            ref_info.update(cand_stat)
                        _record_finding(
                            validation_category="range",
                            col_name=col,
                            row_number=idx + 1,
                            original_value=str(_clean_num(f_val)),
                            expected_constraint=f"Allowed range {bound_desc}",
                            validation_rule=f"Configured Range Validation ('{col}' in {bound_desc})",
                            reason=(
                                f"Value {_clean_num(f_val)} in '{col}' (row {idx + 1}) falls outside configured range {bound_desc}."
                                + (f" Statistical candidate ({cand_stat['correction_method']}={cand_stat['proposed_value']}): {cand_stat['rationale']}" if cand_stat else "")
                            ),
                            suggested_strategy="manual_review",
                            suggested_value=cand_stat["proposed_value"] if cand_stat else "Manual review required (out of range)",
                            reference_stats=ref_info,
                            confidence=0.95,
                        )
            else:
                # Built-in domain defaults: age [0,150], pct [0,100], monetary/empirical non-negative, discrete code levels
                if _AGE_COL_HINT.search(col):
                    age_max = float(rules["business_rules"]["default_age_max"])
                    valid_age_series = num_series[(num_series >= 0) & (num_series <= age_max) & (~num_series.index.isin(excluded_imp_idx))].dropna()
                    age_stat = _compute_numeric_correction_candidate(valid_age_series)
                    for idx in range(len(work_df)):
                        val = num_series.iloc[idx]
                        if pd.isna(val) or not np.isfinite(float(val)):
                            continue
                        f_val = float(val)
                        if f_val < 0 or f_val > age_max:
                            age_ref: Dict[str, Any] = {"min_bound": 0, "max_bound": age_max}
                            if age_stat:
                                age_ref.update(age_stat)
                            _record_finding(
                                validation_category="range",
                                col_name=col,
                                row_number=idx + 1,
                                original_value=str(_clean_num(f_val)),
                                expected_constraint=f"Valid human age [0, {_clean_num(age_max)}]",
                                validation_rule=f"Configured Age Range Rule (0 <= '{col}' <= {_clean_num(age_max)})",
                                reason=(
                                    f"Age value {_clean_num(f_val)} in '{col}' (row {idx + 1}) violates valid age range [0, {_clean_num(age_max)}]. Requires manual review rather than blind imputation."
                                    + (f" Suggested statistical estimate ({age_stat['correction_method']}): {age_stat['proposed_value']} ({age_stat['rationale']})" if age_stat else "")
                                ),
                                suggested_strategy="manual_review",
                                suggested_value=age_stat["proposed_value"] if age_stat else "Manual review required (invalid age)",
                                reference_stats=age_ref,
                                confidence=0.95,
                            )
                elif _PCT_COL_HINT.search(col):
                    max_disc = float(rules["business_rules"].get("max_discount_pct") or 100.0)
                    upper = min(100.0, max_disc) if "discount" in col.lower() else 100.0
                    valid_pct_series = num_series[(num_series >= 0) & (num_series <= upper) & (~num_series.index.isin(excluded_imp_idx))].dropna()
                    pct_stat = _compute_numeric_correction_candidate(valid_pct_series)
                    for idx in range(len(work_df)):
                        val = num_series.iloc[idx]
                        if pd.isna(val) or not np.isfinite(float(val)):
                            continue
                        f_val = float(val)
                        if f_val < 0 or f_val > upper:
                            pct_ref: Dict[str, Any] = {"min_bound": 0, "max_bound": upper}
                            if pct_stat:
                                pct_ref.update(pct_stat)
                            _record_finding(
                                validation_category="business_rule" if "discount" in col.lower() else "range",
                                col_name=col,
                                row_number=idx + 1,
                                original_value=str(_clean_num(f_val)),
                                expected_constraint=f"Allowed range [0, {_clean_num(upper)}]",
                                validation_rule=f"Percentage / Discount Limit Rule ('{col}' in [0, {_clean_num(upper)}])",
                                reason=(
                                    f"Value {_clean_num(f_val)} in '{col}' (row {idx + 1}) violates percentage/discount limit [0, {_clean_num(upper)}]."
                                    + (f" Suggested {pct_stat['correction_method']}: {pct_stat['proposed_value']}." if pct_stat else "")
                                ),
                                suggested_strategy="manual_review",
                                suggested_value=pct_stat["proposed_value"] if pct_stat else "Manual review required (limit exceeded)",
                                reference_stats=pct_ref,
                                confidence=0.94,
                            )
                else:
                    finite_nums = num_series[num_series.notna() & np.isfinite(num_series)]
                    n_num_valid = int(len(finite_nums))
                    neg_count = int((finite_nums < 0).sum()) if n_num_valid > 0 else 0
                    non_neg_ratio = (n_num_valid - neg_count) / max(1, n_num_valid)
                    is_empirical_non_neg = (
                        not _SIGNED_NUMERIC_HINT.search(col)
                        and n_num_valid >= 20
                        and neg_count > 0
                        and non_neg_ratio >= 0.97
                        and neg_count <= max(2, int(0.03 * n_num_valid))
                    )
                    has_sem_non_neg = bool(_SALARY_MONETARY_HINT.search(col))
                    if has_sem_non_neg or is_empirical_non_neg:
                        req_pos_qty = bool(rules["business_rules"]["require_positive_quantity"]) and col.lower() in {"qty", "quantity"}
                        num_stat = _compute_numeric_correction_candidate(valid_pos_series)
                        is_uncertain_emp = not has_sem_non_neg and not req_pos_qty
                        for idx in range(len(work_df)):
                            val = num_series.iloc[idx]
                            if pd.isna(val) or not np.isfinite(float(val)):
                                continue
                            f_val = float(val)
                            is_bad = (f_val <= 0) if req_pos_qty else (f_val < 0)
                            if is_bad:
                                nn_count = int(len(valid_pos_series))
                                nn_med = _clean_num(float(valid_pos_series.median())) if nn_count > 0 else None
                                nn_mean = _clean_num(float(valid_pos_series.mean())) if nn_count > 0 else None
                                nn_min = _clean_num(float(valid_pos_series.min())) if nn_count > 0 else 0
                                nn_max = _clean_num(float(valid_pos_series.max())) if nn_count > 0 else 0
                                suggested_prop = (
                                    "Needs human review (uncertain constraint)"
                                    if is_uncertain_emp
                                    else (
                                        num_stat["proposed_value"]
                                        if (f_val < 0 and num_stat is not None)
                                        else "Manual review required"
                                    )
                                )
                                rule_desc = (
                                    f"Positive Quantity Rule ('{col}' > 0)"
                                    if req_pos_qty
                                    else (
                                        f"Configured Non-Negative Business Rule ('{col}' >= 0)"
                                        if has_sem_non_neg
                                        else f"Uncertain Non-Negative Constraint ('{col}'; {round(non_neg_ratio * 100, 1)}% non-negative)"
                                    )
                                )
                                ref_stats: Dict[str, Any] = {
                                    "valid_non_negative_count": nn_count,
                                    "non_negative_median": nn_med,
                                    "non_negative_mean": nn_mean,
                                    "valid_min": nn_min,
                                    "valid_max": nn_max,
                                    "excluded_duplicate_rows_count": len(redundant_dup_idx),
                                }
                                if num_stat:
                                    if is_uncertain_emp:
                                        ref_stats["optional_statistical_estimate"] = num_stat["proposed_value"]
                                        ref_stats["optional_estimate_method"] = num_stat["correction_method"]
                                        ref_stats["correction_basis"] = "statistical_estimation"
                                        ref_stats["median"] = num_stat["median"]
                                        ref_stats["mean"] = num_stat["mean"]
                                        ref_stats["skewness"] = num_stat["skewness"]
                                        ref_stats["outlier_count"] = num_stat["outlier_count"]
                                    else:
                                        ref_stats.update(num_stat)
                                _record_finding(
                                    validation_category="business_rule",
                                    col_name=col,
                                    row_number=idx + 1,
                                    original_value=str(_clean_num(f_val)),
                                    expected_constraint=f"{col} > 0" if req_pos_qty else f"{col} >= 0",
                                    validation_rule=rule_desc,
                                    reason=(
                                        (
                                            f"Negative value '{_clean_num(f_val)}' in '{col}' (row {idx + 1}) departs from predominantly "
                                            f"non-negative values ({round(non_neg_ratio * 100, 1)}%), but no explicit constraint confirms negatives are invalid."
                                        )
                                        if is_uncertain_emp
                                        else (
                                            f"Value '{_clean_num(f_val)}' in '{col}' (row {idx + 1}) violates non-negative domain rule "
                                            f"('{col}' {'must be positive' if req_pos_qty else 'cannot be negative'})."
                                            + (f" Suggested {num_stat['correction_method']}: {suggested_prop} ({num_stat['rationale']})" if num_stat else "")
                                        )
                                    ),
                                    severity="Medium" if is_uncertain_emp else "High",
                                    suggested_strategy="manual_review",
                                    suggested_value=suggested_prop,
                                    reference_stats=ref_stats,
                                    confidence=0.68 if is_uncertain_emp else 0.92,
                                    requires_manual_review=True,
                                    finding_classification="uncertain" if is_uncertain_emp else "invalid",
                                )

        # --- D. DOMAIN VALIDATION (Approved Categorical Sets) ---
        allowed_vals = rules["domain_rules"].get(col)
        if allowed_vals:
            allowed_list = [str(v).strip() for v in allowed_vals]
            allowed_exact = set(allowed_list)
            lower_to_canonical = {v.lower(): v for v in allowed_list}
            for idx in range(len(work_df)):
                if miss_mask.iloc[idx]:
                    continue
                raw_s = str(series.iloc[idx]).strip()
                if raw_s not in allowed_exact:
                    matched_canon = lower_to_canonical.get(raw_s.lower())
                    if matched_canon:
                        _record_finding(
                            validation_category="domain",
                            col_name=col,
                            row_number=idx + 1,
                            original_value=raw_s,
                            expected_constraint=f"Approved set: {allowed_list}",
                            validation_rule=f"Approved Domain Values ('{col}')",
                            reason=f"Value '{raw_s}' matches approved domain label '{matched_canon}' except capitalization.",
                            severity="Medium",
                            suggested_strategy="replace_value",
                            suggested_value=matched_canon,
                            reference_stats={"approved_values": allowed_list},
                            confidence=0.92,
                            requires_manual_review=True,
                        )
                    else:
                        _record_finding(
                            validation_category="domain",
                            col_name=col,
                            row_number=idx + 1,
                            original_value=raw_s,
                            expected_constraint=f"Approved set: {allowed_list}",
                            validation_rule=f"Approved Domain Values ('{col}')",
                            reason=f"'{raw_s}' in '{col}' (row {idx + 1}) is not in approved values {allowed_list}. Requires manual correction without guessing category.",
                            suggested_strategy="manual_review",
                            suggested_value="Manual review required (invalid category)",
                            reference_stats={"approved_values": allowed_list},
                            confidence=0.95,
                        )

        # --- G. REFERENCE VALIDATION (Trusted Lookup Lists) ---
        ref_list = rules["reference_lists"].get(col)
        if ref_list:
            ref_str_list = [str(v).strip() for v in ref_list]
            ref_set = set(ref_str_list)
            ref_lower = {v.lower(): v for v in ref_str_list}
            for idx in range(len(work_df)):
                if miss_mask.iloc[idx]:
                    continue
                raw_s = str(series.iloc[idx]).strip()
                if raw_s.endswith(".0") and raw_s[:-2].isdigit() and raw_s[:-2] in ref_set:
                    continue
                if raw_s not in ref_set:
                    case_match = ref_lower.get(raw_s.lower())
                    _record_finding(
                        validation_category="reference",
                        col_name=col,
                        row_number=idx + 1,
                        original_value=raw_s,
                        expected_constraint=f"Must exist in trusted '{col}' reference list ({len(ref_str_list)} items)",
                        validation_rule=f"Trusted Reference Lookup ('{col}')",
                        reason=(
                            f"Value '{raw_s}' in '{col}' (row {idx + 1}) does not exist in the trusted reference dataset."
                            + (f" Closest case-matched reference key: '{case_match}'." if case_match else "")
                        ),
                        suggested_strategy="replace_value" if case_match else "manual_review",
                        suggested_value=case_match if case_match else "Manual review required (missing reference key)",
                        reference_stats={"reference_sample": ref_str_list[:10], "reference_count": len(ref_str_list)},
                        confidence=0.93,
                    )

        # --- H. CONSERVATIVE CATEGORICAL TYPO, NOISE & DOMINATED VOCABULARY VALIDATION ---
        if (
            not allowed_vals
            and not ref_list
            and sem_type == "Categorical"
            and not is_dominant_bool_col
            and not is_ambig_col
            and not _NON_DOMAIN_CATEGORICAL_COL_HINT.search(col)
        ):
            all_cat_rows: List[Tuple[int, str]] = []
            non_empty_rows: List[Tuple[int, str]] = []
            for idx in range(len(work_df)):
                if miss_mask.iloc[idx]:
                    continue
                raw_s = str(series.iloc[idx]).strip()
                if not raw_s:
                    continue
                all_cat_rows.append((idx + 1, raw_s))
                if (
                    _is_numeric_or_bool_token(raw_s)
                    or is_structured_identifier_value(raw_s)
                    or any(ch.isdigit() for ch in raw_s)
                    or _SYMBOL_ONLY_JUNK_RE.match(raw_s)
                ):
                    continue
                non_empty_rows.append((idx + 1, raw_s))

            n_all_cat = len(all_cat_rows)
            all_cat_counts = Counter(val for _, val in all_cat_rows)
            n_cat_valid = len(non_empty_rows)
            val_counts = Counter(val for _, val in non_empty_rows)
            n_cat_unique = len(val_counts)

            flagged_cat_vals: Dict[str, Dict[str, Any]] = {}

            # H0. Junk/placeholder tokens, punctuation-noise canonical variants, & dominated short vocabularies
            if n_all_cat >= 5 and len(all_cat_counts) <= min(40, max(6, int(0.75 * n_all_cat))):
                clean_non_junk_counts = Counter(
                    val for _, val in all_cat_rows
                    if val.lower() not in _CATEGORICAL_JUNK_TOKENS and not _SYMBOL_ONLY_JUNK_RE.match(val)
                )
                core_cats = [
                    v for v, c in clean_non_junk_counts.items()
                    if c >= max(3, int(0.02 * n_all_cat))
                    and not re.search(r"[^\w\s\-/]", v)
                ]
                core_total = sum(clean_non_junk_counts[v] for v in core_cats)
                core_coverage = core_total / max(1, n_all_cat)
                lower_core_map = {c.lower(): c for c in core_cats}
                core_mode_cat: Optional[str] = None
                core_mode_share = 0.0
                if core_cats and core_total > 0:
                    core_mode_cat = max(core_cats, key=lambda c: clean_non_junk_counts[c])
                    core_mode_share = clean_non_junk_counts[core_mode_cat] / core_total

                for val, v_freq in all_cat_counts.items():
                    if val in core_cats:
                        continue
                    v_low = val.lower()
                    # Check 1: Noise/punctuation stripping matching a canonical frequent category (e.g., "FEMALE??" -> "female")
                    stripped_alpha = re.sub(r"[^A-Za-z0-9\s\-_]", "", val).strip()
                    if stripped_alpha and stripped_alpha != val and stripped_alpha.lower() in lower_core_map:
                        canon = lower_core_map[stripped_alpha.lower()]
                        flagged_cat_vals[val] = {
                            "validation_category": "domain",
                            "expected_constraint": f"Clean canonical label '{canon}' without extraneous punctuation",
                            "validation_rule": f"Categorical Noise Normalization ('{col}')",
                            "reason": (
                                f"Value '{val}' in '{col}' contains extraneous punctuation/noise around "
                                f"canonical category '{canon}' (count={clean_non_junk_counts[canon]})."
                            ),
                            "suggested_strategy": "replace_value",
                            "suggested_value": canon,
                            "reference_stats": {
                                "candidate_canonical": canon,
                                "correction_method": "rule_based_punctuation_normalization",
                                "correction_basis": "rule_based_recovery",
                                "evidence_type": "punctuation_noise_variant",
                                "value_frequency": int(v_freq),
                                "candidate_frequency": int(clean_non_junk_counts[canon]),
                            },
                            "confidence": 0.92,
                            "requires_manual_review": True,
                        }
                        continue

                    # Check 2: Explicit symbol/junk placeholder tokens ('?', '??', rare 'unknown', 'invalid')
                    is_symbol_junk = bool(_SYMBOL_ONLY_JUNK_RE.match(val))
                    is_rare_placeholder = (
                        v_low in _CATEGORICAL_JUNK_TOKENS
                        and v_freq <= max(2, int(0.02 * n_all_cat))
                        and len(clean_non_junk_counts) >= 1
                        and (sum(clean_non_junk_counts.values()) / max(1, n_all_cat)) >= 0.90
                    )
                    if is_symbol_junk or is_rare_placeholder:
                        use_mode = core_mode_cat is not None and core_mode_share >= 0.55
                        flagged_cat_vals[val] = {
                            "validation_category": "domain",
                            "finding_classification": "invalid",
                            "expected_constraint": f"Valid domain value in {sorted(core_cats)}" if core_cats else "Valid non-placeholder category",
                            "validation_rule": f"Invalid Placeholder Token Check ('{col}')",
                            "reason": (
                                f"Value '{val}' in '{col}' is a placeholder/junk token rather than a valid category."
                                + (
                                    f" Optional statistical mode '{core_mode_cat}' ({round(core_mode_share * 100, 1)}%) is available for review."
                                    if use_mode
                                    else " Requires manual review."
                                )
                            ),
                            "suggested_strategy": "manual_review",
                            "suggested_value": core_mode_cat if use_mode else "Manual review required (placeholder category)",
                            "reference_stats": {
                                "dominant_categories": sorted(core_cats),
                                "mode_candidate": core_mode_cat if use_mode else None,
                                "mode_share": round(core_mode_share, 3),
                                "correction_method": "statistical_mode" if use_mode else "manual_review",
                                "correction_basis": "statistical_estimation" if use_mode else "manual_verification_required",
                                "evidence_type": "placeholder_token",
                                "value_frequency": int(v_freq),
                            },
                            "confidence": round(min(0.80, 0.45 + 0.4 * core_mode_share), 2) if use_mode else 0.93,
                            "requires_manual_review": True,
                        }
                        continue

            # Only evaluate bounded categorical vocabularies, skipping high-cardinality identifiers/free-text
            if n_cat_valid >= 5 and 2 <= n_cat_unique <= min(40, max(6, int(0.75 * n_cat_valid))):
                distinct_vals = list(val_counts.keys())
                single_word_distinct = sum(1 for v in distinct_vals if len(v.split()) == 1)
                single_word_ratio = single_word_distinct / max(1, n_cat_unique)

                # H1. Abbreviation/expansion mismatch against peer short uppercase codes (e.g. "Human Res" vs "HR")
                short_codes = [
                    v for v in distinct_vals if v.isalpha() and v.isupper() and 2 <= len(v) <= 5
                ]
                if short_codes and single_word_ratio >= 0.6:
                    short_code_set = set(short_codes)
                    for val in distinct_vals:
                        if val in short_code_set or val in flagged_cat_vals:
                            continue
                        tokens = re.findall(r"[A-Za-z]+", val)
                        if len(tokens) < 2 or len(tokens) > 5:
                            continue
                        if any(len(t) < 2 for t in tokens):
                            continue
                        initials = "".join(t[0].upper() for t in tokens)
                        if initials in short_code_set and val_counts[val] <= max(1, val_counts[initials]):
                            code_freq = val_counts[initials]
                            val_freq = val_counts[val]
                            has_trunc = any(len(t) <= 4 for t in tokens[1:])
                            uncertain = code_freq < 2
                            flagged_cat_vals[val] = {
                                "validation_category": "domain",
                                "finding_classification": "uncertain",
                                "expected_constraint": (
                                    f"Possible abbreviation variant of '{initials}' (unconfirmed domain rule)"
                                ),
                                "validation_rule": f"Uncertain Abbreviation / Typo Review ('{col}')",
                                "reason": (
                                    f"Value '{val}' in '{col}' may be an expanded abbreviation of '{initials}' "
                                    f"(initials match existing label '{initials}'). Flagged as uncertain pending human review."
                                ),
                                "suggested_strategy": "manual_review",
                                "suggested_value": f"Needs human review (possible match: '{initials}')",
                                "reference_stats": {
                                    "candidate_canonical": initials,
                                    "optional_estimate": initials if not uncertain else None,
                                    "value_frequency": int(val_freq),
                                    "candidate_frequency": int(code_freq),
                                    "column_short_codes": sorted(short_codes),
                                    "evidence_type": "acronym_expansion_variant",
                                    "correction_method": "fuzzy_domain_match",
                                    "correction_basis": "manual_verification_required",
                                    "uncertain": True,
                                },
                                "confidence": 0.78,
                            }

                # H2. Fuzzy similarity / edit-distance typo detection (e.g. "Nashikk" vs "Nashik")
                for val in distinct_vals:
                    if val in flagged_cat_vals:
                        continue
                    v_low = val.lower()
                    v_freq = val_counts[val]
                    best_match: Optional[Tuple[int, float, str, int, bool]] = None
                    for cand in distinct_vals:
                        if cand == val:
                            continue
                        c_low = cand.lower()
                        if v_low == c_low:
                            continue
                        if min(len(v_low), len(c_low)) < 4:
                            continue
                        if _is_indexed_or_coded_pair(val, cand):
                            continue
                        c_freq = val_counts[cand]
                        if c_freq < v_freq:
                            continue

                        ed = Levenshtein.distance(v_low, c_low)
                        if ed > 2:
                            continue
                        sim = float(fuzz.ratio(v_low, c_low))

                        is_doubled_typo = (
                            _is_doubled_letter_insertion_variant(val, cand)
                            and _count_doubled_letters(val) > _count_doubled_letters(cand)
                        )
                        freq_dominated = c_freq >= max(2, v_freq + 1) and (
                            (ed == 1 and sim >= 80.0 and (len(v_low) >= 5 or c_freq >= 2 * v_freq))
                            or (ed == 2 and sim >= 86.0 and min(len(v_low), len(c_low)) >= 6)
                        )
                        morphological_typo = (
                            c_freq >= v_freq
                            and ed == 1
                            and sim >= 85.0
                            and min(len(v_low), len(c_low)) >= 5
                            and is_doubled_typo
                        )
                        if freq_dominated or morphological_typo:
                            rank_key = (int(c_freq), float(sim), cand)
                            if best_match is None or (rank_key > (best_match[3], best_match[1], best_match[2])):
                                best_match = (ed, sim, cand, int(c_freq), morphological_typo and not freq_dominated)

                    if best_match is not None:
                        ed, sim, cand, c_freq, is_uncertain = best_match
                        flagged_cat_vals[val] = {
                            "validation_category": "domain",
                            "finding_classification": "uncertain",
                            "expected_constraint": (
                                f"Possible spelling variant of '{cand}' (requires human confirmation)"
                            ),
                            "validation_rule": f"Uncertain Spelling / Similarity Review ('{col}')",
                            "reason": (
                                f"Value '{val}' in '{col}' is textually similar to '{cand}' "
                                f"(similarity={round(sim, 1)}%, edit_distance={ed}, count={v_freq} vs {c_freq}); "
                                "no explicit domain rule confirms whether it is a typo or a valid distinct term."
                            ),
                            "suggested_strategy": "manual_review",
                            "suggested_value": f"Needs human review (possible match: '{cand}')",
                            "reference_stats": {
                                "candidate_canonical": cand,
                                "optional_estimate": cand,
                                "similarity_ratio": round(sim, 2),
                                "edit_distance": int(ed),
                                "value_frequency": int(v_freq),
                                "candidate_frequency": int(c_freq),
                                "evidence_type": "categorical_typo",
                                "correction_method": "fuzzy_domain_match",
                                "correction_basis": "manual_verification_required",
                                "uncertain": True,
                            },
                            "confidence": 0.79,
                        }

            for r_num, raw_s in all_cat_rows:
                meta = flagged_cat_vals.get(raw_s)
                if meta:
                    _record_finding(
                        validation_category=meta["validation_category"],
                        col_name=col,
                        row_number=r_num,
                        original_value=raw_s,
                        expected_constraint=meta["expected_constraint"],
                        validation_rule=meta["validation_rule"],
                        reason=meta["reason"],
                        severity="Medium",
                        suggested_strategy=meta["suggested_strategy"],
                        suggested_value=meta["suggested_value"],
                        reference_stats=meta["reference_stats"],
                        confidence=meta["confidence"],
                        requires_manual_review=bool(meta.get("requires_manual_review", True)),
                        finding_classification=str(meta.get("finding_classification") or "invalid"),
                    )

    # =========================================================================
    # F. CROSS-COLUMN VALIDATIONS
    # =========================================================================
    if rules["cross_column_rules"].get("check_date_order", True):
        date_pairs = [
            (_find_col(cols, ("start_date", "start_dt", "begin_date")), _find_col(cols, ("end_date", "end_dt", "finish_date")), "Start date must precede or equal end date"),
            (_find_col(cols, ("joining_date", "join_date", "hire_date")), _find_col(cols, ("termination_date", "exit_date", "end_date")), "Joining date cannot be after termination date"),
        ]
        for col_early, col_late, rule_desc in date_pairs:
            if not col_early or not col_late or col_early == col_late:
                continue
            dt_early = pd.to_datetime(work_df[col_early], errors="coerce", format="mixed")
            dt_late = pd.to_datetime(work_df[col_late], errors="coerce", format="mixed")
            for idx in range(len(work_df)):
                if pd.notna(dt_early.iloc[idx]) and pd.notna(dt_late.iloc[idx]):
                    if dt_late.iloc[idx] < dt_early.iloc[idx]:
                        _record_finding(
                            validation_category="cross_column",
                            col_name=col_late,
                            row_number=idx + 1,
                            original_value=f"{col_early}={work_df.iloc[idx][col_early]} | {col_late}={work_df.iloc[idx][col_late]}",
                            expected_constraint=f"{col_early} <= {col_late}",
                            validation_rule=rule_desc,
                            reason=(
                                f"Row {idx + 1} violates chronological relationship: '{col_late}' "
                                f"({work_df.iloc[idx][col_late]}) precedes '{col_early}' ({work_df.iloc[idx][col_early]})."
                            ),
                            suggested_strategy="manual_review",
                            suggested_value="Manual date verification required",
                            reference_stats={"early_col": col_early, "late_col": col_late},
                            confidence=0.95,
                        )

    if rules["cross_column_rules"].get("check_total_amount_equation", True):
        qty_col = _find_col(cols, ("quantity", "qty"))
        price_col = _find_col(cols, ("unit_price", "price_per_unit"))
        tot_col = _find_col(cols, ("total_amount", "line_total", "total_price"))
        if qty_col and price_col and tot_col:
            tol = float(rules["cross_column_rules"].get("tolerance", 0.05))
            q_num = pd.to_numeric(work_df[qty_col], errors="coerce")
            p_num = pd.to_numeric(work_df[price_col], errors="coerce")
            t_num = pd.to_numeric(work_df[tot_col], errors="coerce")
            for idx in range(len(work_df)):
                if pd.notna(q_num.iloc[idx]) and pd.notna(p_num.iloc[idx]) and pd.notna(t_num.iloc[idx]):
                    if q_num.iloc[idx] >= 0 and p_num.iloc[idx] >= 0:
                        expected_tot = round(float(q_num.iloc[idx]) * float(p_num.iloc[idx]), 2)
                        actual_tot = float(t_num.iloc[idx])
                        if abs(actual_tot - expected_tot) > tol:
                            _record_finding(
                                validation_category="cross_column",
                                col_name=tot_col,
                                row_number=idx + 1,
                                original_value=str(_clean_num(actual_tot)),
                                expected_constraint=f"{qty_col} × {price_col} = {_clean_num(expected_tot)}",
                                validation_rule=f"Cross-Column Arithmetic Rule ('{tot_col}' == '{qty_col}' × '{price_col}')",
                                reason=(
                                    f"Row {idx + 1}: '{tot_col}' ({_clean_num(actual_tot)}) disagrees with "
                                    f"{qty_col} ({_clean_num(q_num.iloc[idx])}) × {price_col} ({_clean_num(p_num.iloc[idx])}) = {_clean_num(expected_tot)}."
                                ),
                                suggested_strategy="replace_value",
                                suggested_value=str(_clean_num(expected_tot)),
                                reference_stats={"quantity": _clean_num(q_num.iloc[idx]), "unit_price": _clean_num(p_num.iloc[idx]), "expected_total": _clean_num(expected_tot)},
                                confidence=0.92,
                            )

    min_emp_age = rules["business_rules"].get("min_employment_age")
    if min_emp_age is not None:
        age_col = _find_col(cols, ("age", "employee_age"))
        emp_col = _find_col(cols, ("employment_status", "status", "employee_id", "department"))
        if age_col and emp_col:
            age_num = pd.to_numeric(work_df[age_col], errors="coerce")
            for idx in range(len(work_df)):
                if pd.notna(age_num.iloc[idx]) and not is_missing_mask(work_df[emp_col]).iloc[idx]:
                    if 0 <= float(age_num.iloc[idx]) < float(min_emp_age):
                        _record_finding(
                            validation_category="cross_column",
                            col_name=age_col,
                            row_number=idx + 1,
                            original_value=str(_clean_num(float(age_num.iloc[idx]))),
                            expected_constraint=f"Employment age >= {min_emp_age} when '{emp_col}' is active/present",
                            validation_rule=f"Minimum Employment Age Constraint ({age_col} >= {min_emp_age})",
                            reason=f"Row {idx + 1}: '{age_col}' = {_clean_num(float(age_num.iloc[idx]))} is below employment minimum {min_emp_age} for populated '{emp_col}'.",
                            suggested_strategy="manual_review",
                            suggested_value="Manual HR age verification required",
                            confidence=0.93,
                        )

    # Aggregate AgentFindings grouped by (column_name, validation_category) for Agent Findings tab
    grouped_for_findings: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for item in invalid_findings:
        grouped_for_findings.setdefault((item["column_name"], item["validation_category"]), []).append(item)

    for (col_name, v_cat), items in grouped_for_findings.items():
        row_nums = [i["row_number"] for i in items]
        agent_findings.append(
            {
                "agent_name": "invalid_value",
                "issue_type": f"invalid_{v_cat}",
                "severity": "High" if any(i["severity"] == "High" for i in items) else "Medium",
                "column_name": col_name,
                "row_number": row_nums[0] if len(row_nums) == 1 else None,
                "affected_count": len(items),
                "affected_percentage": round((len(items) / total_rows) * 100.0, 2),
                "observed_value": items[0]["original_value"],
                "score_or_metric": float(len(items)),
                "title": f"{v_cat.replace('_', ' ').title()} violation(s) in '{col_name}' ({len(items)})",
                "description": items[0]["reason"],
                "recommendation": f"Review {len(items)} {v_cat.replace('_', ' ')} violation(s) in '{col_name}' and choose an approved action.",
                "details": {
                    "validation_category": v_cat,
                    "finding_classification": items[0].get("finding_classification", "invalid"),
                    "validation_rule": items[0]["validation_rule"],
                    "expected_constraint": items[0]["expected_constraint"],
                    "row_numbers": row_nums[:100],
                    "category": (
                        "Uncertain finding (needs review)"
                        if items[0].get("finding_classification") == "uncertain"
                        else "Confirmed rule violation"
                    ),
                },
            }
        )

    total_invalid = len(invalid_findings)
    return {
        "total_invalid_values": total_invalid,
        "classification_counts": classification_counts,
        "uncertain_findings": [f for f in invalid_findings if f.get("finding_classification") == "uncertain"],
        "summary_by_category": category_counts,
        "invalid_findings": invalid_findings,
        "affected_rows": sorted(affected_rows),
        "affected_row_count": len(affected_rows),
        "rule_config_used": rules,
        "findings": agent_findings,
        "summary": (
            f"Detected {total_invalid} invalid value(s) across "
            f"{sum(1 for v in category_counts.values() if v > 0)} validation category(ies) "
            f"affecting {len(affected_rows)} row(s)."
            if total_invalid > 0
            else "No range, type, format, domain, business-rule, cross-column, or reference violations detected."
        ),
    }
