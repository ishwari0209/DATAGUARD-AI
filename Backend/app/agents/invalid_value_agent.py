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
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from app.agents.column_classifier import classify_all_columns, is_missing_mask

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_POSTAL_RE = re.compile(r"^(?:\d{5}(?:-\d{4})?|\d{6})$")
_POSTAL_COL_HINT = re.compile(r"(^|_)(zip|zipcode|postal|postal_code|pincode|pin_code)($|_)", re.IGNORECASE)
_AGE_COL_HINT = re.compile(r"(^|_)(age|customer_age|user_age|employee_age)($|_)", re.IGNORECASE)
_SALARY_MONETARY_HINT = re.compile(
    r"(^|_)(salary|income|price|unit_price|cost|amount|purchase_amount|total|total_amount|revenue|balance|spend|fee|tax|discount|qty|quantity|duration|years)($|_)",
    re.IGNORECASE,
)
_PCT_COL_HINT = re.compile(r"(^|_)(pct|percent|percentage|discount_pct|commission_pct)($|_)", re.IGNORECASE)
_BOOL_ALLOWED = {"true", "false", "yes", "no", "y", "n", "t", "f", "0", "1", "0.0", "1.0"}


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


def _find_col(df_cols: List[str], candidates: Tuple[str, ...]) -> Optional[str]:
    lower_map = {c.lower(): c for c in df_cols}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def run_invalid_value_agent(
    df: pd.DataFrame,
    validation_rules: Optional[Dict[str, Any]] = None,
    corrected_cells_history: Optional[List[Dict[str, Any]]] = None,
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

    imputed_rows_by_col: Dict[str, Set[int]] = {}
    for entry in corrected_cells_history or []:
        if entry.get("action_type") == "impute_value" and entry.get("column") and entry.get("row_number"):
            imputed_rows_by_col.setdefault(str(entry["column"]), set()).add(int(entry["row_number"]))

    invalid_findings: List[Dict[str, Any]] = []
    agent_findings: List[Dict[str, Any]] = []
    affected_rows: Set[int] = set()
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
    ) -> None:
        key = (row_number, col_name, validation_category)
        if key in seen_cell_rule:
            return
        seen_cell_rule.add(key)
        affected_rows.add(row_number)
        category_counts[validation_category] = category_counts.get(validation_category, 0) + 1
        invalid_findings.append(
            {
                "validation_category": validation_category,
                "column_name": col_name,
                "row_number": row_number,
                "original_value": original_value,
                "expected_constraint": expected_constraint,
                "validation_rule": validation_rule,
                "reason": reason,
                "severity": severity,
                "suggested_strategy": suggested_strategy,
                "suggested_value": suggested_value,
                "reference_stats": reference_stats or {},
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
        excluded_imp_idx = {r - 1 for r in imputed_rows_by_col.get(col, set())}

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
            for idx in range(len(work_df)):
                if miss_mask.iloc[idx]:
                    continue
                s_val = str(series.iloc[idx]).strip()
                if s_val.endswith(".0") and s_val[:-2].isdigit():
                    s_val = s_val[:-2]
                if not _POSTAL_RE.match(s_val):
                    _record_finding(
                        validation_category="format",
                        col_name=col,
                        row_number=idx + 1,
                        original_value=str(series.iloc[idx]).strip(),
                        expected_constraint="5-digit ZIP (12345), ZIP+4, or 6-digit postal code",
                        validation_rule="Standard Postal / ZIP Code Format",
                        reason=f"Postal code '{s_val}' in '{col}' (row {idx + 1}) fails standard postal length/digit checks.",
                        suggested_strategy="manual_review",
                        suggested_value="Manual review required (invalid postal code)",
                        confidence=0.90,
                    )

        # --- B. DATA TYPE VALIDATION ---
        is_expected_numeric = sem_type == "Numerical" or bool(_AGE_COL_HINT.search(col) or _SALARY_MONETARY_HINT.search(col) or _PCT_COL_HINT.search(col))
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
                        reason=f"Non-numeric value '{raw_s}' found in numerical field '{col}' at row {idx + 1}. Set to missing or correct manually.",
                        suggested_strategy="set_missing",
                        suggested_value="[Set to Missing]",
                        confidence=0.92,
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
                        confidence=0.95,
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
                        _record_finding(
                            validation_category="range",
                            col_name=col,
                            row_number=idx + 1,
                            original_value=str(_clean_num(f_val)),
                            expected_constraint=f"Allowed range {bound_desc}",
                            validation_rule=f"Configured Range Validation ('{col}' in {bound_desc})",
                            reason=f"Value {_clean_num(f_val)} in '{col}' (row {idx + 1}) falls outside configured range {bound_desc}.",
                            suggested_strategy="manual_review",
                            suggested_value="Manual review required (out of range)",
                            reference_stats={"min_bound": min_b, "max_bound": max_b},
                            confidence=0.95,
                        )
            else:
                # Built-in domain defaults (age bounds, percentage [0,100], non-negative business amounts, positive qty)
                if _AGE_COL_HINT.search(col):
                    age_max = float(rules["business_rules"]["default_age_max"])
                    for idx in range(len(work_df)):
                        val = num_series.iloc[idx]
                        if pd.isna(val) or not np.isfinite(float(val)):
                            continue
                        f_val = float(val)
                        if f_val < 0 or f_val > age_max:
                            _record_finding(
                                validation_category="range",
                                col_name=col,
                                row_number=idx + 1,
                                original_value=str(_clean_num(f_val)),
                                expected_constraint=f"Valid human age [0, {_clean_num(age_max)}]",
                                validation_rule=f"Configured Age Range Rule (0 <= '{col}' <= {_clean_num(age_max)})",
                                reason=f"Age value {_clean_num(f_val)} in '{col}' (row {idx + 1}) violates valid age range [0, {_clean_num(age_max)}]. Requires manual review rather than blind imputation.",
                                suggested_strategy="manual_review",
                                suggested_value="Manual review required (invalid age)",
                                reference_stats={"min_bound": 0, "max_bound": age_max},
                                confidence=0.95,
                            )
                elif _PCT_COL_HINT.search(col):
                    max_disc = float(rules["business_rules"].get("max_discount_pct") or 100.0)
                    upper = min(100.0, max_disc) if "discount" in col.lower() else 100.0
                    for idx in range(len(work_df)):
                        val = num_series.iloc[idx]
                        if pd.isna(val) or not np.isfinite(float(val)):
                            continue
                        f_val = float(val)
                        if f_val < 0 or f_val > upper:
                            _record_finding(
                                validation_category="business_rule" if "discount" in col.lower() else "range",
                                col_name=col,
                                row_number=idx + 1,
                                original_value=str(_clean_num(f_val)),
                                expected_constraint=f"Allowed range [0, {_clean_num(upper)}]",
                                validation_rule=f"Percentage / Discount Limit Rule ('{col}' in [0, {_clean_num(upper)}])",
                                reason=f"Value {_clean_num(f_val)} in '{col}' (row {idx + 1}) violates percentage/discount limit [0, {_clean_num(upper)}].",
                                suggested_strategy="manual_review",
                                suggested_value="Manual review required (limit exceeded)",
                                confidence=0.94,
                            )
                elif _SALARY_MONETARY_HINT.search(col):
                    req_pos_qty = bool(rules["business_rules"]["require_positive_quantity"]) and col.lower() in {"qty", "quantity"}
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

                            # Monetary/purchase amount non-negative violation with valid non-neg median available
                            use_median_prop = (f_val < 0 and nn_count >= 3 and nn_med is not None)
                            _record_finding(
                                validation_category="business_rule",
                                col_name=col,
                                row_number=idx + 1,
                                original_value=str(_clean_num(f_val)),
                                expected_constraint=f"{col} > 0" if req_pos_qty else f"{col} >= 0",
                                validation_rule=f"Configured Non-Negative Business Rule ('{col}' >= 0)" if not req_pos_qty else f"Positive Quantity Rule ('{col}' > 0)",
                                reason=(
                                    f"Value '{_clean_num(f_val)}' in '{col}' (row {idx + 1}) violates the configured business rule "
                                    f"that '{col}' {'must be positive' if req_pos_qty else 'cannot be negative'}."
                                ),
                                suggested_strategy="replace_value" if use_median_prop else "manual_review",
                                suggested_value=str(nn_med) if use_median_prop else "Manual review required",
                                reference_stats={
                                    "valid_non_negative_count": nn_count,
                                    "non_negative_median": nn_med,
                                    "non_negative_mean": nn_mean,
                                    "valid_min": nn_min,
                                    "valid_max": nn_max,
                                },
                                confidence=0.88 if nn_count >= 3 else 0.90,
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
                    "validation_rule": items[0]["validation_rule"],
                    "expected_constraint": items[0]["expected_constraint"],
                    "row_numbers": row_nums[:100],
                    "category": "Confirmed rule violation",
                },
            }
        )

    total_invalid = len(invalid_findings)
    return {
        "total_invalid_values": total_invalid,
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
