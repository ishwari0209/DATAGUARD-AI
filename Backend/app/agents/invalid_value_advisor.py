"""
AI-Assisted Verified Value Advisor for Invalid Value Editing.

Generates evidence-backed, trust-tiered replacement suggestions when a user clicks
Edit on a detected invalid value, without creating duplicate workflows or inventing
missing values:
  - Verified ("Verified Reference"): Exact match against authoritative reference lists.
  - Evidence-Supported ("Dataset Evidence"): Derived from linked valid records or
    deterministic arithmetic/format rules (e.g. total == qty * unit_price, whitespace trim).
  - Inferred ("Deterministic Inference" / "LLM Suggestion"): Plausible domain mapping
    requiring explicit human confirmation; never labeled verified.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from app.agents.column_classifier import classify_all_columns, is_missing_mask
from app.core.config import get_settings

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_LINK_KEY_HINT = re.compile(
    r"(^|_)(customer_id|employee_id|emp_id|user_id|member_id|order_id|email|phone|ssn|account_id)($|_)",
    re.IGNORECASE,
)

# Curated semantic synonyms strictly marked as "inferred" (never "verified")
_DOMAIN_SYNONYMS: Dict[str, List[str]] = {
    "Active": ["working", "employed", "currently employed", "current", "full-time", "full time", "ft", "present", "live"],
    "Inactive": ["disabled", "dormant", "not active", "suspended", "offboarded", "paused"],
    "On Leave": ["leave", "vacation", "pto", "medical leave", "sabbatical", "ooo", "absent"],
    "Terminated": ["resigned", "fired", "exited", "left", "dismissed", "ended", "separated"],
    "Completed": ["done", "paid", "settled", "success", "succeeded", "complete", "finished"],
    "Pending": ["in progress", "awaiting", "processing", "queued", "open"],
    "Failed": ["error", "declined", "rejected", "unsuccessful", "fail"],
    "Male": ["m", "man"],
    "Female": ["f", "woman"],
}


class _GeminiValueAdviceItem(BaseModel):
    proposed_value: str
    reason: str
    confidence: float = Field(default=0.65, ge=0.0, le=1.0)


class _GeminiValueAdvicePayload(BaseModel):
    suggestions: List[_GeminiValueAdviceItem] = Field(default_factory=list)


def _clean_num(val: float) -> Any:
    f = float(val)
    if float(f).is_integer():
        return int(f)
    return round(f, 4)


def _find_linked_record_evidence(
    df: pd.DataFrame,
    row_idx: int,
    target_col: str,
    classifications: Dict[str, Dict[str, Any]],
    value_validator,
) -> List[Dict[str, Any]]:
    """
    Search other rows in the dataset sharing an identifying key (employee_id,
    customer_id, email, phone) that have a valid value for `target_col`.
    """
    if target_col not in df.columns or row_idx < 0 or row_idx >= len(df):
        return []

    link_cols = [
        str(c)
        for c in df.columns
        if str(c) != target_col
        and (
            _LINK_KEY_HINT.search(str(c))
            or classifications.get(str(c), {}).get("semantic_type")
            in {"Identifier (ID)", "Email / Phone"}
        )
    ]

    matches: List[Dict[str, Any]] = []
    seen_vals = set()

    for key_col in link_cols:
        raw_key = df.iloc[row_idx][key_col]
        if pd.isna(raw_key) or not str(raw_key).strip():
            continue
        norm_key = str(raw_key).strip().lower()

        matching_rows: List[int] = []
        valid_candidates: Dict[str, List[int]] = {}
        for j in range(len(df)):
            if j == row_idx:
                continue
            other_key = df.iloc[j][key_col]
            if pd.isna(other_key) or str(other_key).strip().lower() != norm_key:
                continue
            other_val = df.iloc[j][target_col]
            if pd.isna(other_val) or not str(other_val).strip():
                continue
            is_ok, clean_val = value_validator(other_val, j)
            if is_ok:
                matching_rows.append(j + 1)
                valid_candidates.setdefault(str(clean_val), []).append(j + 1)

        if valid_candidates:
            # Prefer unambiguous unanimous/majority value across linked rows
            best_val, best_rows = max(valid_candidates.items(), key=lambda kv: len(kv[1]))
            if best_val not in seen_vals:
                seen_vals.add(best_val)
                matches.append(
                    {
                        "proposed_value": best_val,
                        "key_col": key_col,
                        "key_val": str(raw_key).strip(),
                        "linked_rows": best_rows[:5],
                    }
                )

    return matches


def generate_invalid_value_edit_suggestions(
    df: pd.DataFrame,
    suggestion: Any,
    effective_rules: Dict[str, Any],
    dataset_filename: str = "dataset",
) -> Dict[str, Any]:
    """
    Generate structured, evidence-backed correction options for a single invalid value
    suggestion when a human clicks Edit.
    """
    work_df = df.reset_index(drop=True)
    classifications = classify_all_columns(work_df)
    col_name = str(suggestion.target_column or "")
    row_num = int(suggestion.row_number or 0)
    row_idx = row_num - 1
    ev = dict(suggestion.evidence or {})
    ref_vals = dict(ev.get("reference_values") or {})

    val_cat = ev.get("validation_category") or ref_vals.get("validation_category") or "business_rule"
    val_rule = ev.get("rule_applied") or suggestion.strategy
    expected_constraint = ev.get("expected_constraint") or ref_vals.get("expected_constraint") or ""

    raw_cell = (
        str(work_df.iloc[row_idx][col_name])
        if col_name in work_df.columns and 0 <= row_idx < len(work_df) and pd.notna(work_df.iloc[row_idx][col_name])
        else str(suggestion.original_value or "")
    )

    row_context: Dict[str, Any] = {}
    if 0 <= row_idx < len(work_df):
        for c in list(work_df.columns)[:12]:
            v = work_df.iloc[row_idx][c]
            row_context[str(c)] = None if pd.isna(v) else str(v)

    options: List[Dict[str, Any]] = []
    seen_opts = set()

    def _add_option(
        *,
        proposed_value: str,
        reason: str,
        evidence_text: str,
        source_type: str,
        trust_tier: str,
        confidence: float,
        target_column: Optional[str] = None,
        calculation: Optional[str] = None,
    ) -> None:
        t_col = target_column or col_name
        key = (t_col, proposed_value, source_type)
        if key in seen_opts:
            return
        seen_opts.add(key)
        options.append(
            {
                "option_id": f"opt_{len(options) + 1}",
                "proposed_value": proposed_value,
                "target_column": t_col,
                "action_type": "replace_value",
                "reason": reason,
                "evidence": evidence_text,
                "source_type": source_type,
                "trust_tier": trust_tier,
                "is_verified": trust_tier == "verified",
                "confidence": round(float(confidence), 2),
                "calculation": calculation,
            }
        )

    # -------------------------------------------------------------------------
    # A & E. RANGE / BUSINESS RULE VIOLATIONS (Never auto-suggest mean/median!)
    # -------------------------------------------------------------------------
    if val_cat in ("range", "business_rule", "data_type") and col_name in work_df.columns:
        custom_range = (effective_rules.get("ranges") or {}).get(col_name)

        def _validate_num_candidate(v: Any, _j: int) -> Tuple[bool, Any]:
            try:
                num = float(str(v).strip().replace(",", "").lstrip("$€£₹"))
                if not np.isfinite(num):
                    return False, None
                if custom_range:
                    mn, mx = custom_range.get("min"), custom_range.get("max")
                    gtz = bool(custom_range.get("greater_than_zero", False))
                    if mn is not None and ((gtz and num <= float(mn)) or (not gtz and num < float(mn))):
                        return False, None
                    if mx is not None and num > float(mx):
                        return False, None
                elif "age" in col_name.lower() and (num < 0 or num > 150):
                    return False, None
                elif num < 0:
                    return False, None
                return True, _clean_num(num)
            except Exception:
                return False, None

        # Linked record check (e.g. another row for the same customer_id / employee_id)
        linked = _find_linked_record_evidence(work_df, row_idx, col_name, classifications, _validate_num_candidate)
        for lm in linked:
            _add_option(
                proposed_value=lm["proposed_value"],
                reason=(
                    f"Matching record(s) with {lm['key_col']}='{lm['key_val']}' report a valid "
                    f"'{col_name}' value of {lm['proposed_value']}."
                ),
                evidence_text=f"Derived from linked dataset row(s) {lm['linked_rows']} sharing {lm['key_col']}='{lm['key_val']}'.",
                source_type="Dataset Evidence",
                trust_tier="evidence_supported",
                confidence=0.86,
            )

        # Authoritative reference lookup for this column if configured
        ref_list = (effective_rules.get("reference_lists") or {}).get(col_name) or []
        if ref_list and linked:
            for opt in options:
                if str(opt["proposed_value"]) in {str(x).strip() for x in ref_list}:
                    opt["source_type"] = "Verified Reference"
                    opt["trust_tier"] = "verified"
                    opt["is_verified"] = True
                    opt["confidence"] = 0.96

        # Unambiguous currency symbol cleanup for data_type violations (e.g. "$500" -> "500")
        if val_cat == "data_type":
            cleaned_s = raw_cell.strip().replace(",", "").lstrip("$€£₹")
            ok, norm_num = _validate_num_candidate(cleaned_s, row_idx)
            if ok and re.match(r"^\s*[$€£₹]", raw_cell):
                _add_option(
                    proposed_value=str(norm_num),
                    reason=f"Value '{raw_cell.strip()}' contains currency formatting around numeric {norm_num}.",
                    evidence_text="Unambiguous currency prefix strip without altering numeric magnitude.",
                    source_type="Deterministic Inference",
                    trust_tier="evidence_supported",
                    confidence=0.92,
                )

    # -------------------------------------------------------------------------
    # B & E. CROSS-COLUMN VIOLATIONS (Date order OR Quantity * Unit Price)
    # -------------------------------------------------------------------------
    if val_cat == "cross_column":
        # Check calculated total_amount == quantity * unit_price
        if "quantity" in ref_vals and "unit_price" in ref_vals and "expected_total" in ref_vals:
            q_v = ref_vals["quantity"]
            p_v = ref_vals["unit_price"]
            exp_v = ref_vals["expected_total"]
            _add_option(
                proposed_value=str(exp_v),
                target_column=col_name,
                reason=f"Calculated expected '{col_name}' directly from same-row quantity × unit_price.",
                evidence_text=f"Row arithmetic verification using quantity={q_v} and unit_price={p_v}.",
                source_type="Dataset Evidence",
                trust_tier="evidence_supported",
                confidence=0.94,
                calculation=f"{q_v} × {p_v} = {exp_v}",
            )

        # Check paired date columns (joining_date <= termination_date or start_date <= end_date)
        early_col = ref_vals.get("early_col")
        late_col = ref_vals.get("late_col")
        if early_col and late_col and early_col in work_df.columns and late_col in work_df.columns and 0 <= row_idx < len(work_df):
            early_raw = work_df.iloc[row_idx][early_col]
            late_raw = work_df.iloc[row_idx][late_col]
            row_context["_cross_column_date_pair"] = {
                "early_col": early_col,
                "early_value": None if pd.isna(early_raw) else str(early_raw),
                "late_col": late_col,
                "late_value": None if pd.isna(late_raw) else str(late_raw),
            }

            dt_late_curr = pd.to_datetime(late_raw, errors="coerce", format="mixed")
            dt_early_curr = pd.to_datetime(early_raw, errors="coerce", format="mixed")

            def _valid_early(v: Any, _j: int) -> Tuple[bool, Any]:
                dt = pd.to_datetime(v, errors="coerce", format="mixed")
                if pd.isna(dt) or pd.isna(dt_late_curr) or dt > dt_late_curr:
                    return False, None
                return True, dt.strftime("%Y-%m-%d")

            def _valid_late(v: Any, _j: int) -> Tuple[bool, Any]:
                dt = pd.to_datetime(v, errors="coerce", format="mixed")
                if pd.isna(dt) or pd.isna(dt_early_curr) or dt < dt_early_curr:
                    return False, None
                return True, dt.strftime("%Y-%m-%d")

            for lm in _find_linked_record_evidence(work_df, row_idx, early_col, classifications, _valid_early):
                _add_option(
                    proposed_value=lm["proposed_value"],
                    target_column=early_col,
                    reason=(
                        f"Linked record(s) for {lm['key_col']}='{lm['key_val']}' report '{early_col}' = "
                        f"{lm['proposed_value']}, which satisfies {early_col} <= {late_col}."
                    ),
                    evidence_text=f"Corroborated by linked row(s) {lm['linked_rows']} ({early_col}).",
                    source_type="Dataset Evidence",
                    trust_tier="evidence_supported",
                    confidence=0.87,
                )

            for lm in _find_linked_record_evidence(work_df, row_idx, late_col, classifications, _valid_late):
                _add_option(
                    proposed_value=lm["proposed_value"],
                    target_column=late_col,
                    reason=(
                        f"Linked record(s) for {lm['key_col']}='{lm['key_val']}' report '{late_col}' = "
                        f"{lm['proposed_value']}, which satisfies {early_col} <= {late_col}."
                    ),
                    evidence_text=f"Corroborated by linked row(s) {lm['linked_rows']} ({late_col}).",
                    source_type="Dataset Evidence",
                    trust_tier="evidence_supported",
                    confidence=0.87,
                )

    # -------------------------------------------------------------------------
    # C. FORMAT VIOLATIONS (Safe unambiguous normalization + linked records)
    # -------------------------------------------------------------------------
    if val_cat == "format" and col_name in work_df.columns:
        sub = classifications.get(col_name, {}).get("contact_subtype")

        # 1. Email whitespace cleanup (only if zero characters are invented!)
        if sub == "email" or "email" in col_name.lower():
            collapsed = re.sub(r"\s+", "", raw_cell)
            if collapsed != raw_cell and _EMAIL_RE.match(collapsed):
                _add_option(
                    proposed_value=collapsed,
                    reason="Removed accidental whitespace around email without inventing any characters.",
                    evidence_text=f"Raw value {raw_cell!r} normalizes cleanly to '{collapsed}' matching standard email syntax.",
                    source_type="Dataset Evidence",
                    trust_tier="evidence_supported",
                    confidence=0.95,
                )

            def _valid_email(v: Any, _j: int) -> Tuple[bool, Any]:
                s = str(v).strip()
                return (bool(_EMAIL_RE.match(s)), s)

            for lm in _find_linked_record_evidence(work_df, row_idx, col_name, classifications, _valid_email):
                _add_option(
                    proposed_value=lm["proposed_value"],
                    reason=f"Linked record(s) for {lm['key_col']}='{lm['key_val']}' have valid email '{lm['proposed_value']}'.",
                    evidence_text=f"Derived from linked row(s) {lm['linked_rows']} sharing {lm['key_col']}.",
                    source_type="Dataset Evidence",
                    trust_tier="evidence_supported",
                    confidence=0.88,
                )

        # 2. Phone linked record check or harmless format cleanup when 7-15 digits exist
        elif sub == "phone" or "phone" in col_name.lower():
            alpha = re.findall(r"[A-Za-z]", raw_cell)
            digits = re.sub(r"\D", "", raw_cell)
            if not alpha and 7 <= len(digits) <= 15 and digits != raw_cell.strip():
                custom_rx = (effective_rules.get("format_rules") or {}).get(col_name)
                if not custom_rx or re.match(custom_rx, digits):
                    _add_option(
                        proposed_value=digits,
                        reason=f"Stripped punctuation from '{raw_cell.strip()}' to yield valid {len(digits)}-digit phone number.",
                        evidence_text="Normalized punctuation only; no phone digits were invented.",
                        source_type="Deterministic Inference",
                        trust_tier="evidence_supported",
                        confidence=0.89,
                    )

            def _valid_phone(v: Any, _j: int) -> Tuple[bool, Any]:
                s = str(v).strip()
                d = re.sub(r"\D", "", s)
                return (not re.findall(r"[A-Za-z]", s) and 7 <= len(d) <= 15, s)

            for lm in _find_linked_record_evidence(work_df, row_idx, col_name, classifications, _valid_phone):
                _add_option(
                    proposed_value=lm["proposed_value"],
                    reason=f"Linked record(s) for {lm['key_col']}='{lm['key_val']}' have valid phone '{lm['proposed_value']}'.",
                    evidence_text=f"Derived from linked row(s) {lm['linked_rows']} sharing {lm['key_col']}.",
                    source_type="Dataset Evidence",
                    trust_tier="evidence_supported",
                    confidence=0.88,
                )

        # 3. Postal code Excel .0 cleanup
        elif any(h in col_name.lower() for h in ("zip", "postal", "pincode", "pin_code")):
            trimmed = raw_cell.strip()
            if trimmed.endswith(".0") and trimmed[:-2].isdigit():
                clean_zip = trimmed[:-2]
                _add_option(
                    proposed_value=clean_zip,
                    reason="Removed trailing '.0' float artifact from postal code.",
                    evidence_text=f"'{trimmed}' represents integer ZIP/postal code '{clean_zip}'.",
                    source_type="Deterministic Inference",
                    trust_tier="evidence_supported",
                    confidence=0.93,
                )

    # -------------------------------------------------------------------------
    # D & G. DOMAIN & REFERENCE VIOLATIONS
    # -------------------------------------------------------------------------
    allowed_categories: List[str] = []
    if col_name in (effective_rules.get("domain_rules") or {}):
        allowed_categories = [str(v).strip() for v in effective_rules["domain_rules"][col_name]]
    elif ref_vals.get("approved_values"):
        allowed_categories = [str(v).strip() for v in ref_vals["approved_values"]]

    ai_status = "not_configured"
    if val_cat == "domain" and allowed_categories:
        raw_clean = raw_cell.strip()
        raw_lower = raw_clean.lower()

        # 1. Exact case-insensitive match
        for cat in allowed_categories:
            if cat.lower() == raw_lower and cat != raw_clean:
                _add_option(
                    proposed_value=cat,
                    reason=f"Matches approved category '{cat}' (case normalization only).",
                    evidence_text=f"Approved domain set: {allowed_categories}.",
                    source_type="Deterministic Inference",
                    trust_tier="evidence_supported",
                    confidence=0.93,
                )

        # 2. Semantic synonym / fuzzy similarity (strictly INFERRED, never verified!)
        if not options:
            for cat in allowed_categories:
                syns = _DOMAIN_SYNONYMS.get(cat, [])
                if raw_lower in syns:
                    _add_option(
                        proposed_value=cat,
                        reason=(
                            f"Term '{raw_clean}' commonly denotes '{cat}' in standard HR/status taxonomies, "
                            f"which is an approved category. Requires human confirmation."
                        ),
                        evidence_text=f"Deterministic synonym match against approved set {allowed_categories}.",
                        source_type="Deterministic Inference",
                        trust_tier="inferred",
                        confidence=0.78,
                    )

            # High-similarity fuzzy match (e.g. "Activ" -> "Active", "Inactve" -> "Inactive")
            scored = sorted(
                ((cat, fuzz.token_sort_ratio(raw_lower, cat.lower()) / 100.0) for cat in allowed_categories),
                key=lambda item: item[1],
                reverse=True,
            )
            if scored and scored[0][1] >= 0.70:
                best_cat, sim = scored[0]
                _add_option(
                    proposed_value=best_cat,
                    reason=f"'{raw_clean}' closely resembles approved category '{best_cat}' ({round(sim * 100)}% string similarity).",
                    evidence_text=f"RapidFuzz similarity against approved categories {allowed_categories}.",
                    source_type="Deterministic Inference",
                    trust_tier="inferred",
                    confidence=min(0.84, round(sim * 0.9, 2)),
                )

    if val_cat == "reference":
        ref_list = [
            str(v).strip()
            for v in (
                (effective_rules.get("reference_lists") or {}).get(col_name)
                or ref_vals.get("reference_sample")
                or []
            )
        ]
        if ref_list:
            raw_clean = raw_cell.strip()
            exact_case = [r for r in ref_list if r.lower() == raw_clean.lower()]
            if exact_case:
                _add_option(
                    proposed_value=exact_case[0],
                    reason=f"Exact case-insensitive match found in authoritative '{col_name}' reference list.",
                    evidence_text=f"Verified against configured reference lookup ({len(ref_list)} entries).",
                    source_type="Verified Reference",
                    trust_tier="verified",
                    confidence=0.96,
                )
            else:
                scored_ref = sorted(
                    ((r, fuzz.token_sort_ratio(raw_clean.lower(), r.lower()) / 100.0) for r in ref_list),
                    key=lambda item: item[1],
                    reverse=True,
                )
                if scored_ref and scored_ref[0][1] >= 0.75:
                    _add_option(
                        proposed_value=scored_ref[0][0],
                        reason=f"Fuzzy match against reference list ({round(scored_ref[0][1] * 100)}% similarity). Confirm manually.",
                        evidence_text=f"Closest entry in configured '{col_name}' reference list.",
                        source_type="Deterministic Inference",
                        trust_tier="inferred",
                        confidence=round(scored_ref[0][1] * 0.85, 2),
                    )

    # -------------------------------------------------------------------------
    # E. DETERMINISTIC RULE-BASED CANONICAL RECOVERY (non-ID/contact only)
    # -------------------------------------------------------------------------
    col_sem_type = classifications.get(col_name, {}).get("semantic_type")
    if col_sem_type not in {"Identifier (ID)", "Email / Phone"}:
        cand_canon = ref_vals.get("candidate_canonical")
        if cand_canon and str(cand_canon) != raw_cell.strip():
            ev_type = str(ref_vals.get("evidence_type") or "")
            is_rule_norm = ev_type == "punctuation_noise_variant" or ref_vals.get("correction_basis") == "rule_based_recovery"
            _add_option(
                proposed_value=str(cand_canon),
                reason=f"Normalized '{raw_cell.strip()}' to canonical column value '{cand_canon}'.",
                evidence_text=f"Rule/similarity recovery ({ref_vals.get('correction_method', ev_type or 'canonical_match')}).",
                source_type="Deterministic Inference",
                trust_tier="evidence_supported" if is_rule_norm else "inferred",
                confidence=0.92 if is_rule_norm else 0.82,
            )

    # -------------------------------------------------------------------------
    # Optional Gemini LLM Contextual Suggestion (strictly tagged "inferred", never "verified")
    # -------------------------------------------------------------------------
    settings = get_settings()
    api_key = (settings.GEMINI_API_KEY or "").strip()
    if api_key and not any(o["trust_tier"] in ("verified", "evidence_supported") for o in options):
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            prompt = (
                f"You are DataGuard AI's Invalid Value Advisor for dataset '{dataset_filename}'.\n"
                f"Column: {col_name}, Validation Category: {val_cat}, Rule: {val_rule}\n"
                f"Original invalid value: {raw_cell.strip()}\n"
                + (f"Approved categories: {json.dumps(allowed_categories)}\n" if allowed_categories else "")
                + "STRICT SAFETY RULES:\n"
                "1. NEVER invent missing people data (ages, emails, phone numbers, dates).\n"
                "2. ONLY suggest a replacement if unambiguously supported by approved categories or safe formatting.\n"
                "3. If no reliable fix exists, return {\"suggestions\": []}.\n"
                'Return ONLY JSON: {"suggestions": [{"proposed_value": "...", "reason": "...", "confidence": 0.7}]}'
            )
            resp = client.models.generate_content(
                model=settings.GEMINI_MODEL or "gemini-2.5-flash",
                contents=prompt,
            )
            raw_json = (resp.text or "").strip()
            if raw_json.startswith("```"):
                raw_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_json, flags=re.DOTALL).strip()
            parsed_llm = _GeminiValueAdvicePayload.model_validate_json(raw_json)
            ai_status = "active"
            for item in parsed_llm.suggestions[:2]:
                cand = item.proposed_value.strip()
                if not cand:
                    continue
                if allowed_categories and cand not in allowed_categories:
                    continue
                _add_option(
                    proposed_value=cand,
                    reason=item.reason.strip(),
                    evidence_text="Suggested by Gemini contextual analysis (unverified inference; requires human approval).",
                    source_type="LLM Suggestion",
                    trust_tier="inferred",
                    confidence=min(0.80, float(item.confidence)),
                )
        except Exception:
            ai_status = "fallback_on_error"

    has_verified = any(o["trust_tier"] in ("verified", "evidence_supported") for o in options)
    fallback_msg: Optional[str] = None
    if not options:
        fallback_msg = (
            "No verified correction available. Please enter a value manually or set the value to null."
        )
    elif not has_verified:
        fallback_msg = (
            "Only inferred suggestions are available (not independently verified). "
            "Verify carefully, enter a value manually, or set the value to null."
        )

    return {
        "suggestion_id": int(suggestion.id),
        "column_name": col_name,
        "row_number": row_num,
        "original_value": str(suggestion.original_value or raw_cell),
        "validation_category": val_cat,
        "validation_rule": val_rule,
        "expected_constraint": expected_constraint,
        "has_verified_suggestion": has_verified,
        "fallback_message": fallback_msg,
        "ai_status": ai_status,
        "suggestions": options,
        "allowed_categories": allowed_categories,
        "row_context": row_context,
    }
