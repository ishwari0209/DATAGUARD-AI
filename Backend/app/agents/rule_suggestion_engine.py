"""
AI-Assisted Validation Rule Suggestion & Compilation Engine.

Inspects uploaded datasets using column names, Pandas dtypes, semantic column types,
sample values, cardinality, min/max, distribution shape, missing %, observed formats,
and cross-column relationships to recommend evidence-based validation rules.

Supports optional Google Gemini enrichment (via google-genai) with automatic
deterministic Python/Pandas inference fallback when API key is missing or fails.
Never executes newly suggested rules without explicit human approval and never
fabricates trusted reference lists or arbitrary constraints.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from app.agents.column_classifier import classify_all_columns, is_missing_mask
from app.core.config import get_settings

_AGE_HINT = re.compile(r"(^|_)(age|customer_age|user_age|employee_age)($|_)", re.IGNORECASE)
_QTY_HINT = re.compile(r"(^|_)(qty|quantity)($|_)", re.IGNORECASE)
_PCT_HINT = re.compile(r"(^|_)(pct|percent|percentage|discount_pct|commission_pct)($|_)", re.IGNORECASE)
_MONEY_HINT = re.compile(
    r"(^|_)(salary|income|price|unit_price|cost|amount|purchase_amount|total|total_amount|revenue|balance|spend|fee|tax|discount)($|_)",
    re.IGNORECASE,
)
_POSTAL_HINT = re.compile(r"(^|_)(zip|zipcode|postal|postal_code|pincode|pin_code)($|_)", re.IGNORECASE)


class _GeminiRuleRefinement(BaseModel):
    index: int
    explanation: str
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class _GeminiExtraRule(BaseModel):
    column_name: str
    rule_type: str
    rule_name: str
    rule_definition: Dict[str, Any] = Field(default_factory=dict)
    explanation: str
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)


class _GeminiRulesPayload(BaseModel):
    refinements: List[_GeminiRuleRefinement] = Field(default_factory=list)
    additional_rules: List[_GeminiExtraRule] = Field(default_factory=list)


def _clean_num(val: float) -> Any:
    f = float(val)
    if float(f).is_integer():
        return int(f)
    return round(f, 4)


def profile_dataset_columns(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Build detailed column metadata for UI dropdowns and AI rule inspection."""
    work_df = df.reset_index(drop=True)
    classifications = classify_all_columns(work_df)
    items: List[Dict[str, Any]] = []

    for col in work_df.columns:
        col_name = str(col)
        series = work_df[col]
        miss_mask = is_missing_mask(series)
        valid = series[~miss_mask]
        sample_strs = [str(v).strip() for v in valid.head(5).tolist()]
        sem = classifications.get(col_name, {}).get("semantic_type", "Categorical")
        dtype_label = "numeric" if sem == "Numerical" else "datetime" if sem == "Date / DateTime" else "boolean" if sem == "Boolean" else "text"

        items.append(
            {
                "name": col_name,
                "dtype": dtype_label,
                "pandas_dtype": str(series.dtype),
                "semantic_type": sem,
                "missing_count": int(miss_mask.sum()),
                "unique_count": int(valid.nunique()) if not valid.empty else 0,
                "sample_values": sample_strs,
            }
        )
    return items


def generate_rule_suggestions(
    df: pd.DataFrame,
    filename: str = "dataset",
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Generate evidence-based validation rule suggestions for a dataset.
    Uses Gemini AI when configured and falls back deterministically to Python heuristics.
    Returns (suggestions_list, ai_status).
    """
    work_df = df.reset_index(drop=True)
    total_rows = max(1, int(len(work_df)))
    cols = [str(c) for c in work_df.columns]
    classifications = classify_all_columns(work_df)

    col_summaries: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []
    seen_col_type: set = set()

    def _add_candidate(item: Dict[str, Any]) -> None:
        k = (item["column_name"], item["rule_type"])
        if k not in seen_col_type:
            seen_col_type.add(k)
            candidates.append(item)

    for col_name in cols:
        series = work_df[col_name]
        cls = classifications[col_name]
        sem_type = cls["semantic_type"]
        subtype = cls.get("contact_subtype")
        miss_mask = is_missing_mask(series)
        miss_count = int(miss_mask.sum())
        miss_pct = round((miss_count / total_rows) * 100.0, 2)
        valid = series[~miss_mask]
        valid_count = int(len(valid))
        nunique = int(valid.nunique()) if valid_count > 0 else 0
        samples = [str(v).strip() for v in valid.head(5).tolist()]

        summary_entry: Dict[str, Any] = {
            "column_name": col_name,
            "pandas_dtype": str(series.dtype),
            "semantic_type": sem_type,
            "valid_count": valid_count,
            "missing_percentage": miss_pct,
            "unique_count": nunique,
            "sample_values": samples,
        }

        if sem_type == "Numerical":
            num_vals = pd.to_numeric(
                valid.astype(str).str.strip().str.replace(",", "", regex=False).str.lstrip("$€£₹"),
                errors="coerce",
            ).dropna()
            if not num_vals.empty:
                min_v = _clean_num(float(num_vals.min()))
                max_v = _clean_num(float(num_vals.max()))
                med_v = _clean_num(float(num_vals.median()))
                skew_v = round(float(num_vals.skew()), 3) if len(num_vals) >= 3 and float(num_vals.std()) > 0 else 0.0
                summary_entry.update({"min": min_v, "max": max_v, "median": med_v, "skewness": skew_v})

                if _AGE_HINT.search(col_name):
                    _add_candidate(
                        {
                            "column_name": col_name,
                            "rule_type": "range",
                            "rule_name": f"Plausible Age Range ({col_name})",
                            "rule_definition": {"min": 0, "max": 120, "greater_than_zero": False},
                            "explanation": (
                                f"Column '{col_name}' represents age (observed range [{min_v}, {max_v}], "
                                f"median {med_v}, n={len(num_vals)}). Suggesting standard age bounds [0, 120] for human confirmation."
                            ),
                            "evidence": summary_entry,
                            "confidence": 0.90,
                            "suggestion_source": "Python Heuristics",
                        }
                    )
                elif _PCT_HINT.search(col_name):
                    rule_type = "business_rule" if "discount" in col_name.lower() else "range"
                    defn = (
                        {"max_discount_pct": 100}
                        if rule_type == "business_rule"
                        else {"min": 0, "max": 100, "greater_than_zero": False}
                    )
                    _add_candidate(
                        {
                            "column_name": col_name,
                            "rule_type": rule_type,
                            "rule_name": f"Percentage / Discount Limit ({col_name})",
                            "rule_definition": defn,
                            "explanation": (
                                f"Column '{col_name}' appears percentage-based (observed [{min_v}, {max_v}]). "
                                f"Suggesting [0, 100] limit."
                            ),
                            "evidence": summary_entry,
                            "confidence": 0.88,
                            "suggestion_source": "Python Heuristics",
                        }
                    )
                elif _QTY_HINT.search(col_name):
                    pos_share = float((num_vals > 0).mean())
                    _add_candidate(
                        {
                            "column_name": col_name,
                            "rule_type": "business_rule",
                            "rule_name": f"Quantity Positive Rule ({col_name})",
                            "rule_definition": {"require_positive_quantity": pos_share >= 0.8},
                            "explanation": (
                                f"Column '{col_name}' has {round(pos_share * 100, 1)}% positive values "
                                f"(observed [{min_v}, {max_v}]). Suggesting positive quantity constraint (> 0)."
                            ),
                            "evidence": summary_entry,
                            "confidence": 0.84 if pos_share >= 0.8 else 0.65,
                            "suggestion_source": "Python Heuristics",
                        }
                    )
                elif _MONEY_HINT.search(col_name):
                    _add_candidate(
                        {
                            "column_name": col_name,
                            "rule_type": "range",
                            "rule_name": f"Non-Negative Constraint ({col_name})",
                            "rule_definition": {"min": 0, "max": None, "greater_than_zero": False},
                            "explanation": (
                                f"Monetary/quantity measure '{col_name}' (observed [{min_v}, {max_v}], median {med_v}) "
                                f"typically cannot be negative."
                            ),
                            "evidence": summary_entry,
                            "confidence": 0.90,
                            "suggestion_source": "Python Heuristics",
                        }
                    )
                elif float(num_vals.min()) >= 0 and len(num_vals) >= 8:
                    _add_candidate(
                        {
                            "column_name": col_name,
                            "rule_type": "range",
                            "rule_name": f"Observed Non-Negative Lower Bound ({col_name})",
                            "rule_definition": {"min": 0, "max": None, "greater_than_zero": False},
                            "explanation": (
                                f"All {len(num_vals)} observed values in '{col_name}' are >= 0 (min={min_v}, max={max_v}). "
                                f"Confirm whether negative values should be rejected."
                            ),
                            "evidence": summary_entry,
                            "confidence": 0.66,
                            "suggestion_source": "Python Heuristics",
                        }
                    )

        elif sem_type == "Email / Phone":
            if subtype == "email":
                _add_candidate(
                    {
                        "column_name": col_name,
                        "rule_type": "format",
                        "rule_name": f"Email Format Validation ({col_name})",
                        "rule_definition": {
                            "format_kind": "email",
                            "regex": r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$",
                        },
                        "explanation": f"Column '{col_name}' contains email addresses (e.g., {samples[:2]}). Enforce standard email syntax.",
                        "evidence": summary_entry,
                        "confidence": 0.95,
                        "suggestion_source": "Python Heuristics",
                    }
                )
            elif subtype == "phone":
                _add_candidate(
                    {
                        "column_name": col_name,
                        "rule_type": "format",
                        "rule_name": f"Phone Format Validation ({col_name})",
                        "rule_definition": {
                            "format_kind": "phone",
                            "regex": r"^(?:\+?\d[\d\s\-().]{5,18}\d)$",
                        },
                        "explanation": f"Column '{col_name}' contains phone numbers (e.g., {samples[:2]}). Verify 7–15 digit phone format.",
                        "evidence": summary_entry,
                        "confidence": 0.92,
                        "suggestion_source": "Python Heuristics",
                    }
                )

        elif _POSTAL_HINT.search(col_name):
            _add_candidate(
                {
                    "column_name": col_name,
                    "rule_type": "format",
                    "rule_name": f"Postal Code Format ({col_name})",
                    "rule_definition": {
                        "format_kind": "postal",
                        "regex": r"^(?:\d{5}(?:-\d{4})?|\d{6})$",
                    },
                    "explanation": f"Column '{col_name}' appears to store postal/ZIP codes (e.g., {samples[:2]}).",
                    "evidence": summary_entry,
                    "confidence": 0.87,
                    "suggestion_source": "Python Heuristics",
                }
            )

        elif sem_type == "Categorical" and 2 <= nunique <= 12 and valid_count >= 3:
            observed_cats = sorted({str(v).strip() for v in valid.tolist() if str(v).strip()})
            summary_entry["observed_categories"] = observed_cats
            _add_candidate(
                {
                    "column_name": col_name,
                    "rule_type": "domain",
                    "rule_name": f"Approved Categories Check ({col_name})",
                    "rule_definition": {"allowed_values": observed_cats},
                    "explanation": (
                        f"Observed {len(observed_cats)} distinct category values in '{col_name}': {observed_cats}. "
                        f"Requires human confirmation before enforcing—observed values may include typos or unexpected labels."
                    ),
                    "evidence": summary_entry,
                    "confidence": 0.72,
                    "suggestion_source": "Python Heuristics",
                }
            )

        col_summaries.append(summary_entry)

    # Cross-column relationships
    lower_map = {c.lower(): c for c in cols}
    if ("start_date" in lower_map and "end_date" in lower_map) or (
        "joining_date" in lower_map and "termination_date" in lower_map
    ):
        c_early = lower_map.get("start_date") or lower_map.get("joining_date")
        c_late = lower_map.get("end_date") or lower_map.get("termination_date")
        _add_candidate(
            {
                "column_name": c_late,
                "rule_type": "cross_column",
                "rule_name": f"Chronological Order ({c_early} <= {c_late})",
                "rule_definition": {"check_date_order": True, "columns": [c_early, c_late]},
                "explanation": f"Paired temporal columns '{c_early}' and '{c_late}' detected. Ensure '{c_late}' never precedes '{c_early}'.",
                "evidence": {"columns": [c_early, c_late]},
                "confidence": 0.93,
                "suggestion_source": "Python Heuristics",
            }
        )

    if (
        any(k in lower_map for k in ("quantity", "qty"))
        and any(k in lower_map for k in ("unit_price", "price_per_unit"))
        and any(k in lower_map for k in ("total_amount", "line_total", "total_price"))
    ):
        qty_c = lower_map.get("quantity") or lower_map.get("qty")
        price_c = lower_map.get("unit_price") or lower_map.get("price_per_unit")
        tot_c = lower_map.get("total_amount") or lower_map.get("line_total") or lower_map.get("total_price")
        _add_candidate(
            {
                "column_name": tot_c,
                "rule_type": "cross_column",
                "rule_name": f"Line-Total Agreement ({tot_c} == {qty_c} × {price_c})",
                "rule_definition": {"check_total_amount_equation": True, "tolerance": 0.05, "columns": [qty_c, price_c, tot_c]},
                "explanation": f"Order columns '{qty_c}', '{price_c}', and '{tot_c}' detected. Enforce '{tot_c} ≈ {qty_c} × {price_c}'.",
                "evidence": {"columns": [qty_c, price_c, tot_c]},
                "confidence": 0.91,
                "suggestion_source": "Python Heuristics",
            }
        )

    # Optional Gemini LLM refinement (never invents stats or columns)
    settings = get_settings()
    api_key = (settings.GEMINI_API_KEY or "").strip()
    if not api_key:
        return candidates, "not_configured"

    try:
        from google import genai
    except Exception:
        return candidates, "sdk_unavailable"

    minimized_candidates = [
        {
            "index": i,
            "column_name": c["column_name"],
            "rule_type": c["rule_type"],
            "rule_name": c["rule_name"],
            "rule_definition": c["rule_definition"],
            "explanation": c["explanation"],
            "confidence": c["confidence"],
        }
        for i, c in enumerate(candidates[:15])
    ]

    prompt = (
        f"You are DataGuard AI's Validation Rule Advisor inspecting dataset schema '{filename}'.\n"
        "Review the column profiles and heuristic validation rule candidates below.\n"
        "RULES:\n"
        "1. NEVER invent statistics, external reference lists, or non-existent column names.\n"
        "2. Do not claim observed categories are guaranteed approved domain values—note human review is required.\n"
        "3. Return ONLY valid JSON matching:\n"
        '{"refinements": [{"index": 0, "explanation": "concise rationale citing actual observed bounds/samples", "confidence": 0.9}], "additional_rules": []}\n\n'
        f"Column profiles: {json.dumps(col_summaries[:20])}\n"
        f"Rule candidates: {json.dumps(minimized_candidates)}"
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

        parsed = _GeminiRulesPayload.model_validate_json(raw_text)
        valid_col_set = set(cols)

        for ref in parsed.refinements:
            if 0 <= ref.index < len(candidates):
                candidates[ref.index]["explanation"] = ref.explanation.strip()
                if ref.confidence is not None:
                    candidates[ref.index]["confidence"] = round(float(ref.confidence), 2)
                candidates[ref.index]["suggestion_source"] = "AI Suggested (Gemini)"

        for extra in parsed.additional_rules:
            if extra.column_name in valid_col_set and extra.rule_type in {
                "range",
                "format",
                "domain",
                "business_rule",
                "cross_column",
            }:
                _add_candidate(
                    {
                        "column_name": extra.column_name,
                        "rule_type": extra.rule_type,
                        "rule_name": extra.rule_name[:255],
                        "rule_definition": extra.rule_definition,
                        "explanation": extra.explanation.strip(),
                        "evidence": {"generated_from_schema_profile": True},
                        "confidence": round(float(extra.confidence), 2),
                        "suggestion_source": "AI Suggested (Gemini)",
                    }
                )

        # Mark untouched deterministic candidates only as Python Heuristics unless Gemini refined them
        return candidates, "active"
    except Exception:
        return candidates, "fallback_on_error"


def compile_approved_validation_rules(db_rules: List[Any]) -> Dict[str, Any]:
    """
    Compile ONLY user-approved DatasetValidationRule rows into the structured
    validation_rules payload accepted by run_invalid_value_agent.
    Pending, rejected, and disabled rules are excluded.
    """
    compiled: Dict[str, Any] = {
        "ranges": {},
        "domain_rules": {},
        "format_rules": {},
        "reference_lists": {},
        "business_rules": {},
        "cross_column_rules": {},
    }

    for rule in db_rules:
        if getattr(rule, "status", None) != "approved":
            continue
        col = str(rule.column_name)
        r_type = rule.rule_type
        defn = dict(rule.rule_definition or {})

        if r_type == "range":
            compiled["ranges"][col] = {
                "min": defn.get("min"),
                "max": defn.get("max"),
                "greater_than_zero": bool(defn.get("greater_than_zero", False)),
            }
        elif r_type == "domain":
            vals = defn.get("allowed_values") or []
            if vals:
                compiled["domain_rules"][col] = [str(v) for v in vals]
        elif r_type == "format":
            regex = defn.get("regex")
            if regex:
                compiled["format_rules"][col] = str(regex)
        elif r_type == "reference":
            ref_vals = defn.get("reference_values") or []
            if ref_vals:
                compiled["reference_lists"][col] = ref_vals
        elif r_type == "business_rule":
            compiled["business_rules"].update(defn)
        elif r_type == "cross_column":
            compiled["cross_column_rules"].update(defn)

    return compiled
