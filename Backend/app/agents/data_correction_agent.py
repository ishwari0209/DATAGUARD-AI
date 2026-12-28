import re
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from app.agents.column_classifier import (
    classify_all_columns,
    compute_strategy_outcome,
)
from app.agents.correction_evidence import (
    build_anomaly_evidence,
    build_date_normalization_evidence,
    build_duplicate_evidence,
    build_intelligent_duplicate_evidence,
    build_intelligent_missing_evidence,
    build_invalid_negative_evidence,
    build_invalid_value_evidence,
    build_missing_categorical_evidence,
    build_missing_numeric_evidence,
    build_text_standardization_evidence,
    compute_categorical_stats,
    compute_numeric_stats,
    enrich_suggestions_with_gemini,
)
from app.agents.invalid_value_agent import run_invalid_value_agent
from app.schemas.analysis import CorrectionEvidence

DATE_COL_HINT = re.compile(r"(date|time|dob|birth|created|updated|joined|day|month)", re.IGNORECASE)
NON_NEGATIVE_COL_HINT = re.compile(
    r"(^|_)(age|price|cost|amount|revenue|salary|income|qty|quantity|count|total|balance|duration|years)($|_)",
    re.IGNORECASE,
)

ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
YEAR_FIRST_RE = re.compile(r"^(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})$")
NUMERIC_SLASH_DASH_RE = re.compile(r"^(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})$")
ALPHA_MONTH_RE = re.compile(r"[A-Za-z]{3,}")


def _validate_suggestion_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate structured evidence via Pydantic before returning."""
    ev = CorrectionEvidence.model_validate(payload["evidence"])
    payload["evidence"] = ev.model_dump()
    payload["explanation"] = ev.explanation
    payload["explanation_source"] = ev.explanation_source
    return payload


def _classify_date_token(raw_val: str) -> Tuple[str, Optional[str], str]:
    """
    Classify a non-ISO date string without silently guessing ambiguous DD/MM vs MM/DD.
    Returns (kind, iso_str_or_none, basis).
    """
    val = raw_val.strip()
    if ISO_DATE_RE.match(val):
        try:
            dt = datetime.strptime(val, "%Y-%m-%d")
            return "iso", dt.strftime("%Y-%m-%d"), "Already ISO 8601"
        except ValueError:
            return "invalid", None, "Invalid calendar date"

    m_y = YEAR_FIRST_RE.match(val)
    if m_y:
        y, mo, d = int(m_y.group(1)), int(m_y.group(2)), int(m_y.group(3))
        try:
            dt = datetime(y, mo, d)
            return "unambiguous", dt.strftime("%Y-%m-%d"), "Year-first YYYY/MM/DD structure"
        except ValueError:
            return "invalid", None, "Invalid year-first calendar date"

    if ALPHA_MONTH_RE.search(val):
        parsed = pd.to_datetime(val, errors="coerce")
        if pd.notna(parsed):
            return "unambiguous", parsed.strftime("%Y-%m-%d"), "Explicit named month"
        return "invalid", None, "Unparseable named-month date"

    m_num = NUMERIC_SLASH_DASH_RE.match(val)
    if m_num:
        p1, p2, y = int(m_num.group(1)), int(m_num.group(2)), int(m_num.group(3))
        if p1 > 12 and 1 <= p2 <= 12:
            try:
                dt = datetime(y, p2, p1)
                return "unambiguous", dt.strftime("%Y-%m-%d"), "First component > 12 (DD/MM/YYYY)"
            except ValueError:
                return "invalid", None, "Invalid DD/MM/YYYY calendar date"
        if p2 > 12 and 1 <= p1 <= 12:
            try:
                dt = datetime(y, p1, p2)
                return "unambiguous", dt.strftime("%Y-%m-%d"), "Second component > 12 (MM/DD/YYYY)"
            except ValueError:
                return "invalid", None, "Invalid MM/DD/YYYY calendar date"
        if 1 <= p1 <= 12 and 1 <= p2 <= 12:
            if p1 == p2:
                try:
                    dt = datetime(y, p1, p2)
                    return "unambiguous", dt.strftime("%Y-%m-%d"), "Identical month and day digits"
                except ValueError:
                    return "invalid", None, "Invalid calendar date"
            return "ambiguous_numeric", None, "Both day and month <= 12"
        return "invalid", None, "Out-of-range date components"

    parsed = pd.to_datetime(val, errors="coerce")
    if pd.notna(parsed):
        return "unambiguous", parsed.strftime("%Y-%m-%d"), "Standard parser recognition"
    return "invalid", None, "Unrecognized date format"


def detect_text_formatting_issues(
    df: pd.DataFrame,
    corrected_cells: Optional[Set[Tuple[Optional[int], Optional[str]]]] = None,
    generate_suggestions: bool = True,
    col_classifications: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """Detect whitespace/case formatting inconsistencies while strictly preserving identifiers, free-text, and ambiguous columns."""
    findings: List[Dict[str, Any]] = []
    suggestions: List[Dict[str, Any]] = []
    inconsistent_cells = 0
    corrected_set = corrected_cells or set()
    classifications = col_classifications if col_classifications is not None else classify_all_columns(df)

    for col in df.columns:
        series = df[col]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        col_name = str(col)
        cls = classifications.get(col_name, {})
        sem = cls.get("semantic_type", "Categorical")
        subtype = cls.get("contact_subtype")
        if (
            sem in ("Identifier (ID)", "Date / DateTime", "Numerical", "Boolean", "Free-text")
            or (sem == "Email / Phone" and subtype == "phone")
            or bool(cls.get("is_ambiguous"))
        ):
            continue
        non_null = series.dropna().astype(str)
        non_empty = non_null[non_null.str.strip() != ""]
        if non_empty.empty or non_empty.str.len().mean() > 60:
            continue

        trimmed = non_empty.str.strip()
        ws_mask = non_empty != trimmed
        ws_indices = [int(i) + 1 for i in non_empty[ws_mask].index.tolist()]

        variant_groups: Dict[str, Counter] = {}
        for raw_val in trimmed.tolist():
            norm_key = re.sub(r"\s+", " ", raw_val).lower()
            variant_groups.setdefault(norm_key, Counter())[raw_val] += 1

        inconsistent_keys = {k: counts for k, counts in variant_groups.items() if len(counts) > 1}

        col_issue_rows = set(ws_indices)
        case_examples = []

        for idx in non_empty.index.tolist():
            row_num = int(idx) + 1
            raw_val = str(non_empty.loc[idx])
            clean_val = re.sub(r"\s+", " ", raw_val.strip())
            norm_key = clean_val.lower()

            canonical = clean_val
            freq_map: Dict[str, int] = {clean_val: 1}
            group_total = 1

            if norm_key in inconsistent_keys:
                counts_counter = inconsistent_keys[norm_key]
                canonical = sorted(
                    counts_counter.items(),
                    key=lambda kv: (-kv[1], 0 if kv[0].istitle() else 1, kv[0]),
                )[0][0]
                freq_map = {k: int(v) for k, v in counts_counter.items()}
                group_total = int(sum(counts_counter.values()))
                col_issue_rows.add(row_num)
                if len(case_examples) < 3 and raw_val != canonical:
                    case_examples.append(f"'{raw_val}' -> '{canonical}'")

            if (
                generate_suggestions
                and raw_val != canonical
                and (row_num, col_name) not in corrected_set
                and len(suggestions) < 60
            ):
                had_whitespace = raw_val != raw_val.strip() or "  " in raw_val
                had_case_diff = clean_val != canonical
                evidence = build_text_standardization_evidence(
                    col_name=col_name,
                    row_number=row_num,
                    raw_val=raw_val,
                    canonical=canonical,
                    variant_frequencies=freq_map,
                    total_group_count=group_total,
                    had_whitespace=had_whitespace,
                    had_case_diff=had_case_diff,
                )
                suggestions.append(
                    _validate_suggestion_payload(
                        {
                            "agent_source": "data_correction",
                            "issue_category": "formatting_inconsistency",
                            "severity": "Low",
                            "target_column": col_name,
                            "row_number": row_num,
                            "action_type": "standardize_text",
                            "original_value": raw_val,
                            "proposed_value": canonical,
                            "strategy": "Normalize casing & trim whitespace",
                            "explanation": evidence.explanation,
                            "ai_generated": False,
                            "explanation_source": "Python Rules",
                            "evidence": evidence.model_dump(),
                        }
                    )
                )

        if col_issue_rows:
            inconsistent_cells += len(col_issue_rows)
            findings.append(
                {
                    "agent_name": "data_correction",
                    "issue_type": "inconsistent_text",
                    "severity": "Low" if len(col_issue_rows) < 5 else "Medium",
                    "column_name": col_name,
                    "row_number": None,
                    "affected_count": len(col_issue_rows),
                    "affected_percentage": round((len(col_issue_rows) / max(1, len(df))) * 100.0, 2),
                    "observed_value": "; ".join(case_examples) if case_examples else "Leading/trailing whitespace",
                    "score_or_metric": float(len(col_issue_rows)),
                    "title": f"Inconsistent text formatting in '{col_name}'",
                    "description": (
                        f"Column '{col_name}' has {len(col_issue_rows)} cell(s) with extra whitespace "
                        "or mixed casing variants."
                    ),
                    "recommendation": (
                        f"Standardize '{col_name}' values to consistent casing and trimmed whitespace."
                    ),
                    "details": {
                        "row_numbers": sorted(col_issue_rows)[:100],
                        "category": "Formatting inconsistency",
                    },
                }
            )

    return findings, suggestions, inconsistent_cells


def detect_date_formatting_issues(
    df: pd.DataFrame,
    corrected_cells: Optional[Set[Tuple[Optional[int], Optional[str]]]] = None,
    generate_suggestions: bool = True,
    col_classifications: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """Detect non-ISO dates and unparseable dates while leaving ambiguous numeric dates and identifier/code columns untouched."""
    findings: List[Dict[str, Any]] = []
    suggestions: List[Dict[str, Any]] = []
    inconsistent_cells = 0
    corrected_set = corrected_cells or set()
    classifications = col_classifications if col_classifications is not None else classify_all_columns(df)

    for col in df.columns:
        col_name = str(col)
        series = df[col]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        cls = classifications.get(col_name, {})
        sem = cls.get("semantic_type", "Categorical")
        if sem in ("Identifier (ID)", "Email / Phone", "Numerical", "Boolean", "Free-text"):
            continue
        non_empty = series.dropna().astype(str).str.strip()
        non_empty = non_empty[non_empty != ""]
        if non_empty.empty:
            continue

        looks_like_date_col = bool(DATE_COL_HINT.search(col_name))
        sample_check = non_empty.head(50)
        parsed = pd.to_datetime(
    sample_check,
    errors="coerce",
    format="mixed",
    utc=True
)
        parse_ratio = float(parsed.notna().mean())

        if parse_ratio < 0.75 and not (looks_like_date_col and parse_ratio >= 0.5):
            continue

        mm_dd_votes = 0
        dd_mm_votes = 0
        classified: List[Tuple[int, str, str, Optional[str], str]] = []

        for idx, raw_val in non_empty.items():
            row_num = int(idx) + 1
            kind, iso_str, basis = _classify_date_token(raw_val)
            if "MM/DD/YYYY" in basis:
                mm_dd_votes += 1
            elif "DD/MM/YYYY" in basis:
                dd_mm_votes += 1
            classified.append((row_num, raw_val, kind, iso_str, basis))

        column_convention: Optional[str] = None
        if mm_dd_votes > 0 and dd_mm_votes == 0:
            column_convention = "MM/DD/YYYY"
        elif dd_mm_votes > 0 and mm_dd_votes == 0:
            column_convention = "DD/MM/YYYY"

        non_iso_rows = []
        ambiguous_rows = []
        invalid_date_rows = []

        for row_num, raw_val, kind, iso_str, basis in classified:
            if kind == "iso":
                continue
            if kind == "unambiguous" and iso_str:
                non_iso_rows.append((row_num, raw_val, iso_str, basis, False))
            elif kind == "ambiguous_numeric":
                if column_convention:
                    m_num = NUMERIC_SLASH_DASH_RE.match(raw_val.strip())
                    if m_num:
                        p1, p2, y = int(m_num.group(1)), int(m_num.group(2)), int(m_num.group(3))
                        month, day = (p1, p2) if column_convention == "MM/DD/YYYY" else (p2, p1)
                        try:
                            dt = datetime(y, month, day)
                            non_iso_rows.append(
                                (
                                    row_num,
                                    raw_val,
                                    dt.strftime("%Y-%m-%d"),
                                    f"Column-level {column_convention} convention",
                                    True,
                                )
                            )
                            continue
                        except ValueError:
                            pass
                ambiguous_rows.append((row_num, raw_val))
            else:
                invalid_date_rows.append((row_num, raw_val))

        if non_iso_rows:
            inconsistent_cells += len(non_iso_rows)
            findings.append(
                {
                    "agent_name": "data_correction",
                    "issue_type": "date_format_inconsistency",
                    "severity": "Medium",
                    "column_name": col_name,
                    "row_number": None,
                    "affected_count": len(non_iso_rows),
                    "affected_percentage": round((len(non_iso_rows) / max(1, len(df))) * 100.0, 2),
                    "observed_value": f"e.g. '{non_iso_rows[0][1]}'",
                    "score_or_metric": float(len(non_iso_rows)),
                    "title": f"Non-standardized date format in '{col_name}'",
                    "description": (
                        f"Column '{col_name}' contains {len(non_iso_rows)} unambiguously parsed date(s) "
                        "not following ISO 8601 (YYYY-MM-DD)."
                    ),
                    "recommendation": "Normalize valid date strings to ISO YYYY-MM-DD format.",
                    "details": {
                        "row_numbers": [r[0] for r in non_iso_rows[:100]],
                        "category": "Formatting inconsistency",
                    },
                }
            )
            if generate_suggestions:
                for row_num, raw_val, iso_str, basis, inferred in non_iso_rows[:25]:
                    if (row_num, col_name) in corrected_set:
                        continue
                    evidence = build_date_normalization_evidence(
                        col_name=col_name,
                        row_number=row_num,
                        raw_val=raw_val,
                        iso_str=iso_str,
                        disambiguation_basis=basis,
                        inferred_from_peers=inferred,
                    )
                    suggestions.append(
                        _validate_suggestion_payload(
                            {
                                "issue_category": "formatting_inconsistency",
                                "severity": "Medium",
                                "target_column": col_name,
                                "row_number": row_num,
                                "action_type": "normalize_date",
                                "original_value": raw_val,
                                "proposed_value": iso_str,
                                "strategy": "ISO 8601 date normalization (YYYY-MM-DD)",
                                "explanation": evidence.explanation,
                                "ai_generated": False,
                                "explanation_source": "Python Rules",
                                "evidence": evidence.model_dump(),
                            }
                        )
                    )

        if ambiguous_rows:
            inconsistent_cells += len(ambiguous_rows)
            findings.append(
                {
                    "agent_name": "data_correction",
                    "issue_type": "ambiguous_date",
                    "severity": "Medium",
                    "column_name": col_name,
                    "row_number": ambiguous_rows[0][0],
                    "affected_count": len(ambiguous_rows),
                    "affected_percentage": round((len(ambiguous_rows) / max(1, len(df))) * 100.0, 2),
                    "observed_value": ambiguous_rows[0][1],
                    "score_or_metric": float(len(ambiguous_rows)),
                    "title": f"Ambiguous date format in '{col_name}' (left unmodified)",
                    "description": (
                        f"Detected {len(ambiguous_rows)} date string(s) such as '{ambiguous_rows[0][1]}' "
                        "where MM/DD vs DD/MM cannot be established unambiguously."
                    ),
                    "recommendation": "Confirm the source date convention manually before reformatting.",
                    "details": {
                        "row_numbers": [r[0] for r in ambiguous_rows[:50]],
                        "category": "Formatting inconsistency",
                    },
                }
            )

        if invalid_date_rows:
            inconsistent_cells += len(invalid_date_rows)
            findings.append(
                {
                    "agent_name": "data_correction",
                    "issue_type": "invalid_date",
                    "severity": "High",
                    "column_name": col_name,
                    "row_number": invalid_date_rows[0][0],
                    "affected_count": len(invalid_date_rows),
                    "affected_percentage": round((len(invalid_date_rows) / max(1, len(df))) * 100.0, 2),
                    "observed_value": invalid_date_rows[0][1],
                    "score_or_metric": float(len(invalid_date_rows)),
                    "title": f"Unparseable date value(s) in '{col_name}'",
                    "description": (
                        f"Detected {len(invalid_date_rows)} unparseable date string(s) in '{col_name}', "
                        f"such as '{invalid_date_rows[0][1]}' at row {invalid_date_rows[0][0]}."
                    ),
                    "recommendation": "Review invalid date strings and replace with verified dates or null.",
                    "details": {
                        "row_numbers": [r[0] for r in invalid_date_rows[:50]],
                        "category": "Confirmed rule violation",
                    },
                }
            )

    return findings, suggestions, inconsistent_cells


def detect_negative_rule_violations(
    df: pd.DataFrame,
    corrected_cells: Optional[Set[Tuple[Optional[int], Optional[str]]]] = None,
    imputed_rows_by_col: Optional[Dict[str, Set[int]]] = None,
    generate_suggestions: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """Evaluate configured non-negative business rule independently of Isolation Forest."""
    findings: List[Dict[str, Any]] = []
    suggestions: List[Dict[str, Any]] = []
    invalid_cell_count = 0
    total_rows = max(1, len(df))
    corrected_set = corrected_cells or set()
    imputed_map = imputed_rows_by_col or {}
    classifications = classify_all_columns(df)

    for col in df.columns:
        col_name = str(col)
        if classifications.get(col_name, {}).get("semantic_type") == "Identifier (ID)":
            continue
        if NON_NEGATIVE_COL_HINT.search(col_name) and pd.api.types.is_numeric_dtype(df[col]):
            num_series = pd.to_numeric(df[col], errors="coerce")
            neg_mask = num_series < 0
            neg_rows = [int(i) + 1 for i in num_series[neg_mask].index.tolist()]
            if neg_rows:
                invalid_cell_count += len(neg_rows)
                # Exclude previously imputed rows when calculating reference median
                excluded_idx = {r - 1 for r in imputed_map.get(col_name, set())}
                valid_pos_series = num_series[
                    (num_series >= 0) & (~num_series.index.isin(excluded_idx))
                ].dropna()
                if valid_pos_series.empty:
                    valid_pos_series = num_series[num_series >= 0].dropna()

                valid_nn_stats = compute_numeric_stats(valid_pos_series)
                replacement = (
                    str(valid_nn_stats["median"])
                    if valid_nn_stats.get("valid_count", 0) > 0
                    else "0"
                )
                findings.append(
                    {
                        "agent_name": "data_correction",
                        "issue_type": "invalid_negative_value",
                        "severity": "High",
                        "column_name": col_name,
                        "row_number": neg_rows[0] if len(neg_rows) == 1 else None,
                        "affected_count": len(neg_rows),
                        "affected_percentage": round((len(neg_rows) / total_rows) * 100.0, 2),
                        "observed_value": str(num_series.iloc[neg_rows[0] - 1]),
                        "score_or_metric": float(len(neg_rows)),
                        "title": f"Negative value(s) in non-negative field '{col_name}'",
                        "description": (
                            f"Column '{col_name}' contains {len(neg_rows)} negative value(s) violating "
                            "the configured non-negative business rule."
                        ),
                        "recommendation": f"Verify negative entries in '{col_name}' and replace or correct.",
                        "details": {
                            "row_numbers": neg_rows[:100],
                            "category": "Confirmed rule violation",
                        },
                    }
                )
                if generate_suggestions:
                    for row_num in neg_rows[:10]:
                        if (row_num, col_name) in corrected_set:
                            continue
                        raw_num = df.iloc[row_num - 1][col_name]
                        orig = (
                            str(int(raw_num))
                            if isinstance(raw_num, float) and raw_num.is_integer()
                            else str(raw_num)
                        )
                        evidence = build_invalid_negative_evidence(
                            col_name=col_name,
                            row_number=row_num,
                            original_val=orig,
                            proposed_val=replacement,
                            valid_non_neg_stats=valid_nn_stats,
                            invalid_count=len(neg_rows),
                        )
                        suggestions.append(
                            _validate_suggestion_payload(
                                {
                                    "agent_source": "data_correction",
                                    "issue_category": "confirmed_rule_violation",
                                    "severity": "High",
                                    "target_column": col_name,
                                    "row_number": row_num,
                                    "action_type": "replace_value",
                                    "original_value": orig,
                                    "proposed_value": replacement,
                                    "strategy": "Replace negative value with non-negative median",
                                    "explanation": evidence.explanation,
                                    "ai_generated": False,
                                    "explanation_source": "Python Rules",
                                    "evidence": evidence.model_dump(),
                                }
                            )
                        )

    return findings, suggestions, invalid_cell_count


def detect_domain_contact_and_range_violations(
    df: pd.DataFrame,
    col_classifications: Dict[str, Dict[str, Any]],
    corrected_cells: Optional[Set[Tuple[Optional[int], Optional[str]]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """
    Detect explicit domain validation rule violations without mistaking normal extreme
    values for confirmed errors:
      - Malformed email addresses
      - Invalid phone digit lengths (< 7 or > 15 digits)
      - Implausible human age (> 150; negative age is handled in detect_negative_rule_violations)
    """
    email_re = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
    findings: List[Dict[str, Any]] = []
    suggestions: List[Dict[str, Any]] = []
    invalid_count = 0
    total_rows = max(1, len(df))
    corrected_set = corrected_cells or set()

    for col in df.columns:
        col_name = str(col)
        cls = col_classifications.get(col_name, {})
        sem = cls.get("semantic_type")
        subtype = cls.get("contact_subtype")

        if sem == "Email / Phone" and subtype == "email":
            bad_rows: List[Tuple[int, str]] = []
            for idx, val in df[col].items():
                if pd.isna(val):
                    continue
                s_val = str(val).strip()
                if not s_val or s_val.lower() in {"nan", "none", "null"}:
                    continue
                if not email_re.match(s_val):
                    bad_rows.append((int(idx) + 1, s_val))

            if bad_rows:
                invalid_count += len(bad_rows)
                findings.append(
                    {
                        "agent_name": "data_correction",
                        "issue_type": "invalid_email_format",
                        "severity": "High",
                        "column_name": col_name,
                        "row_number": bad_rows[0][0] if len(bad_rows) == 1 else None,
                        "affected_count": len(bad_rows),
                        "affected_percentage": round((len(bad_rows) / total_rows) * 100.0, 2),
                        "observed_value": bad_rows[0][1],
                        "score_or_metric": float(len(bad_rows)),
                        "title": f"Invalid email format in '{col_name}'",
                        "description": f"Detected {len(bad_rows)} value(s) in '{col_name}' that fail standard email syntax validation.",
                        "recommendation": "Correct or verify malformed email address(es) from source records.",
                        "details": {"row_numbers": [r[0] for r in bad_rows[:100]], "category": "Confirmed rule violation"},
                    }
                )
                for row_num, orig in bad_rows[:15]:
                    if (row_num, col_name) in corrected_set:
                        continue
                    ev = CorrectionEvidence(
                        detection_method="Email Syntax Validation Rule",
                        rule_applied="Standard Email Address Format (local@domain.tld)",
                        reference_values={"column": col_name, "row_number": row_num, "violated_value": orig, "invalid_count": len(bad_rows)},
                        calculation=f"'{orig}' failed regex match against RFC-style email pattern",
                        explanation=f"'{orig}' in '{col_name}' (row {row_num}) is not a valid email address. Manual source correction is required without fabricating contact details.",
                        confidence=0.96,
                        confidence_rationale="Deterministic email format violation.",
                        requires_manual_review=True,
                        explanation_source="Python Rules",
                    )
                    suggestions.append(
                        _validate_suggestion_payload(
                            {
                                "agent_source": "data_correction",
                                "issue_category": "confirmed_rule_violation",
                                "severity": "High",
                                "target_column": col_name,
                                "row_number": row_num,
                                "action_type": "manual_review",
                                "original_value": orig,
                                "proposed_value": "Manual review required (invalid email)",
                                "strategy": "Verify & correct invalid email format",
                                "explanation": ev.explanation,
                                "ai_generated": False,
                                "explanation_source": "Python Rules",
                                "evidence": ev.model_dump(),
                            }
                        )
                    )

        elif sem == "Email / Phone" and subtype == "phone":
            bad_phones: List[Tuple[int, str, int]] = []
            for idx, val in df[col].items():
                if pd.isna(val):
                    continue
                s_val = str(val).strip()
                if not s_val or s_val.lower() in {"nan", "none", "null"}:
                    continue
                digits = re.sub(r"\D", "", s_val)
                if len(digits) < 7 or len(digits) > 15:
                    bad_phones.append((int(idx) + 1, s_val, len(digits)))

            if bad_phones:
                invalid_count += len(bad_phones)
                findings.append(
                    {
                        "agent_name": "data_correction",
                        "issue_type": "invalid_phone_format",
                        "severity": "High",
                        "column_name": col_name,
                        "row_number": bad_phones[0][0] if len(bad_phones) == 1 else None,
                        "affected_count": len(bad_phones),
                        "affected_percentage": round((len(bad_phones) / total_rows) * 100.0, 2),
                        "observed_value": bad_phones[0][1],
                        "score_or_metric": float(len(bad_phones)),
                        "title": f"Invalid phone number in '{col_name}'",
                        "description": f"Detected {len(bad_phones)} phone entry(ies) in '{col_name}' outside valid 7-15 digit bounds.",
                        "recommendation": "Verify incomplete or malformed phone numbers manually.",
                        "details": {"row_numbers": [r[0] for r in bad_phones[:100]], "category": "Confirmed rule violation"},
                    }
                )
                for row_num, orig, d_len in bad_phones[:15]:
                    if (row_num, col_name) in corrected_set:
                        continue
                    ev = CorrectionEvidence(
                        detection_method="Phone Digit-Length Validation Rule",
                        rule_applied="Valid Phone Number Length (7 to 15 digits)",
                        reference_values={"column": col_name, "row_number": row_num, "violated_value": orig, "digit_count": d_len},
                        calculation=f"'{orig}' contains {d_len} digit(s); expected 7-15 digits",
                        explanation=f"'{orig}' in '{col_name}' (row {row_num}) contains {d_len} digits, violating the 7-15 digit phone constraint. Manual correction is required.",
                        confidence=0.94,
                        confidence_rationale="Deterministic E.164/local digit count check.",
                        requires_manual_review=True,
                        explanation_source="Python Rules",
                    )
                    suggestions.append(
                        _validate_suggestion_payload(
                            {
                                "agent_source": "data_correction",
                                "issue_category": "confirmed_rule_violation",
                                "severity": "High",
                                "target_column": col_name,
                                "row_number": row_num,
                                "action_type": "manual_review",
                                "original_value": orig,
                                "proposed_value": "Manual review required (invalid phone)",
                                "strategy": "Verify & correct invalid phone number",
                                "explanation": ev.explanation,
                                "ai_generated": False,
                                "explanation_source": "Python Rules",
                                "evidence": ev.model_dump(),
                            }
                        )
                    )

        elif col_name.lower() in {"age", "customer_age", "user_age"} and pd.api.types.is_numeric_dtype(df[col]):
            num_series = pd.to_numeric(df[col], errors="coerce")
            gt_rows = [int(i) + 1 for i in num_series[num_series > 150].index.tolist()]
            if gt_rows:
                invalid_count += len(gt_rows)
                valid_age = num_series[(num_series >= 0) & (num_series <= 150)].dropna()
                age_stats = compute_numeric_stats(valid_age) if not valid_age.empty else {"median": "0", "valid_count": 0}
                rep = str(age_stats.get("median", "0"))
                findings.append(
                    {
                        "agent_name": "data_correction",
                        "issue_type": "invalid_age_bound",
                        "severity": "High",
                        "column_name": col_name,
                        "row_number": gt_rows[0] if len(gt_rows) == 1 else None,
                        "affected_count": len(gt_rows),
                        "affected_percentage": round((len(gt_rows) / total_rows) * 100.0, 2),
                        "observed_value": str(num_series.iloc[gt_rows[0] - 1]),
                        "score_or_metric": float(len(gt_rows)),
                        "title": f"Out-of-range age (> 150) in '{col_name}'",
                        "description": f"Column '{col_name}' has {len(gt_rows)} value(s) exceeding maximum realistic age (150).",
                        "recommendation": "Review unrealistic age entries before applying replacement.",
                        "details": {"row_numbers": gt_rows[:100], "category": "Confirmed rule violation"},
                    }
                )
                for row_num in gt_rows[:10]:
                    if (row_num, col_name) in corrected_set:
                        continue
                    orig = str(num_series.iloc[row_num - 1])
                    ev = CorrectionEvidence(
                        detection_method="Domain Range Validation Rule",
                        rule_applied=f"Realistic Age Upper Bound ('{col_name}' <= 150)",
                        reference_values={"column": col_name, "row_number": row_num, "violated_value": orig, "valid_median": rep, "valid_count": age_stats.get("valid_count", 0)},
                        calculation=f"'{orig}' > 150; valid age median = {rep}",
                        explanation=f"Value '{orig}' in '{col_name}' (row {row_num}) exceeds the upper age limit of 150. Median of valid ages is {rep}; approve or inspect manually.",
                        confidence=0.92,
                        confidence_rationale="Exceeds biological age domain bound (150).",
                        requires_manual_review=True,
                        explanation_source="Python Rules",
                    )
                    suggestions.append(
                        _validate_suggestion_payload(
                            {
                                "agent_source": "data_correction",
                                "issue_category": "confirmed_rule_violation",
                                "severity": "High",
                                "target_column": col_name,
                                "row_number": row_num,
                                "action_type": "replace_value",
                                "original_value": orig,
                                "proposed_value": rep,
                                "strategy": "Replace out-of-range age with valid median",
                                "explanation": ev.explanation,
                                "ai_generated": False,
                                "explanation_source": "Python Rules",
                                "evidence": ev.model_dump(),
                            }
                        )
                    )

    return findings, suggestions, invalid_count


def _find_first_duplicate_occurrences(df: pd.DataFrame, dup_rows: List[int]) -> Dict[int, int]:
    if not dup_rows:
        return {}
    mapping: Dict[int, int] = {}
    first_seen: Dict[Tuple[Any, ...], int] = {}
    dup_set = set(dup_rows)
    for idx, row in df.iterrows():
        row_num = int(idx) + 1
        key = tuple("" if pd.isna(v) else repr(v) for v in row.tolist())
        if key not in first_seen:
            first_seen[key] = row_num
        elif row_num in dup_set:
            mapping[row_num] = first_seen[key]
    return mapping


def build_invalid_value_suggestions(
    invalid_report: Dict[str, Any],
    corrected_cells: Optional[Set[Tuple[Optional[int], Optional[str]]]] = None,
) -> List[Dict[str, Any]]:
    """
    Convert Invalid Value Agent findings into explainable CorrectionSuggestion payloads.
    Uses evidence builders cleanly without duplicating detection logic.
    """
    corrected_set = corrected_cells or set()
    suggestions: List[Dict[str, Any]] = []
    strategy_label_map = {
        "replace_value": "Replace with verified / calculated correction",
        "set_missing": "Set unrecoverable invalid value to missing (null)",
        "remove_record": "Remove invalid record (user approval required)",
        "manual_review": "Manual verification required (preserve original until confirmed)",
    }

    for item in invalid_report.get("invalid_findings", [])[:200]:
        col_name = item["column_name"]
        row_num = item["row_number"]
        if (row_num, col_name) in corrected_set:
            continue
        action = item.get("suggested_strategy", "manual_review")
        if action not in strategy_label_map:
            action = "manual_review"
        proposed = item.get("suggested_value", "Manual review required")
        evidence = build_invalid_value_evidence(item)
        strat = strategy_label_map[action]
        c_method = (item.get("reference_stats") or {}).get("correction_method")
        if c_method and proposed and not str(proposed).startswith(("Manual review", "Uncertain", "Needs", "[")):
            strat = f"{strat} [{c_method}: {proposed}]"
        elif item.get("validation_category") == "business_rule" and action == "replace_value":
            strat = f"Replace invalid value with verified reference ({proposed})"

        suggestions.append(
            _validate_suggestion_payload(
                {
                    "agent_source": "data_correction",
                    "issue_category": "confirmed_rule_violation",
                    "severity": item.get("severity", "High"),
                    "target_column": col_name,
                    "row_number": row_num,
                    "action_type": action,
                    "original_value": item["original_value"],
                    "proposed_value": proposed,
                    "strategy": strat,
                    "explanation": evidence.explanation,
                    "ai_generated": False,
                    "explanation_source": "Python Rules",
                    "evidence": evidence.model_dump(),
                }
            )
        )
    return suggestions


def run_data_correction_agent(
    df: pd.DataFrame,
    filename: str,
    missing_report: Dict[str, Any],
    duplicate_report: Dict[str, Any],
    anomaly_report: Dict[str, Any],
    corrected_cells_history: Optional[List[Dict[str, Any]]] = None,
    invalid_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Controlled, Anti-Cascade Explainable Data Correction Agent:
    - Separates detection categories (Confirmed rule violation, Missing value,
      Formatting inconsistency, Statistical anomaly, Potential semantic inconsistency).
    - Tracks previously corrected cells and skips re-correcting them.
    - Excludes previously imputed rows when calculating reference statistics.
    - Recommends manual review (no automatic value replacement) for Isolation Forest
      statistical anomalies to preserve legitimate extremes and prevent cascading loops.
    """
    work_df = df.reset_index(drop=True)
    total_rows = int(len(work_df))
    total_cols = int(len(work_df.columns))
    suggestions: List[Dict[str, Any]] = []
    extra_findings: List[Dict[str, Any]] = []

    corrected_cells: Set[Tuple[Optional[int], Optional[str]]] = set()
    anomaly_skip_cells: Set[Tuple[Optional[int], Optional[str]]] = set()
    imputed_rows_by_col: Dict[str, Set[int]] = {}
    for entry in corrected_cells_history or []:
        # Non-mutating anomaly review resolutions (verify_keep / dismiss) must not block
        # rule validation or status preservation tracking in explicit re-analysis.
        if entry.get("action_type") in ("anomaly_verified", "anomaly_dismissed"):
            continue
        r = entry.get("row_number")
        c = entry.get("column")
        if r is not None or c is not None:
            corrected_cells.add((r, c))
            # Corrected anomaly replacements (replace_value) must still be re-evaluated
            # against the updated dataset during explicit re-analysis.
            if not (
                entry.get("issue_category") == "statistical_anomaly"
                and entry.get("action_type") == "replace_value"
            ):
                anomaly_skip_cells.add((r, c))
        if entry.get("action_type") == "impute_value" and c and r:
            imputed_rows_by_col.setdefault(str(c), set()).add(int(r))

    dup_exclude_idx: Set[int] = set()
    if total_cols >= 2:
        for grp in duplicate_report.get("duplicate_groups") or []:
            if grp.get("duplicate_type") == "exact_duplicate":
                for r in grp.get("redundant_rows") or []:
                    if r is not None:
                        dup_exclude_idx.add(int(r) - 1)
        if not dup_exclude_idx:
            for r in duplicate_report.get("exact_duplicate_rows") or []:
                if r is not None:
                    dup_exclude_idx.add(int(r) - 1)

    # 1. Intelligent data-type-aware missing-value recommendations
    col_classifications = missing_report.get("column_semantics") or classify_all_columns(work_df)
    for col_stat in missing_report.get("column_stats", []):
        missing_count = int(col_stat["missing_count"])
        if missing_count <= 0:
            continue
        col_name = col_stat["column"]
        pct = col_stat["missing_percentage"]
        severity = (
            "Critical" if pct >= 30 else "High" if pct >= 10 else "Medium" if pct >= 2 else "Low"
        )

        excluded_idx = {r - 1 for r in imputed_rows_by_col.get(col_name, set())} | dup_exclude_idx
        col_class = col_classifications.get(col_name) or classify_all_columns(work_df[[col_name]])[col_name]
        outcome = compute_strategy_outcome(
            df=work_df,
            col_name=col_name,
            col_class=col_class,
            col_classifications=col_classifications,
            excluded_indices=excluded_idx if excluded_idx else None,
        )
        per_row_proposals = outcome.get("per_row_proposals") or {}

        for row_num in col_stat.get("sample_row_numbers", [])[:15]:
            if (row_num, col_name) in corrected_cells:
                continue
            row_prop = per_row_proposals.get(
                row_num,
                {
                    "proposed_value": outcome["proposed_value"],
                    "action_type": outcome["action_type"],
                },
            )
            evidence = build_intelligent_missing_evidence(outcome=outcome, row_proposal=row_prop)
            suggestions.append(
                _validate_suggestion_payload(
                    {
                        "agent_source": "missing_value",
                        "issue_category": "missing_value",
                        "severity": severity,
                        "target_column": col_name,
                        "row_number": row_num,
                        "action_type": row_prop["action_type"],
                        "original_value": "null / empty",
                        "proposed_value": row_prop["proposed_value"],
                        "strategy": outcome["strategy"],
                        "explanation": evidence.explanation,
                        "ai_generated": False,
                        "explanation_source": "Python Rules",
                        "evidence": evidence.model_dump(),
                    }
                )
            )

    # 2. Intelligent Duplicate Group Recommendations (Exact, Key-Based, Composite-Key, Near-Duplicate)
    # Only suppress groups explicitly preserved as 'keep_all' or 'mark_not_duplicate' by content signature,
    # never by sequential group IDs like 'EXACT-001' which shift across cleaned dataset versions.
    preserved_dup_signatures = {
        str(entry.get("original") or "").strip()
        for entry in (corrected_cells_history or [])
        if entry.get("action_type") in ("keep_all", "mark_not_duplicate", "dismiss_issue")
        and entry.get("original")
    }
    dup_groups = duplicate_report.get("duplicate_groups")
    if dup_groups is not None:
        action_labels = {
            "keep_one_remove_duplicates": "Keep canonical record & remove redundant copies",
            "merge_records": "Merge complementary non-conflicting fields",
            "keep_all": "Keep all records",
            "mark_not_duplicate": "Mark as not duplicate",
            "manual_review": "Review conflicting/fuzzy duplicate group manually",
        }
        for grp in dup_groups[:40]:
            row_nums = grp.get("row_numbers", [])
            matching_preview = ", ".join(
                f"{k}={v}" for k, v in (grp.get("matching_values") or {}).items()
            )
            group_orig_sig = (matching_preview or f"Rows {', '.join(str(r) for r in row_nums)}").strip()
            if group_orig_sig in preserved_dup_signatures:
                continue

            evidence = build_intelligent_duplicate_evidence(grp)
            rec_action = grp.get("recommended_action", "manual_review")
            primary_row = grp.get("primary_row") or (row_nums[0] if row_nums else 1)
            redundant = grp.get("redundant_rows", [])
            dup_type = grp.get("duplicate_type", "exact_duplicate")

            if rec_action == "keep_one_remove_duplicates":
                proposed_str = f"Keep Row {primary_row}; remove Row(s) {', '.join(str(r) for r in redundant)}"
            elif rec_action == "merge_records":
                proposed_str = f"Merge non-conflicting fields into Row {primary_row}; remove {', '.join(str(r) for r in redundant)}"
            else:
                conflicts_txt = ", ".join(grp.get("conflicting_columns", []))
                proposed_str = (
                    f"Manual review ({conflicts_txt})"
                    if conflicts_txt
                    else "Manual human approval required"
                )

            matching_preview = ", ".join(
                f"{k}={v}" for k, v in (grp.get("matching_values") or {}).items()
            )
            severity = (
                "High"
                if dup_type == "key_based_duplicate" and grp.get("conflicting_columns")
                else "Medium"
            )
            target_col = (
                None
                if dup_type == "exact_duplicate"
                else ", ".join(grp.get("matching_columns", [])[:2])[:250] or None
            )

            suggestions.append(
                _validate_suggestion_payload(
                    {
                        "agent_source": "duplicate",
                        "issue_category": "duplicate",
                        "severity": severity,
                        "target_column": target_col,
                        "row_number": redundant[0] if dup_type == "exact_duplicate" and redundant else primary_row,
                        "action_type": rec_action,
                        "original_value": matching_preview or f"Rows {', '.join(str(r) for r in row_nums)}",
                        "proposed_value": proposed_str,
                        "strategy": action_labels.get(rec_action, "Review duplicate group"),
                        "explanation": evidence.explanation,
                        "ai_generated": False,
                        "explanation_source": "Python Rules",
                        "evidence": evidence.model_dump(),
                    }
                )
            )
    else:
        exact_dup_rows = duplicate_report.get("exact_duplicate_rows", [])[:25]
        first_occurrence_map = _find_first_duplicate_occurrences(work_df, exact_dup_rows)
        for row_num in exact_dup_rows:
            if (row_num, None) in corrected_cells:
                continue
            row_idx = row_num - 1
            preview_vals = ""
            if 0 <= row_idx < len(work_df):
                preview_vals = ", ".join(
                    f"{c}={work_df.iloc[row_idx][c]}" for c in list(work_df.columns)[:3]
                )
            evidence = build_duplicate_evidence(
                row_number=row_num,
                first_occurrence_row=first_occurrence_map.get(row_num),
                total_columns=total_cols,
                row_preview=preview_vals or f"Row {row_num}",
            )
            suggestions.append(
                _validate_suggestion_payload(
                    {
                        "agent_source": "duplicate",
                        "issue_category": "duplicate",
                        "severity": "Medium",
                        "target_column": None,
                        "row_number": row_num,
                        "action_type": "drop_duplicate_row",
                        "original_value": preview_vals or f"Row {row_num}",
                        "proposed_value": "[Remove duplicate row]",
                        "strategy": "Deduplicate keeping first occurrence",
                        "explanation": evidence.explanation,
                        "ai_generated": False,
                        "explanation_source": "Python Rules",
                        "evidence": evidence.model_dump(),
                    }
                )
            )

    # 3. Invalid Value Agent findings -> Data Correction strategy selection
    eff_invalid_report = (
        invalid_report
        if invalid_report is not None
        else run_invalid_value_agent(
            work_df,
            corrected_cells_history=corrected_cells_history,
            duplicate_report=duplicate_report,
        )
    )
    invalid_cell_count = int(eff_invalid_report.get("total_invalid_values", 0))
    invalid_suggestions = build_invalid_value_suggestions(
        eff_invalid_report,
        corrected_cells=corrected_cells,
    )
    suggestions.extend(invalid_suggestions)
    if invalid_report is None:
        extra_findings.extend(eff_invalid_report.get("findings", []))

    # 4. Statistical anomalies (Isolation Forest) -> Manual review ONLY (never automatic value replacement)
    seen_row_col = {(s.get("row_number"), s.get("target_column")) for s in suggestions}
    col_distributions = anomaly_report.get("column_distributions", {})
    cat_profiles = anomaly_report.get("categorical_profiles", {})
    analyzed_features = anomaly_report.get("analyzed_columns", [])
    model_config = anomaly_report.get("model_config", {})

    for anom in anomaly_report.get("anomalies", []):
        key = (anom["row_number"], anom["column_name"])
        if key in seen_row_col or key in anomaly_skip_cells:
            continue
        col_name = anom["column_name"]
        if anom.get("selected_method") == "Frequency Rarity":
            col_stats = {
                **(cat_profiles.get(col_name) or {}),
                "optional_statistical_estimate": anom.get("optional_statistical_estimate"),
                "core_categories": anom.get("core_categories") or (cat_profiles.get(col_name) or {}).get("core_categories"),
            }
        else:
            col_stats = col_distributions.get(col_name) or compute_numeric_stats(work_df[col_name])
        median_val = col_stats.get("median")
        evidence = build_anomaly_evidence(
            col_name=col_name,
            row_number=anom["row_number"],
            original_val=anom["suspicious_value"],
            proposed_median=median_val,
            anomaly_score=anom["anomaly_score"],
            robust_z=anom.get("robust_z_score", 0.0),
            analyzed_features=analyzed_features,
            col_stats=col_stats,
            model_config=model_config,
            newly_discovered=bool(anom.get("newly_discovered", False)),
            selected_method=anom.get("selected_method", "Isolation Forest"),
            distribution_type=anom.get("distribution_type"),
            method_selection_reason=anom.get("method_selection_reason"),
            applicable_bounds=anom.get("applicable_bounds"),
            other_methods_flagged=anom.get("other_methods_flagged", []),
            low_statistical_confidence=bool(anom.get("low_statistical_confidence", False)),
        )
        suggestions.append(
            _validate_suggestion_payload(
                {
                    "agent_source": "anomaly",
                    "issue_category": "statistical_anomaly",
                    "severity": anom["severity"],
                    "target_column": col_name,
                    "row_number": anom["row_number"],
                    "action_type": "manual_review",
                    "original_value": str(anom["suspicious_value"]),
                    "proposed_value": "Manual review required (no auto-replace)",
                    "strategy": "Manual outlier verification (preserve legitimate extremes)",
                    "explanation": evidence.explanation,
                    "ai_generated": False,
                    "explanation_source": "Python Rules",
                    "evidence": evidence.model_dump(),
                }
            )
        )

    # 5. Formatting inconsistencies (text standardization & ambiguity-safe date normalization)
    text_findings, text_suggestions, text_inconsistent = detect_text_formatting_issues(
        work_df,
        corrected_cells=corrected_cells,
        generate_suggestions=True,
        col_classifications=col_classifications,
    )
    date_findings, date_suggestions, date_inconsistent = detect_date_formatting_issues(
        work_df,
        corrected_cells=corrected_cells,
        generate_suggestions=True,
        col_classifications=col_classifications,
    )

    extra_findings.extend(text_findings)
    extra_findings.extend(date_findings)
    suggestions.extend(text_suggestions)
    suggestions.extend(date_suggestions)

    # Deduplicate suggestions preserving distinct duplicate group IDs
    dedup_suggestions: List[Dict[str, Any]] = []
    seen_keys = set()
    for s in suggestions:
        gid = (s.get("evidence") or {}).get("group_id")
        k = (gid, s.get("row_number"), s.get("target_column"), s.get("action_type"))
        if k not in seen_keys:
            seen_keys.add(k)
            dedup_suggestions.append(s)

    sev_order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    dedup_suggestions.sort(
        key=lambda item: (sev_order.get(item["severity"], 4), item.get("row_number") or 0)
    )
    # Keep non-anomaly categories strictly within the existing cap without dropping
    # any statistical anomaly findings that remain visible in AgentFindings/validation.
    non_anomaly_suggestions = [
        s for s in dedup_suggestions if s["issue_category"] != "statistical_anomaly"
    ][:100]
    anomaly_suggestions = [
        s for s in dedup_suggestions if s["issue_category"] == "statistical_anomaly"
    ]
    dedup_suggestions = non_anomaly_suggestions + anomaly_suggestions
    dedup_suggestions.sort(
        key=lambda item: (sev_order.get(item["severity"], 4), item.get("row_number") or 0)
    )

    # 6. Optional Gemini Explanation + Pydantic Validation
    dedup_suggestions, gemini_meta = enrich_suggestions_with_gemini(
        filename=filename,
        suggestions=dedup_suggestions,
        missing_summary=missing_report.get("summary", ""),
        duplicate_summary=duplicate_report.get("summary", ""),
        anomaly_summary=anomaly_report.get("summary", ""),
    )
    dedup_suggestions = [_validate_suggestion_payload(s) for s in dedup_suggestions]

    inconsistent_cells = text_inconsistent + date_inconsistent
    gemini_used = bool(gemini_meta.get("gemini_used", False))
    gemini_status = gemini_meta.get("gemini_status", "not_configured")

    return {
        "suggestions": dedup_suggestions,
        "findings": extra_findings,
        "consistency_metrics": {
            "inconsistent_cells": inconsistent_cells,
            "invalid_value_cells": invalid_cell_count,
        },
        "gemini_used": gemini_used,
        "gemini_status": gemini_status,
        "executive_summary": gemini_meta.get("executive_summary", ""),
        "potential_improvements": gemini_meta.get("potential_improvements", []),
        "semantic_inconsistencies": gemini_meta.get("semantic_inconsistencies", []),
        "summary": (
            f"Generated {len(dedup_suggestions)} controlled recommendation(s) "
            + (
                "with Gemini AI explanations and Python statistical evidence."
                if gemini_used
                else "with deterministic Python Rules & statistical evidence."
            )
        ),
    }
