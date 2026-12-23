from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from app.agents.column_classifier import classify_all_columns
from app.agents.duplicate_agent import KEY_COLUMN_PATTERN


def is_missing_cell(val: Any) -> bool:
    """Return True if a scalar cell value represents missing/null/empty."""
    if val is None:
        return True
    try:
        if pd.isna(val):
            return True
    except (TypeError, ValueError):
        pass
    s = str(val).strip()
    return s == "" or s.lower() in {"nan", "none", "null", "nat", "n/a", "na"}


def normalize_scalar_str(val: Any) -> Optional[str]:
    """Normalize scalar values for fair deterministic comparison (e.g. 500 == 500.0)."""
    if is_missing_cell(val):
        return None
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if not math.isfinite(f):
            return None
        if f.is_integer():
            return str(int(f))
        return str(round(f, 6)).rstrip("0").rstrip(".")
    s = str(val).strip()
    # Normalize numeric strings like "500.0" -> "500"
    try:
        f = float(s.replace(",", ""))
        if math.isfinite(f) and re.fullmatch(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", s):
            if f.is_integer():
                return str(int(f))
            return str(round(f, 6)).rstrip("0").rstrip(".")
    except ValueError:
        pass
    return s


def values_equivalent(a: Any, b: Any, numeric_tol: float = 1e-6) -> bool:
    """Compare two cell values robustly across Pandas int/float/string representations."""
    a_miss = is_missing_cell(a)
    b_miss = is_missing_cell(b)
    if a_miss and b_miss:
        return True
    if a_miss != b_miss:
        return False

    na = normalize_scalar_str(a)
    nb = normalize_scalar_str(b)
    if na == nb:
        return True

    try:
        fa = float(str(a).strip().replace(",", ""))
        fb = float(str(b).strip().replace(",", ""))
        if math.isfinite(fa) and math.isfinite(fb):
            return abs(fa - fb) <= numeric_tol
    except (ValueError, TypeError):
        pass

    return False


def _row_signature(row: pd.Series) -> Tuple[Optional[str], ...]:
    return tuple(normalize_scalar_str(row[c]) for c in row.index)


def _detect_key_columns(df: pd.DataFrame) -> List[str]:
    return [str(c) for c in df.columns if KEY_COLUMN_PATTERN.search(str(c))]


def _parse_date_canon(val: Any) -> Optional[str]:
    if is_missing_cell(val):
        return None
    s = str(val).strip()
    parsed = pd.to_datetime(s, errors="coerce", format="mixed")
    if pd.isna(parsed):
        return None
    return parsed.strftime("%Y-%m-%d")


def derive_annotations_from_clean_and_corrupted(
    clean_df: pd.DataFrame,
    corrupted_df: pd.DataFrame,
    key_columns: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Derive ground-truth error annotations by comparing an immutable clean reference
    DataFrame against a corrupted DataFrame derived from it.
    Handles missing values, exact/key-based duplicates (including appended rows),
    formatting inconsistencies, invalid values, and numerical anomalies.
    """
    clean_work = clean_df.reset_index(drop=True)
    corr_work = corrupted_df.reset_index(drop=True)
    shared_cols = [c for c in clean_work.columns if c in corr_work.columns]
    if not shared_cols:
        return []

    annotations: List[Dict[str, Any]] = []
    n_clean = len(clean_work)
    n_corr = len(corr_work)

    # Identify key columns for key-based duplicate identification
    eff_keys = [c for c in (key_columns or _detect_key_columns(clean_work)) if c in shared_cols]

    # Step 1: Identify extra duplicate rows if corrupted_df has more rows than clean_df
    extra_dup_indices: Set[int] = set()
    if n_corr > n_clean:
        needed_drops = n_corr - n_clean
        seen_sigs: Dict[Tuple[Optional[str], ...], int] = {}
        seen_keys: Dict[Tuple[str, str], int] = {}
        clean_sig_counts: Dict[Tuple[Optional[str], ...], int] = {}
        for idx in range(n_clean):
            sig = _row_signature(clean_work.iloc[idx][shared_cols])
            clean_sig_counts[sig] = clean_sig_counts.get(sig, 0) + 1

        seen_corr_sig_counts: Dict[Tuple[Optional[str], ...], int] = {}
        for idx in range(n_corr):
            sig = _row_signature(corr_work.iloc[idx][shared_cols])
            seen_corr_sig_counts[sig] = seen_corr_sig_counts.get(sig, 0) + 1
            if sig in seen_sigs and seen_corr_sig_counts[sig] > clean_sig_counts.get(sig, 0):
                if len(extra_dup_indices) < needed_drops:
                    primary_idx = seen_sigs[sig]
                    extra_dup_indices.add(idx)
                    annotations.append(
                        {
                            "error_type": "duplicate",
                            "row_number": idx + 1,
                            "column_name": None,
                            "expected_value": None,
                            "corrupted_value": f"Duplicate of Row {primary_idx + 1}",
                            "duplicate_group_rows": [primary_idx + 1, idx + 1],
                            "primary_row": primary_idx + 1,
                            "notes": "Exact duplicate row compared to clean reference",
                        }
                    )
                    continue
            else:
                seen_sigs.setdefault(sig, idx)

            # Also check key-column duplicate rows (e.g. modified copy with same ID/email)
            if len(extra_dup_indices) < needed_drops and eff_keys:
                matched_primary: Optional[int] = None
                matched_col: Optional[str] = None
                for kcol in eff_keys:
                    kval = normalize_scalar_str(corr_work.iloc[idx][kcol])
                    if kval is None:
                        continue
                    key_pair = (str(kcol), kval.lower())
                    if key_pair in seen_keys:
                        # Confirm key was unique in clean_df
                        clean_key_count = sum(
                            1
                            for c_i in range(n_clean)
                            if (normalize_scalar_str(clean_work.iloc[c_i][kcol]) or "").lower()
                            == kval.lower()
                        )
                        corr_key_so_far = sum(
                            1
                            for r_i in range(idx + 1)
                            if r_i not in extra_dup_indices
                            and (normalize_scalar_str(corr_work.iloc[r_i][kcol]) or "").lower()
                            == kval.lower()
                        )
                        if corr_key_so_far > clean_key_count:
                            matched_primary = seen_keys[key_pair]
                            matched_col = str(kcol)
                            break
                    else:
                        seen_keys[key_pair] = idx

                if matched_primary is not None:
                    extra_dup_indices.add(idx)
                    annotations.append(
                        {
                            "error_type": "duplicate",
                            "row_number": idx + 1,
                            "column_name": matched_col,
                            "expected_value": None,
                            "corrupted_value": f"Key duplicate on {matched_col} of Row {matched_primary + 1}",
                            "duplicate_group_rows": [matched_primary + 1, idx + 1],
                            "primary_row": matched_primary + 1,
                            "notes": f"Key-based duplicate on '{matched_col}'",
                        }
                    )

    # Step 2: Align remaining corrupted rows to clean_df rows and diff cell-by-cell
    non_dup_corr_indices = [i for i in range(n_corr) if i not in extra_dup_indices]
    aligned_len = min(n_clean, len(non_dup_corr_indices))

    # Precompute clean numeric stats to distinguish statistical anomalies vs other corruptions
    clean_classifications = classify_all_columns(clean_work)
    col_stats: Dict[str, Tuple[float, float]] = {}
    for col in shared_cols:
        num_s = pd.to_numeric(clean_work[col], errors="coerce").dropna()
        if len(num_s) >= 3:
            med = float(num_s.median())
            mad = float((num_s - med).abs().median())
            std = float(num_s.std(ddof=1)) if len(num_s) > 1 else 0.0
            scale = max(mad * 1.4826, std, 1e-9)
            col_stats[str(col)] = (med, scale)

    for pos in range(aligned_len):
        c_idx = pos
        r_idx = non_dup_corr_indices[pos]
        clean_row = clean_work.iloc[c_idx]
        corr_row = corr_work.iloc[r_idx]
        row_num = r_idx + 1

        for col in shared_cols:
            col_name = str(col)
            c_val = clean_row[col]
            r_val = corr_row[col]

            if values_equivalent(c_val, r_val):
                continue

            exp_str = normalize_scalar_str(c_val)
            corr_str = normalize_scalar_str(r_val)

            if not is_missing_cell(c_val) and is_missing_cell(r_val):
                annotations.append(
                    {
                        "error_type": "missing_value",
                        "row_number": row_num,
                        "column_name": col_name,
                        "expected_value": exp_str,
                        "corrupted_value": None,
                        "notes": "Injected missing value",
                    }
                )
                continue

            # Check formatting inconsistency (whitespace/casing or date format difference)
            sem_type = clean_classifications.get(col_name, {}).get("semantic_type", "")
            if exp_str and corr_str:
                if re.sub(r"\s+", " ", exp_str).lower() == re.sub(r"\s+", " ", corr_str).lower():
                    annotations.append(
                        {
                            "error_type": "formatting_inconsistency",
                            "row_number": row_num,
                            "column_name": col_name,
                            "expected_value": exp_str,
                            "corrupted_value": corr_str,
                            "notes": "Case/whitespace formatting difference",
                        }
                    )
                    continue
                if sem_type == "Date / DateTime":
                    d1, d2 = _parse_date_canon(c_val), _parse_date_canon(r_val)
                    if d1 and d2 and d1 == d2:
                        annotations.append(
                            {
                                "error_type": "formatting_inconsistency",
                                "row_number": row_num,
                                "column_name": col_name,
                                "expected_value": exp_str,
                                "corrupted_value": corr_str,
                                "notes": "Non-ISO date format variation",
                            }
                        )
                        continue

            # Check numerical anomaly vs invalid value
            if col_name in col_stats and not is_missing_cell(r_val):
                try:
                    f_corr = float(str(r_val).strip().replace(",", ""))
                    f_clean = float(str(c_val).strip().replace(",", "")) if not is_missing_cell(c_val) else None
                    med, scale = col_stats[col_name]
                    if math.isfinite(f_corr):
                        # Negative value in non-negative domain is a rule violation unless clean also had negatives
                        clean_has_neg = bool((pd.to_numeric(clean_work[col], errors="coerce").dropna() < 0).any())
                        if f_corr < 0 and not clean_has_neg:
                            annotations.append(
                                {
                                    "error_type": "invalid_value",
                                    "row_number": row_num,
                                    "column_name": col_name,
                                    "expected_value": exp_str,
                                    "corrupted_value": corr_str,
                                    "notes": "Negative value where clean reference is non-negative",
                                }
                            )
                            continue
                        if abs(f_corr - med) / scale >= 3.0 and (f_clean is None or abs(f_corr - f_clean) > scale):
                            annotations.append(
                                {
                                    "error_type": "anomaly",
                                    "row_number": row_num,
                                    "column_name": col_name,
                                    "expected_value": exp_str,
                                    "corrupted_value": corr_str,
                                    "notes": "Injected statistical outlier compared to clean reference",
                                }
                            )
                            continue
                except (ValueError, TypeError):
                    pass

            annotations.append(
                {
                    "error_type": "invalid_value",
                    "row_number": row_num,
                    "column_name": col_name,
                    "expected_value": exp_str,
                    "corrupted_value": corr_str,
                    "notes": "Corrupted value compared to clean reference",
                }
            )

    return annotations


def parse_annotations_payload(raw_json: Optional[str]) -> List[Dict[str, Any]]:
    """Parse and validate user-provided JSON ground-truth annotations."""
    if not raw_json or not raw_json.strip():
        return []
    parsed = json.loads(raw_json)
    if isinstance(parsed, dict) and "annotations" in parsed:
        parsed = parsed["annotations"]
    if not isinstance(parsed, list):
        raise ValueError("Ground-truth annotations must be a JSON list of annotation objects.")

    from app.evaluation.schemas import GroundTruthAnnotation

    normalized: List[Dict[str, Any]] = []
    for item in parsed:
        validated = GroundTruthAnnotation.model_validate(item)
        d = validated.model_dump()
        if d["error_type"] == "statistical_anomaly":
            d["error_type"] = "anomaly"
        normalized.append(d)
    return normalized


def summarize_annotations(annotations: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_type: Dict[str, int] = {}
    for ann in annotations:
        et = str(ann.get("error_type") or "unknown")
        by_type[et] = by_type.get(et, 0) + 1
    return {
        "total": len(annotations),
        "by_type": by_type,
    }


def build_row_alignment(
    original_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    dropped_indices_0based: Optional[Set[int]] = None,
) -> Dict[int, Optional[int]]:
    """
    Map 0-based original/corrupted DataFrame row index -> 0-based cleaned DataFrame row index (or None if dropped).
    """
    n_orig = len(original_df)
    n_clean = len(cleaned_df)
    drops = set(dropped_indices_0based or set())

    if n_orig - len(drops) == n_clean:
        mapping: Dict[int, Optional[int]] = {}
        c_ptr = 0
        for o_idx in range(n_orig):
            if o_idx in drops:
                mapping[o_idx] = None
            else:
                mapping[o_idx] = c_ptr
                c_ptr += 1
        return mapping

    if n_orig == n_clean:
        return {i: i for i in range(n_orig)}

    # Fallback: align by unique key column if available, else positional prefix
    shared_cols = [c for c in original_df.columns if c in cleaned_df.columns]
    key_cols = [c for c in _detect_key_columns(original_df) if c in shared_cols]
    for kcol in key_cols:
        clean_vals = [normalize_scalar_str(v) for v in cleaned_df[kcol].tolist()]
        non_null_clean = [v for v in clean_vals if v is not None]
        if non_null_clean and len(set(non_null_clean)) == len(non_null_clean):
            clean_lookup = {v: idx for idx, v in enumerate(clean_vals) if v is not None}
            mapping = {}
            used_clean: Set[int] = set()
            for o_idx in range(n_orig):
                if o_idx in drops:
                    mapping[o_idx] = None
                    continue
                ov = normalize_scalar_str(original_df.iloc[o_idx][kcol])
                if ov is not None and ov in clean_lookup and clean_lookup[ov] not in used_clean:
                    c_idx = clean_lookup[ov]
                    mapping[o_idx] = c_idx
                    used_clean.add(c_idx)
                else:
                    mapping[o_idx] = None
            return mapping

    mapping = {}
    c_ptr = 0
    for o_idx in range(n_orig):
        if o_idx in drops or c_ptr >= n_clean:
            mapping[o_idx] = None
        else:
            mapping[o_idx] = c_ptr
            c_ptr += 1
    return mapping
