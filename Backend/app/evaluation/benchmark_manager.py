from __future__ import annotations

import hashlib
import io
import json
import math
import posixpath
import re
import zipfile
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from app.agents.column_classifier import classify_all_columns
from app.agents.duplicate_agent import KEY_COLUMN_PATTERN, NON_UNIQUE_GROUPING_COLUMNS
from app.services.audio_url_service import SUPPORTED_AUDIO_EXTENSIONS
from app.services.conversation_preprocessing import preprocess_conversation_bytes
from app.services.dataset_classifier import (
    _parse_metadata_sample_from_bytes,
    classify_dataset_bytes,
    validate_unified_upload_only,
)
from app.services.image_preprocessing import (
    SUPPORTED_IMAGE_EXTENSIONS,
    inspect_zip_manifest,
)
from app.services.profiling_service import _read_dataframe_from_bytes, validate_and_profile_bytes
from app.services.text_preprocessing import preprocess_text_bytes
from app.utils.validators import DatasetValidationError, validate_file_size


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
    # Preserve leading-zero identifier/postal codes (e.g. "00421", "02138")
    if re.fullmatch(r"0\d{1,}", s):
        return s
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
    """Compare two cell values robustly across Pandas int/float/string representations while preserving leading-zero IDs."""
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

    if (isinstance(a, str) and re.fullmatch(r"0\d{1,}", a.strip())) or (
        isinstance(b, str) and re.fullmatch(r"0\d{1,}", b.strip())
    ):
        return False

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


def detect_identifier_columns(
    df: Optional[pd.DataFrame],
    *,
    include_semantic: bool = True,
) -> List[str]:
    """
    Domain-independently identify candidate identifier columns using priority names,
    regex patterns, and the semantic column classifier (`Identifier (ID)`),
    never returning non-unique grouping columns or postal codes.
    """
    if df is None or df.empty:
        return []
    work = df.reset_index(drop=True)
    col_lookup = build_column_lookup(work.columns)
    ordered: List[str] = []

    for prio in _RECORD_ID_PRIORITY:
        if prio in col_lookup and col_lookup[prio] not in ordered:
            ordered.append(col_lookup[prio])

    for c in work.columns:
        cname = str(c)
        clow = cname.strip().lower()
        if clow in NON_UNIQUE_GROUPING_COLUMNS:
            continue
        if KEY_COLUMN_PATTERN.search(cname) and cname not in ordered:
            ordered.append(cname)

    if include_semantic:
        cls_map = classify_all_columns(work)
        sem_cands: List[Tuple[float, str]] = []
        for col in work.columns:
            cname = str(col)
            clow = cname.strip().lower()
            if cname in ordered or clow in NON_UNIQUE_GROUPING_COLUMNS:
                continue
            meta = cls_map.get(cname) or {}
            if meta.get("semantic_type") != "Identifier (ID)":
                continue
            if meta.get("identifier_subtype") == "postal_code":
                continue
            conf = float(meta.get("confidence") or 0.0)
            uniq = float(meta.get("uniqueness_ratio") or 0.0)
            sem_cands.append((conf + uniq, cname))
        sem_cands.sort(key=lambda item: item[0], reverse=True)
        for _score, cname in sem_cands:
            ordered.append(cname)

    return ordered


def _detect_key_columns(df: pd.DataFrame) -> List[str]:
    return detect_identifier_columns(df, include_semantic=True)


def resolve_pair_key_columns(
    original_df: pd.DataFrame,
    target_df: pd.DataFrame,
    *,
    explicit_key_columns: Optional[Sequence[str]] = None,
) -> Tuple[List[str], str]:
    """
    Resolve stable key column(s) shared across `original_df` and `target_df`.
    Prefers explicit caller configuration; otherwise selects the most reliable unique
    `Identifier (ID)` column via `classify_all_columns` and uniqueness validation.
    """
    orig_lookup = build_column_lookup(original_df.columns)
    targ_lookup = build_column_lookup(target_df.columns)

    if explicit_key_columns:
        resolved: List[str] = []
        missing_orig: List[str] = []
        missing_targ: List[str] = []
        for raw in explicit_key_columns:
            norm = str(raw).strip().lower()
            if not norm:
                continue
            if norm not in orig_lookup:
                missing_orig.append(str(raw))
            if norm not in targ_lookup:
                missing_targ.append(str(raw))
            if norm in orig_lookup and orig_lookup[norm] not in resolved:
                resolved.append(orig_lookup[norm])
        if missing_orig or missing_targ:
            raise DatasetValidationError(
                f"Configured key column(s) missing from datasets (original missing={missing_orig}, target missing={missing_targ})."
            )
        if not resolved:
            raise DatasetValidationError("Explicit key column configuration cannot be empty.")
        orig_keys = [
            tuple(_norm_record_key(original_df.iloc[i][orig_lookup[c.strip().lower()]]) for c in resolved)
            for i in range(len(original_df))
        ]
        targ_keys = [
            tuple(_norm_record_key(target_df.iloc[i][targ_lookup[c.strip().lower()]]) for c in resolved)
            for i in range(len(target_df))
        ]
        if not any(any(v is not None for v in k) for k in orig_keys) or not any(
            any(v is not None for v in k) for k in targ_keys
        ):
            raise DatasetValidationError(
                f"Configured key column(s) {resolved} contain only missing values and cannot align records."
            )
        return resolved, "explicit_key"

    orig_cands = detect_identifier_columns(original_df, include_semantic=True)
    targ_cands = detect_identifier_columns(target_df, include_semantic=True)
    orig_cls = classify_all_columns(original_df) if not original_df.empty else {}

    seen_norms: Set[str] = set()
    shared_cands: List[str] = []
    for raw_c in orig_cands + targ_cands:
        norm = str(raw_c).strip().lower()
        if norm in seen_norms or norm in NON_UNIQUE_GROUPING_COLUMNS:
            continue
        seen_norms.add(norm)
        if norm in orig_lookup and norm in targ_lookup:
            shared_cands.append(orig_lookup[norm])

    if not shared_cands:
        return [], "none"

    scored: List[Tuple[Tuple[int, int, int, int, float, int], str]] = []
    n_orig = max(1, len(original_df))
    n_targ = max(1, len(target_df))

    for col_idx, col in enumerate(shared_cands):
        norm = col.strip().lower()
        t_col = targ_lookup[norm]
        o_vals = [_norm_record_key(v) for v in original_df[col].tolist()]
        t_vals = [_norm_record_key(v) for v in target_df[t_col].tolist()]
        o_nn = [v for v in o_vals if v is not None]
        t_nn = [v for v in t_vals if v is not None]
        if not o_nn or not t_nn:
            continue

        o_nn_ratio = len(o_nn) / n_orig
        t_nn_ratio = len(t_nn) / n_targ
        if o_nn_ratio < 0.95 or t_nn_ratio < 0.95:
            continue

        o_uniq_ratio = len(set(o_nn)) / len(o_nn)
        t_uniq_ratio = len(set(t_nn)) / len(t_nn)
        # At least one side (typically clean/cleaned) must be >=95% unique and neither severely degenerate
        if max(o_uniq_ratio, t_uniq_ratio) < 0.95 or min(o_uniq_ratio, t_uniq_ratio) < 0.50:
            continue

        overlap = len(set(o_nn) & set(t_nn))
        is_priority = 1 if norm in _RECORD_ID_PRIORITY else 0
        both_perfect_uniq = 1 if (o_uniq_ratio == 1.0 and t_uniq_ratio == 1.0 and o_nn_ratio == 1.0 and t_nn_ratio == 1.0) else 0
        has_overlap = 1 if overlap > 0 else 0
        strong_name = 1 if (norm == "id" or norm.endswith("_id") or norm.endswith("id") or "uuid" in norm or "guid" in norm) else 0
        conf = float((orig_cls.get(col) or {}).get("confidence") or 0.5)
        scored.append(
            (
                (both_perfect_uniq, has_overlap, is_priority, strong_name, conf, -col_idx),
                col,
            )
        )

    if not scored:
        return [], "none"

    scored.sort(key=lambda item: item[0], reverse=True)
    return [scored[0][1]], "semantic_identifier"


_RECORD_ID_PRIORITY = (
    "record_id",
    "row_id",
    "emp_id",
    "employee_id",
    "customer_id",
    "user_id",
    "order_id",
    "doc_id",
    "item_id",
    "sample_id",
    "asset_id",
    "file_id",
    "id",
    "uuid",
    "guid",
)


def build_column_lookup(columns: Any) -> Dict[str, str]:
    """Map trimmed lowercase column names -> canonical DataFrame column names."""
    lookup: Dict[str, str] = {}
    if columns is None:
        return lookup
    for col in columns:
        canon = str(col)
        norm = canon.strip().lower()
        if norm and norm not in lookup:
            lookup[norm] = canon
    return lookup


def resolve_column_name(raw_col: Optional[str], col_lookup: Dict[str, str]) -> Optional[str]:
    if raw_col is None:
        return None
    s = str(raw_col).strip()
    if not s:
        return None
    return col_lookup.get(s.lower(), s)


def _norm_record_key(val: Any) -> Optional[str]:
    norm = normalize_scalar_str(val)
    if norm is not None:
        return norm.strip().lower()
    if val is None or is_missing_cell(val):
        return None
    s = str(val).strip().lower()
    return s or None


def build_tabular_record_index(
    df: Optional[pd.DataFrame],
    key_columns: Optional[Sequence[str]] = None,
) -> Dict[str, List[int]]:
    """
    Build lookup mapping normalized record identifiers -> 1-based row numbers in `df`.
    Uses explicit key columns if supplied, or domain-independent semantic Identifier (ID) detection.
    Never indexes grouping keys (such as speaker_id / category / department).
    """
    if df is None or df.empty:
        return {}
    work = df.reset_index(drop=True)
    col_lookup = build_column_lookup(work.columns)

    candidate_cols: List[str] = []
    if key_columns:
        for kcol in key_columns:
            norm = str(kcol).strip().lower()
            if norm in col_lookup and col_lookup[norm] not in candidate_cols:
                candidate_cols.append(col_lookup[norm])
    for prio in _RECORD_ID_PRIORITY:
        if prio in col_lookup and col_lookup[prio] not in candidate_cols:
            candidate_cols.append(col_lookup[prio])
    for kcol in detect_identifier_columns(work, include_semantic=True):
        if kcol not in candidate_cols:
            candidate_cols.append(kcol)

    index: Dict[str, List[int]] = {}
    for col in candidate_cols:
        series_vals = work[col].tolist()
        seen_in_col: Dict[str, List[int]] = {}
        for i, v in enumerate(series_vals):
            k = _norm_record_key(v)
            if k is not None:
                seen_in_col.setdefault(k, []).append(i + 1)
        if not seen_in_col:
            continue
        for k, rnums in seen_in_col.items():
            if k not in index:
                index[k] = rnums
    return index


def resolve_annotation_rows(
    ann: Dict[str, Any],
    *,
    df: Optional[pd.DataFrame] = None,
    rec_index: Optional[Dict[str, List[int]]] = None,
) -> Tuple[Optional[int], List[int]]:
    """
    Resolve an annotation's 1-based (primary_target_row, all_matching_rows) consistently,
    preferring stable `record_id` resolution when indexed so row reordering never misaligns targets.
    """
    n_rows = len(df) if df is not None else None
    raw_row = ann.get("row_number")
    grp_rows = [int(r) for r in (ann.get("duplicate_group_rows") or []) if r is not None]

    rec_rows: List[int] = []
    if rec_index:
        rid_key = _norm_record_key(ann.get("record_id"))
        if rid_key and rid_key in rec_index:
            rec_rows = list(rec_index[rid_key])

    resolved_row: Optional[int] = None
    if len(rec_rows) == 1:
        resolved_row = rec_rows[0]
    elif len(rec_rows) >= 2 and str(ann.get("error_type") or "").strip().lower() != "duplicate":
        resolved_row = rec_rows[0]

    if resolved_row is None and raw_row is not None:
        try:
            r_int = int(raw_row)
            if r_int >= 1 and (n_rows is None or r_int <= n_rows):
                resolved_row = r_int
        except (TypeError, ValueError):
            resolved_row = None

    if resolved_row is None and rec_rows:
        resolved_row = rec_rows[0]

    all_rows = sorted(set(grp_rows or rec_rows or ([resolved_row] if resolved_row is not None else [])))
    if str(ann.get("error_type") or "").strip().lower() == "duplicate" and not grp_rows and len(rec_rows) >= 2:
        resolved_row = rec_rows[-1]

    return resolved_row, all_rows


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
    col_lookup = build_column_lookup(shared_cols)
    primary_id_col: Optional[str] = None
    for prio in _RECORD_ID_PRIORITY:
        if prio in col_lookup:
            primary_id_col = col_lookup[prio]
            break
    if primary_id_col is None and eff_keys:
        primary_id_col = eff_keys[0]

    def _row_rec_id(df_obj: pd.DataFrame, row_idx: int) -> Optional[str]:
        if primary_id_col and primary_id_col in df_obj.columns:
            return normalize_scalar_str(df_obj.iloc[row_idx][primary_id_col])
        return None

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
                            "record_id": _row_rec_id(corr_work, idx),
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
                            "record_id": _row_rec_id(corr_work, idx),
                            "column_name": matched_col,
                            "expected_value": None,
                            "corrupted_value": f"Key duplicate on {matched_col} of Row {matched_primary + 1}",
                            "duplicate_group_rows": [matched_primary + 1, idx + 1],
                            "primary_row": matched_primary + 1,
                            "notes": f"Key-based duplicate on '{matched_col}'",
                        }
                    )

    # Step 2: Align remaining corrupted rows to clean_df rows (by stable key if available)
    non_dup_corr_indices = [i for i in range(n_corr) if i not in extra_dup_indices]

    # Precompute clean numeric stats (excluding Identifier/Postal/Date/Boolean/Categorical columns)
    clean_classifications = classify_all_columns(clean_work)
    col_stats: Dict[str, Tuple[float, float]] = {}
    for col in shared_cols:
        if clean_classifications.get(str(col), {}).get("semantic_type") != "Numerical":
            continue
        num_s = pd.to_numeric(clean_work[col], errors="coerce").dropna()
        if len(num_s) >= 3:
            med = float(num_s.median())
            mad = float((num_s - med).abs().median())
            std = float(num_s.std(ddof=1)) if len(num_s) > 1 else 0.0
            scale = max(mad * 1.4826, std, 1e-9)
            col_stats[str(col)] = (med, scale)

    clean_to_corr = align_tabular_records(
        clean_work,
        corr_work,
        key_columns=key_columns or ([primary_id_col] if primary_id_col else None),
        annotations=annotations,
        require_key_when_unaligned=False,
    )
    row_pairs: List[Tuple[int, int]] = []
    used_corr: Set[int] = set(extra_dup_indices)
    for c_idx in range(n_clean):
        r_idx = clean_to_corr["row_mapping"].get(c_idx)
        if r_idx is not None and r_idx not in used_corr and 0 <= r_idx < n_corr:
            row_pairs.append((c_idx, r_idx))
            used_corr.add(r_idx)
    if not row_pairs and clean_to_corr["alignment_mode"] == "none":
        aligned_len = min(n_clean, len(non_dup_corr_indices))
        row_pairs = [(pos, non_dup_corr_indices[pos]) for pos in range(aligned_len)]

    for c_idx, r_idx in row_pairs:
        clean_row = clean_work.iloc[c_idx]
        corr_row = corr_work.iloc[r_idx]
        row_num = r_idx + 1
        rec_id_val = _row_rec_id(clean_work, c_idx) or _row_rec_id(corr_work, r_idx)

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
                        "record_id": rec_id_val,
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
                            "record_id": rec_id_val,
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
                                "record_id": rec_id_val,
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
                                    "record_id": rec_id_val,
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
                                    "record_id": rec_id_val,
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
                    "record_id": rec_id_val,
                    "column_name": col_name,
                    "expected_value": exp_str,
                    "corrupted_value": corr_str,
                    "notes": "Corrupted value compared to clean reference",
                }
            )

    return annotations


def parse_annotations_payload(
    raw_json: Optional[str],
    *,
    default_source: str = "explicit_verified",
) -> List[Dict[str, Any]]:
    """Parse and validate user-provided JSON ground-truth annotations for all dataset types."""
    if not raw_json or not raw_json.strip():
        return []
    parsed = json.loads(raw_json)
    if isinstance(parsed, dict) and "annotations" in parsed:
        parsed = parsed["annotations"]
    if not isinstance(parsed, list):
        raise ValueError("Ground-truth annotations must be a JSON list of annotation objects.")

    from app.evaluation.schemas import GroundTruthAnnotation

    normalized: List[Dict[str, Any]] = []
    seen_keys: Set[Tuple[Any, ...]] = set()
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            raise ValueError(f"Annotation entry #{idx + 1} must be a JSON object.")
        validated = GroundTruthAnnotation.model_validate(item)
        d = validated.model_dump()
        if d["error_type"] == "statistical_anomaly":
            d["error_type"] = "anomaly"
        if not d.get("annotation_source"):
            d["annotation_source"] = default_source

        dedup_key = (
            d["error_type"],
            d.get("modality"),
            d.get("row_number"),
            d.get("record_id"),
            d.get("column_name"),
            d.get("conversation_id"),
            d.get("turn_number"),
            d.get("asset_path") or d.get("file_id"),
            tuple(sorted(d.get("duplicate_group_rows") or [])),
        )
        if dedup_key in seen_keys:
            raise ValueError(
                f"Duplicate ground-truth annotation entry detected at index {idx} "
                f"(error_type='{d['error_type']}')."
            )
        seen_keys.add(dedup_key)
        normalized.append(d)
    return normalized


def summarize_annotations(
    annotations: Sequence[Dict[str, Any]],
    *,
    annotation_source: str = "none",
) -> Dict[str, Any]:
    by_type: Dict[str, int] = {}
    by_modality: Dict[str, int] = {}
    for ann in annotations:
        et = str(ann.get("error_type") or "unknown")
        by_type[et] = by_type.get(et, 0) + 1
        mod = str(ann.get("modality") or "unspecified")
        by_modality[mod] = by_modality.get(mod, 0) + 1
    return {
        "total": len(annotations),
        "annotation_source": annotation_source if annotations else "none",
        "by_type": by_type,
        "by_modality": by_modality,
    }


def _detect_modalities_from_classification(cls_res: Any, resolved_type: str) -> List[str]:
    if resolved_type != "multimodal":
        return [resolved_type]
    mods: List[str] = []
    sigs = dict(getattr(cls_res, "signals", None) or {})
    if int(sigs.get("audio_count", 0) or 0) > 0 or getattr(cls_res, "recommended_audio_column", None):
        mods.append("audio")
    if int(sigs.get("image_count", 0) or 0) > 0 or getattr(cls_res, "recommended_image_column", None):
        mods.append("image")
    if getattr(cls_res, "recommended_text_column", None) or sigs.get("transcript_column"):
        mods.append("text")
    if int(sigs.get("tabular_metadata_columns", 0) or 0) > 0 or getattr(cls_res, "available_columns", None):
        if "tabular" not in mods:
            mods.append("tabular")
    return mods or ["multimodal"]


def _metadata_bytes_to_dataframe(meta_bytes: bytes, ext: str) -> pd.DataFrame:
    if ext in {"csv", "xlsx", "xls"}:
        return _read_dataframe_from_bytes(meta_bytes, file_type=ext)
    cols, rows = _parse_metadata_sample_from_bytes(meta_bytes, ext)
    return pd.DataFrame(rows, columns=cols)


def _inspect_zip_assets_and_metadata(
    content: bytes,
) -> Tuple[Dict[str, bytes], Optional[pd.DataFrame], List[str], List[str]]:
    """Inspect ZIP archive bytes cleanly without extracting to disk, returning member bytes & primary metadata table."""
    manifest = inspect_zip_manifest(content)
    image_set = set(manifest.get("image_entries") or [])
    meta_entries = list(manifest.get("metadata_entries") or [])
    other_entries = list(manifest.get("other_entries") or [])

    asset_bytes: Dict[str, bytes] = {}
    meta_df: Optional[pd.DataFrame] = None
    asset_errors: List[str] = []

    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        for name in [*(manifest.get("image_entries") or []), *(manifest.get("other_entries") or [])]:
            ext = posixpath.splitext(name)[1].lower().lstrip(".")
            if name in image_set or ext in SUPPORTED_IMAGE_EXTENSIONS or ext in SUPPORTED_AUDIO_EXTENSIONS:
                try:
                    asset_bytes[name] = zf.read(name)
                except Exception as exc:
                    asset_bytes[name] = b""
                    asset_errors.append(f"Archive entry '{name}' could not be read: {exc}")
            elif name in other_entries:
                try:
                    head = zf.open(name, "r").read(64)
                    from app.services.audio_url_service import detect_audio_signature

                    if detect_audio_signature(head):
                        asset_bytes[name] = zf.read(name)
                except Exception:
                    pass

        if meta_entries:
            priority = {"csv": 0, "xlsx": 1, "xls": 2, "json": 3, "jsonl": 4}
            primary_meta = sorted(
                meta_entries,
                key=lambda p: (priority.get(posixpath.splitext(p)[1].lower().lstrip("."), 9), p),
            )[0]
            meta_ext = posixpath.splitext(primary_meta)[1].lower().lstrip(".")
            meta_df = _metadata_bytes_to_dataframe(zf.read(primary_meta), meta_ext)

    return asset_bytes, meta_df, sorted(asset_bytes.keys()), asset_errors


def _probe_single_asset_status(name: str, data: bytes, modality: str) -> Tuple[bool, Optional[str]]:
    if not data:
        return False, "Empty file (0 bytes)"
    if modality == "image":
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.verify()
            return True, None
        except Exception as exc:
            return False, f"Corrupted or invalid image: {exc}"
    if modality == "audio":
        from app.services.audio_url_service import validate_audio_magic_bytes
        import soundfile as sf

        ok_sig, sig_err, _ = validate_audio_magic_bytes(data, posixpath.splitext(name)[1].lower().lstrip("."))
        if not ok_sig:
            return False, sig_err or "Invalid audio signature"
        try:
            info = sf.info(io.BytesIO(data))
            if info.frames <= 0:
                return False, "Empty audio frames"
            return True, None
        except Exception:
            # Compressed formats (MP3/M4A) may require PyAV rather than libsndfile
            try:
                import av

                with av.open(io.BytesIO(data)) as cont:
                    streams = [s for s in cont.streams if s.type == "audio"]
                    if not streams:
                        return False, "No audio stream"
                return True, None
            except Exception as exc:
                return False, f"Corrupted or unreadable audio: {exc}"
    return True, None


def inspect_benchmark_bytes(
    *,
    raw_filename: Optional[str],
    content: bytes,
    max_bytes: int,
    max_mb: int,
    dataset_type_hint: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validate and inspect an uploaded benchmark file across all 6 DataGuard AI dataset types
    reusing `classify_dataset_bytes` without duplicating classification logic.
    """
    from app.evaluation.schemas import EVAL_DATASET_TYPES

    validate_file_size(content, max_bytes=max_bytes, max_mb=max_mb)
    display_name, ext, _ = validate_unified_upload_only(
        raw_filename=raw_filename,
        content=content,
    )
    cls_res = classify_dataset_bytes(raw_filename=display_name, content=content)

    hint = dataset_type_hint.strip().lower() if dataset_type_hint else None
    if hint and hint not in EVAL_DATASET_TYPES:
        raise DatasetValidationError(f"Unsupported dataset type override '{dataset_type_hint}'.")

    supported = list(cls_res.supported_types or [])
    if hint:
        if cls_res.detected_type != hint and hint not in supported:
            raise DatasetValidationError(
                f"Uploaded file '{display_name}' (detected as '{cls_res.detected_type}') "
                f"is incompatible with selected dataset type '{hint}'."
            )
        resolved_type = hint
    elif cls_res.detected_type == "ambiguous":
        # Prefer richer/explicit candidate when ambiguous due to corrupted/missing links
        resolved_type = supported[0] if supported else "tabular"
    else:
        resolved_type = cls_res.detected_type

    modalities = _detect_modalities_from_classification(cls_res, resolved_type)

    info: Dict[str, Any] = {
        "display_filename": display_name,
        "file_type": ext,
        "file_size": len(content),
        "dataset_type": resolved_type,
        "raw_detected_type": cls_res.detected_type,
        "is_ambiguous": bool(cls_res.is_ambiguous),
        "confidence": cls_res.confidence,
        "classification_reason": cls_res.classification_reason,
        "supported_types": supported,
        "detected_modalities": modalities,
        "signals": dict(cls_res.signals or {}),
        "recommended_text_column": cls_res.recommended_text_column,
        "recommended_label_column": cls_res.recommended_label_column,
        "recommended_image_column": cls_res.recommended_image_column,
        "recommended_audio_column": cls_res.recommended_audio_column,
        "columns": list(cls_res.available_columns or []),
        "total_rows": 0,
        "total_columns": len(cls_res.available_columns or []),
        "dataframe": None,
        "preprocessed_records": [],
        "asset_bytes": {},
        "asset_paths": [],
        "record_ids": set(),
        "asset_errors": [],
    }

    if resolved_type == "tabular":
        if ext not in {"csv", "xlsx", "xls"}:
            raise DatasetValidationError(
                f"Tabular dataset requires CSV, XLSX, or XLS format (received '.{ext}')."
            )
        profiled = validate_and_profile_bytes(
            raw_filename=display_name,
            content=content,
            max_bytes=max_bytes,
            max_mb=max_mb,
        )
        df = _read_dataframe_from_bytes(content, file_type=profiled.file_type)
        info["file_type"] = profiled.file_type
        info["total_rows"] = profiled.total_rows
        info["total_columns"] = profiled.total_columns
        info["columns"] = [str(c) for c in df.columns]
        info["dataframe"] = df
        info["record_ids"] = set(build_tabular_record_index(df).keys())
        return info

    if resolved_type == "text":
        prep = preprocess_text_bytes(
            raw_bytes=content,
            file_type=ext,
            selected_text_column=cls_res.recommended_text_column,
            selected_label_column=cls_res.recommended_label_column,
        )
        info["total_rows"] = len(prep.records)
        info["columns"] = list(prep.available_columns or (["text"] if prep.file_type == "txt" else []))
        info["total_columns"] = len(info["columns"]) or 1
        info["preprocessed_records"] = prep.records
        info["record_ids"] = {r.record_id for r in prep.records if r.record_id}
        info["recommended_text_column"] = prep.selected_text_column
        info["recommended_label_column"] = prep.selected_label_column
        return info

    if resolved_type == "conversational":
        prep = preprocess_conversation_bytes(
            raw_bytes=content,
            file_type=ext,
        )
        info["total_rows"] = len(prep.records)
        info["columns"] = list(prep.available_columns or [])
        info["total_columns"] = len(info["columns"])
        info["preprocessed_records"] = prep.records
        info["record_ids"] = {r.record_id for r in prep.records if r.record_id}
        info["conversation_prep"] = prep
        return info

    # image, audio, or multimodal
    if ext in {"zip", "bundle"}:
        asset_bytes, meta_df, asset_paths, asset_errors = _inspect_zip_assets_and_metadata(content)
        info["asset_bytes"] = asset_bytes
        info["asset_paths"] = asset_paths
        info["asset_errors"] = asset_errors
        if meta_df is not None:
            info["dataframe"] = meta_df
            info["columns"] = [str(c) for c in meta_df.columns]
            info["total_columns"] = len(info["columns"])
            info["total_rows"] = int(len(meta_df))
            for id_col in ("record_id", "id", "file_id", "audio_id", "image_id"):
                if id_col in meta_df.columns:
                    info["record_ids"] = {
                        str(v).strip() for v in meta_df[id_col].dropna().tolist() if str(v).strip()
                    }
                    break
        else:
            info["total_rows"] = len(asset_paths)
            info["total_columns"] = 1 if asset_paths else 0
    elif ext in SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_AUDIO_EXTENSIONS:
        info["asset_bytes"] = {display_name: content}
        info["asset_paths"] = [display_name]
        info["total_rows"] = 1
        info["total_columns"] = 1
    else:
        # CSV/XLSX/JSON/JSONL referencing image/audio URLs or local paths (including multimodal tables)
        table_df = _metadata_bytes_to_dataframe(content, ext)
        info["dataframe"] = table_df
        info["columns"] = [str(c) for c in table_df.columns]
        info["total_columns"] = len(info["columns"])
        info["total_rows"] = int(len(table_df))
        for id_col in ("record_id", "id", "file_id", "audio_id", "image_id"):
            if id_col in table_df.columns:
                info["record_ids"] = {
                    str(v).strip() for v in table_df[id_col].dropna().tolist() if str(v).strip()
                }
                break

    return info


def validate_benchmark_compatibility(
    *,
    corr_info: Dict[str, Any],
    clean_info: Optional[Dict[str, Any]] = None,
    cleaned_info: Optional[Dict[str, Any]] = None,
    annotations: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """
    Validate dataset-type compatibility, schema/record/asset alignment across corrupted,
    optional clean reference, and optional AI-cleaned output datasets, plus annotation bounds.
    """
    corr_type = corr_info["dataset_type"]
    warnings: List[str] = list(corr_info.get("asset_errors") or [])
    missing_references: List[str] = []

    if clean_info is not None:
        clean_type = clean_info["dataset_type"]
        if corr_type != clean_type:
            # Allow aligning ambiguous corrupted bundle (e.g. broken paths) to clean reference type if supported
            if corr_info.get("is_ambiguous") and clean_type in (corr_info.get("supported_types") or []):
                corr_info["dataset_type"] = clean_type
                corr_type = clean_type
                warnings.append(
                    f"Corrupted dataset was ambiguous and aligned to clean reference type '{clean_type}'."
                )
            else:
                raise DatasetValidationError(
                    f"Incompatible benchmark pair: corrupted dataset is '{corr_type}' "
                    f"while clean reference dataset is '{clean_type}'."
                )

        if corr_type in {"tabular", "conversational", "text"}:
            c_cols = set(clean_info.get("columns") or [])
            r_cols = set(corr_info.get("columns") or [])
            if c_cols and r_cols and not (c_cols & r_cols):
                raise DatasetValidationError(
                    f"Schema mismatch: clean reference columns {sorted(c_cols)[:8]} share no columns "
                    f"with corrupted dataset columns {sorted(r_cols)[:8]}."
                )
            extra_clean = sorted(c_cols - r_cols)
            if extra_clean:
                warnings.append(f"Clean reference contains extra column(s) absent in corrupted: {extra_clean[:5]}")

        if corr_type in {"image", "audio", "multimodal"}:
            clean_assets = {posixpath.basename(p).lower(): p for p in (clean_info.get("asset_paths") or [])}
            corr_assets = {posixpath.basename(p).lower(): p for p in (corr_info.get("asset_paths") or [])}
            if clean_assets and corr_assets:
                overlap = set(clean_assets) & set(corr_assets)
                if not overlap:
                    raise DatasetValidationError(
                        "Asset mismatch: clean reference and corrupted dataset share zero matching asset filenames."
                    )
                missing_in_corr = sorted(clean_assets[k] for k in (set(clean_assets) - set(corr_assets)))
                if missing_in_corr:
                    missing_references.extend(missing_in_corr[:25])
                    warnings.append(
                        f"{len(missing_in_corr)} reference asset(s) are missing from the corrupted archive."
                    )
            clean_df = clean_info.get("dataframe")
            corr_df = corr_info.get("dataframe")
            if isinstance(clean_df, pd.DataFrame) and isinstance(corr_df, pd.DataFrame):
                c_cols = {str(c) for c in clean_df.columns}
                r_cols = {str(c) for c in corr_df.columns}
                if c_cols and r_cols and not (c_cols & r_cols):
                    raise DatasetValidationError(
                        "Metadata schema mismatch between clean reference and corrupted multimodal dataset."
                    )

    corr_rows = int(corr_info.get("total_rows") or 0)
    if cleaned_info is not None:
        cleaned_type = cleaned_info["dataset_type"]
        if corr_type != cleaned_type:
            raise DatasetValidationError(
                f"Incompatible AI-Cleaned Output: corrupted dataset is '{corr_type}' "
                f"while AI-Cleaned Output dataset is '{cleaned_type}'."
            )

        cleaned_rows = int(cleaned_info.get("total_rows") or 0)
        if corr_rows > 0 and cleaned_rows == 0:
            raise DatasetValidationError("AI-Cleaned Output dataset contains 0 records.")
        if corr_rows > 0 and cleaned_rows > corr_rows:
            raise DatasetValidationError(
                f"Record alignment mismatch: AI-Cleaned Output has {cleaned_rows} rows, "
                f"which exceeds corrupted dataset rows ({corr_rows})."
            )

        if corr_type in {"tabular", "conversational", "text"}:
            out_cols = set(cleaned_info.get("columns") or [])
            r_cols = set(corr_info.get("columns") or [])
            if out_cols and r_cols and not (out_cols & r_cols):
                raise DatasetValidationError(
                    f"Schema mismatch: AI-Cleaned Output columns {sorted(out_cols)[:8]} share no columns "
                    f"with corrupted dataset columns {sorted(r_cols)[:8]}."
                )
            if clean_info is not None:
                c_cols = set(clean_info.get("columns") or [])
                if out_cols and c_cols and not (out_cols & c_cols):
                    raise DatasetValidationError(
                        f"Schema mismatch: AI-Cleaned Output columns {sorted(out_cols)[:8]} share no columns "
                        f"with clean reference columns {sorted(c_cols)[:8]}."
                    )
            missing_cols = sorted(r_cols - out_cols)
            if missing_cols:
                warnings.append(
                    f"AI-Cleaned Output is missing {len(missing_cols)} column(s) present in corrupted input: {missing_cols[:5]}"
                )

        if corr_type in {"image", "audio", "multimodal"}:
            out_assets = {posixpath.basename(p).lower(): p for p in (cleaned_info.get("asset_paths") or [])}
            corr_assets = {posixpath.basename(p).lower(): p for p in (corr_info.get("asset_paths") or [])}
            if out_assets and corr_assets and not (set(out_assets) & set(corr_assets)):
                raise DatasetValidationError(
                    "Asset mismatch: AI-Cleaned Output and corrupted dataset share zero matching asset filenames."
                )
            out_df = cleaned_info.get("dataframe")
            corr_df = corr_info.get("dataframe")
            if isinstance(out_df, pd.DataFrame) and isinstance(corr_df, pd.DataFrame):
                o_cols = {str(c) for c in out_df.columns}
                r_cols = {str(c) for c in corr_df.columns}
                if o_cols and r_cols and not (o_cols & r_cols):
                    raise DatasetValidationError(
                        "Metadata schema mismatch between AI-Cleaned Output and corrupted multimodal dataset."
                    )

        corr_rec_ids = {
            k
            for k in (_norm_record_key(r) for r in (corr_info.get("record_ids") or set()))
            if k is not None
        }
        cleaned_rec_ids = {
            k
            for k in (_norm_record_key(r) for r in (cleaned_info.get("record_ids") or set()))
            if k is not None
        }
        if corr_rec_ids and cleaned_rec_ids and not (corr_rec_ids & cleaned_rec_ids):
            raise DatasetValidationError(
                "Record alignment mismatch: AI-Cleaned Output shares zero matching record identifiers with the corrupted dataset."
            )
        corr_df_align = corr_info.get("dataframe")
        out_df_align = cleaned_info.get("dataframe")
        if isinstance(corr_df_align, pd.DataFrame) and isinstance(out_df_align, pd.DataFrame):
            out_col_map = {str(c).strip().lower(): str(c) for c in out_df_align.columns}
            for c in corr_df_align.columns:
                c_low = str(c).strip().lower()
                if c_low in out_col_map and (
                    c_low in {"id", "record_id", "row_id", "passengerid", "passenger_id", "doc_id"}
                    or c_low.endswith("_id")
                ):
                    c_vals = {
                        _norm_record_key(v)
                        for v in corr_df_align[c].dropna().tolist()
                        if _norm_record_key(v) is not None
                    }
                    o_vals = {
                        _norm_record_key(v)
                        for v in out_df_align[out_col_map[c_low]].dropna().tolist()
                        if _norm_record_key(v) is not None
                    }
                    if c_vals and o_vals and not (c_vals & o_vals):
                        raise DatasetValidationError(
                            f"Record alignment mismatch: AI-Cleaned Output column '{out_col_map[c_low]}' "
                            "shares zero matching record identifiers with the corrupted dataset."
                        )
        if cleaned_info.get("asset_errors"):
            warnings.extend(list(cleaned_info.get("asset_errors") or []))

    # Validate explicit/derived annotations against dataset bounds & known references
    corr_cols = set(str(c) for c in (corr_info.get("columns") or []))
    corr_col_lookup = build_column_lookup(corr_cols)
    known_assets = {p.lower() for p in (corr_info.get("asset_paths") or [])}
    known_basenames = {posixpath.basename(p).lower() for p in known_assets}
    if clean_info:
        for p in clean_info.get("asset_paths") or []:
            known_assets.add(p.lower())
            known_basenames.add(posixpath.basename(p).lower())
    known_record_ids = {
        k
        for k in (_norm_record_key(r) for r in (corr_info.get("record_ids") or set()))
        if k is not None
    }
    if clean_info:
        known_record_ids |= {
            k
            for k in (_norm_record_key(r) for r in (clean_info.get("record_ids") or set()))
            if k is not None
        }

    for idx, ann in enumerate(annotations):
        row_num = ann.get("row_number")
        col_name = ann.get("column_name") or ann.get("field_name")
        rec_id = ann.get("record_id")
        asset_path = ann.get("asset_path") or ann.get("file_id")

        if row_num is not None and corr_rows > 0 and int(row_num) > corr_rows:
            raise DatasetValidationError(
                f"Annotation #{idx + 1} references row_number={row_num}, which exceeds corrupted dataset rows ({corr_rows})."
            )
        if col_name and corr_col_lookup and str(col_name).strip().lower() not in corr_col_lookup:
            # For text TXT single-column files, 'text' is implicitly valid
            if not (corr_type == "text" and corr_info.get("file_type") == "txt" and str(col_name).strip().lower() == "text"):
                raise DatasetValidationError(
                    f"Annotation #{idx + 1} references unknown field/column '{col_name}'."
                )
        if asset_path and (known_assets or known_basenames):
            ap_low = str(asset_path).replace("\\", "/").strip().lower()
            base_low = posixpath.basename(ap_low)
            if ap_low not in known_assets and base_low not in known_basenames:
                raise DatasetValidationError(
                    f"Annotation #{idx + 1} references missing asset '{asset_path}' not found in corrupted or clean reference datasets."
                )
        norm_rec = _norm_record_key(rec_id)
        if norm_rec and known_record_ids and norm_rec not in known_record_ids:
            # Allow synthetic row_<n> references when row_number is omitted
            if not re.fullmatch(r"row_\d+", str(rec_id).lower()):
                raise DatasetValidationError(
                    f"Annotation #{idx + 1} references missing record_id '{rec_id}'."
                )

    return {
        "compatible": True,
        "dataset_type": corr_type,
        "detected_modalities": corr_info.get("detected_modalities") or [corr_type],
        "classification_confidence": corr_info.get("confidence"),
        "classification_reason": corr_info.get("classification_reason"),
        "corrupted_rows": corr_rows,
        "clean_rows": int(clean_info.get("total_rows") or 0) if clean_info else None,
        "cleaned_rows": int(cleaned_info.get("total_rows") or 0) if cleaned_info else None,
        "missing_reference_records": missing_references,
        "warnings": warnings,
    }


def _derive_text_annotations(clean_info: Dict[str, Any], corr_info: Dict[str, Any]) -> List[Dict[str, Any]]:
    clean_recs = list(clean_info.get("preprocessed_records") or [])
    corr_recs = list(corr_info.get("preprocessed_records") or [])
    anns: List[Dict[str, Any]] = []

    seen_sigs: Dict[str, int] = {}
    clean_sig_counts: Dict[str, int] = {}
    for cr in clean_recs:
        txt = (cr.original_text or "").strip()
        clean_sig_counts[txt] = clean_sig_counts.get(txt, 0) + 1

    dup_indices: Set[int] = set()
    if len(corr_recs) > len(clean_recs):
        corr_sig_counts: Dict[str, int] = {}
        for idx, rr in enumerate(corr_recs):
            txt = (rr.original_text or "").strip()
            if not txt:
                continue
            corr_sig_counts[txt] = corr_sig_counts.get(txt, 0) + 1
            if txt in seen_sigs and corr_sig_counts[txt] > clean_sig_counts.get(txt, 0):
                first_rn = seen_sigs[txt] + 1
                dup_indices.add(idx)
                anns.append(
                    {
                        "error_type": "exact_duplicate",
                        "modality": "text",
                        "row_number": rr.row_number,
                        "record_id": rr.record_id,
                        "field_name": rr.field_name or "text",
                        "expected_state": "removed",
                        "corrupted_value": txt[:200],
                        "duplicate_group_rows": [first_rn, rr.row_number],
                        "primary_row": first_rn,
                        "annotation_source": "auto_derived",
                        "notes": "Auto-derived duplicate text record relative to clean reference",
                    }
                )
            else:
                seen_sigs.setdefault(txt, idx)

    non_dup_corr = [r for i, r in enumerate(corr_recs) if i not in dup_indices]
    label_col = corr_info.get("recommended_label_column") or clean_info.get("recommended_label_column") or "label"
    for c_rec, r_rec in zip(clean_recs, non_dup_corr):
        c_txt = "" if c_rec.original_text is None else str(c_rec.original_text).strip()
        r_txt = "" if r_rec.original_text is None else str(r_rec.original_text).strip()
        field = r_rec.field_name or c_rec.field_name or "text"
        if c_txt and not r_txt:
            anns.append(
                {
                    "error_type": "missing_text",
                    "modality": "text",
                    "row_number": r_rec.row_number,
                    "record_id": r_rec.record_id,
                    "field_name": field,
                    "expected_value": c_txt,
                    "corrupted_value": None,
                    "annotation_source": "auto_derived",
                    "notes": "Auto-derived missing text relative to clean reference",
                }
            )
        elif c_txt != r_txt:
            etype = "html_tags" if re.search(r"<[a-zA-Z][^>]*>", r_txt) and not re.search(r"<[a-zA-Z][^>]*>", c_txt) else "text_noise"
            anns.append(
                {
                    "error_type": etype,
                    "modality": "text",
                    "row_number": r_rec.row_number,
                    "record_id": r_rec.record_id,
                    "field_name": field,
                    "expected_value": c_txt,
                    "corrupted_value": r_txt[:300],
                    "annotation_source": "auto_derived",
                    "notes": "Auto-derived text corruption relative to clean reference",
                }
            )
        c_lbl = None if c_rec.label is None else str(c_rec.label).strip()
        r_lbl = None if r_rec.label is None else str(r_rec.label).strip()
        if (c_lbl or "") != (r_lbl or "") and (c_lbl is not None or r_lbl is not None):
            anns.append(
                {
                    "error_type": "label_inconsistency",
                    "modality": "text",
                    "row_number": r_rec.row_number,
                    "record_id": r_rec.record_id,
                    "field_name": label_col,
                    "expected_value": c_lbl,
                    "corrupted_value": r_lbl,
                    "annotation_source": "auto_derived",
                    "notes": "Auto-derived label mismatch relative to clean reference",
                }
            )
    return anns


def _derive_conversational_annotations(clean_info: Dict[str, Any], corr_info: Dict[str, Any]) -> List[Dict[str, Any]]:
    clean_recs = list(clean_info.get("preprocessed_records") or [])
    corr_recs = list(corr_info.get("preprocessed_records") or [])
    anns: List[Dict[str, Any]] = []

    for c_rec, r_rec in zip(clean_recs, corr_recs):
        if (c_rec.conversation_id or "").strip() and not (r_rec.conversation_id or "").strip():
            anns.append(
                {
                    "error_type": "missing_conversation_id",
                    "modality": "conversational",
                    "row_number": r_rec.row_number,
                    "record_id": r_rec.record_id,
                    "conversation_id": c_rec.conversation_id,
                    "turn_number": r_rec.turn_number or c_rec.turn_number,
                    "field_name": "conversation_id",
                    "expected_value": c_rec.conversation_id,
                    "corrupted_value": None,
                    "annotation_source": "auto_derived",
                    "notes": "Auto-derived missing conversation_id",
                }
            )
        if (c_rec.turn_number or "").strip() != (r_rec.turn_number or "").strip():
            etype = "missing_turn_number" if not (r_rec.turn_number or "").strip() else "incorrect_turn_sequence"
            anns.append(
                {
                    "error_type": etype,
                    "modality": "conversational",
                    "row_number": r_rec.row_number,
                    "record_id": r_rec.record_id,
                    "conversation_id": r_rec.conversation_id or c_rec.conversation_id,
                    "turn_number": c_rec.turn_number,
                    "field_name": "turn_number",
                    "expected_value": c_rec.turn_number,
                    "corrupted_value": r_rec.turn_number,
                    "annotation_source": "auto_derived",
                    "notes": "Auto-derived turn number discrepancy",
                }
            )
        if (c_rec.speaker_role or "").strip() != (r_rec.speaker_role or "").strip():
            anns.append(
                {
                    "error_type": "invalid_speaker_role",
                    "modality": "conversational",
                    "row_number": r_rec.row_number,
                    "record_id": r_rec.record_id,
                    "conversation_id": r_rec.conversation_id or c_rec.conversation_id,
                    "turn_number": r_rec.turn_number or c_rec.turn_number,
                    "field_name": "speaker_role",
                    "expected_value": c_rec.speaker_role,
                    "corrupted_value": r_rec.speaker_role,
                    "annotation_source": "auto_derived",
                    "notes": "Auto-derived speaker role corruption",
                }
            )
        c_msg = "" if c_rec.message is None else str(c_rec.message).strip()
        r_msg = "" if r_rec.message is None else str(r_rec.message).strip()
        if c_msg and not r_msg:
            anns.append(
                {
                    "error_type": "empty_message",
                    "modality": "conversational",
                    "row_number": r_rec.row_number,
                    "record_id": r_rec.record_id,
                    "conversation_id": r_rec.conversation_id or c_rec.conversation_id,
                    "turn_number": r_rec.turn_number or c_rec.turn_number,
                    "field_name": "message",
                    "expected_value": c_msg,
                    "corrupted_value": None,
                    "annotation_source": "auto_derived",
                    "notes": "Auto-derived empty message",
                }
            )
        elif c_msg != r_msg:
            etype = "html_tags" if re.search(r"<[a-zA-Z][^>]*>", r_msg) and not re.search(r"<[a-zA-Z][^>]*>", c_msg) else "text_noise"
            anns.append(
                {
                    "error_type": etype,
                    "modality": "conversational",
                    "row_number": r_rec.row_number,
                    "record_id": r_rec.record_id,
                    "conversation_id": r_rec.conversation_id or c_rec.conversation_id,
                    "turn_number": r_rec.turn_number or c_rec.turn_number,
                    "field_name": "message",
                    "expected_value": c_msg,
                    "corrupted_value": r_msg[:300],
                    "annotation_source": "auto_derived",
                    "notes": "Auto-derived message corruption",
                }
            )
        if (c_rec.timestamp or "").strip() != (r_rec.timestamp or "").strip():
            etype = "missing_timestamp" if not (r_rec.timestamp or "").strip() else "invalid_timestamp"
            anns.append(
                {
                    "error_type": etype,
                    "modality": "conversational",
                    "row_number": r_rec.row_number,
                    "record_id": r_rec.record_id,
                    "conversation_id": r_rec.conversation_id or c_rec.conversation_id,
                    "turn_number": r_rec.turn_number or c_rec.turn_number,
                    "field_name": "timestamp",
                    "expected_value": c_rec.timestamp,
                    "corrupted_value": r_rec.timestamp,
                    "annotation_source": "auto_derived",
                    "notes": "Auto-derived timestamp difference",
                }
            )

    if len(corr_recs) > len(clean_recs):
        clean_msgs = {(r.conversation_id, (r.message or "").strip()) for r in clean_recs}
        for idx in range(len(clean_recs), len(corr_recs)):
            rr = corr_recs[idx]
            if (rr.conversation_id, (rr.message or "").strip()) in clean_msgs:
                anns.append(
                    {
                        "error_type": "exact_duplicate",
                        "modality": "conversational",
                        "row_number": rr.row_number,
                        "record_id": rr.record_id,
                        "conversation_id": rr.conversation_id,
                        "turn_number": rr.turn_number,
                        "field_name": "message",
                        "expected_state": "removed",
                        "corrupted_value": (rr.message or "")[:200],
                        "annotation_source": "auto_derived",
                        "notes": "Auto-derived duplicate conversational turn",
                    }
                )
    return anns


def _derive_media_and_multimodal_annotations(
    clean_info: Dict[str, Any],
    corr_info: Dict[str, Any],
    resolved_type: str,
) -> List[Dict[str, Any]]:
    anns: List[Dict[str, Any]] = []
    clean_assets: Dict[str, bytes] = clean_info.get("asset_bytes") or {}
    corr_assets: Dict[str, bytes] = corr_info.get("asset_bytes") or {}

    clean_by_base = {posixpath.basename(k).lower(): (k, v) for k, v in clean_assets.items()}
    corr_by_base = {posixpath.basename(k).lower(): (k, v) for k, v in corr_assets.items()}

    # 1) Check corrupted assets & missing clean assets
    seen_hashes: Dict[str, str] = {}
    clean_hash_counts: Dict[str, int] = {}
    for _, cbytes in clean_assets.items():
        if cbytes:
            h = hashlib.sha256(cbytes).hexdigest()
            clean_hash_counts[h] = clean_hash_counts.get(h, 0) + 1

    corr_hash_counts: Dict[str, int] = {}
    for base, (cpath, rbytes) in sorted(corr_by_base.items()):
        ext = posixpath.splitext(cpath)[1].lower().lstrip(".")
        item_mod = (
            "audio"
            if ext in SUPPORTED_AUDIO_EXTENSIONS or resolved_type == "audio"
            else "image"
        )
        ok, err_reason = _probe_single_asset_status(cpath, rbytes, item_mod)
        if not ok:
            anns.append(
                {
                    "error_type": f"corrupted_{item_mod}",
                    "modality": item_mod,
                    "asset_path": cpath,
                    "file_id": posixpath.basename(cpath),
                    "expected_state": "valid",
                    "corrupted_value": err_reason,
                    "annotation_source": "auto_derived",
                    "notes": f"Auto-derived corrupted {item_mod} file relative to clean reference",
                }
            )
        elif rbytes:
            h = hashlib.sha256(rbytes).hexdigest()
            corr_hash_counts[h] = corr_hash_counts.get(h, 0) + 1
            if h in seen_hashes and corr_hash_counts[h] > clean_hash_counts.get(h, 0):
                anns.append(
                    {
                        "error_type": f"exact_{item_mod}_duplicate",
                        "modality": item_mod,
                        "asset_path": cpath,
                        "file_id": posixpath.basename(cpath),
                        "expected_state": "removed",
                        "corrupted_value": f"Duplicate binary of {seen_hashes[h]}",
                        "annotation_source": "auto_derived",
                        "notes": f"Auto-derived exact {item_mod} duplicate",
                    }
                )
            else:
                seen_hashes.setdefault(h, cpath)

    for base, (orig_path, _) in sorted(clean_by_base.items()):
        if base not in corr_by_base:
            ext = posixpath.splitext(orig_path)[1].lower().lstrip(".")
            item_mod = (
                "audio"
                if ext in SUPPORTED_AUDIO_EXTENSIONS or resolved_type == "audio"
                else "image"
            )
            anns.append(
                {
                    "error_type": f"missing_{item_mod}",
                    "modality": item_mod,
                    "asset_path": orig_path,
                    "file_id": posixpath.basename(orig_path),
                    "expected_state": "present",
                    "corrupted_value": None,
                    "annotation_source": "auto_derived",
                    "notes": f"Auto-derived missing {item_mod} asset absent from corrupted bundle",
                }
            )

    # 2) Paired metadata table differences (for Multimodal or URL-based image/audio tables)
    clean_df = clean_info.get("dataframe")
    corr_df = corr_info.get("dataframe")
    if isinstance(clean_df, pd.DataFrame) and isinstance(corr_df, pd.DataFrame) and not clean_df.empty:
        df_anns = derive_annotations_from_clean_and_corrupted(clean_df, corr_df)
        img_col = corr_info.get("recommended_image_column")
        aud_col = corr_info.get("recommended_audio_column")
        txt_col = corr_info.get("recommended_text_column")
        lbl_col = corr_info.get("recommended_label_column")
        for item in df_anns:
            cname = str(item.get("column_name") or "")
            if img_col and cname == img_col:
                item["modality"] = "image"
            elif aud_col and cname == aud_col:
                item["modality"] = "audio"
            elif txt_col and cname == txt_col:
                item["modality"] = "text"
            elif lbl_col and cname == lbl_col:
                item["modality"] = "image" if "image" in (corr_info.get("detected_modalities") or []) else resolved_type
            else:
                item["modality"] = "tabular" if resolved_type == "multimodal" else resolved_type
            item["annotation_source"] = "auto_derived"
            anns.append(item)

    return anns


def derive_annotations_for_benchmark(
    *,
    clean_info: Dict[str, Any],
    corr_info: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Derive ground-truth annotations between clean & corrupted benchmarks across all 6 dataset types."""
    dtype = corr_info["dataset_type"]
    if dtype == "tabular":
        clean_df = clean_info["dataframe"]
        corr_df = corr_info["dataframe"]
        anns = derive_annotations_from_clean_and_corrupted(clean_df, corr_df)
        for item in anns:
            item["modality"] = "tabular"
            item["annotation_source"] = "auto_derived"
        return anns
    if dtype == "text":
        return _derive_text_annotations(clean_info, corr_info)
    if dtype == "conversational":
        return _derive_conversational_annotations(clean_info, corr_info)
    if dtype in {"image", "audio", "multimodal"}:
        return _derive_media_and_multimodal_annotations(clean_info, corr_info, dtype)
    return []


def _build_full_row_sig(df_obj: pd.DataFrame, idx: int, cols: Sequence[str]) -> Tuple[Optional[str], ...]:
    return tuple(normalize_scalar_str(df_obj.iloc[idx][c]) for c in cols)


def _cell_similarity_score(v1: Any, v2: Any) -> Tuple[float, bool]:
    m1 = is_missing_cell(v1)
    m2 = is_missing_cell(v2)
    if m1 and m2:
        return 0.65, True
    if m1 or m2:
        return 0.30, False
    if values_equivalent(v1, v2):
        return 1.0, True
    s1 = normalize_scalar_str(v1) or str(v1).strip()
    s2 = normalize_scalar_str(v2) or str(v2).strip()
    if s1 and s2:
        ratio = SequenceMatcher(None, s1.lower(), s2.lower()).ratio()
        if ratio >= 0.72:
            return 0.50 + 0.40 * ratio, False
    return 0.0, False


def _extract_gt_alignment_hints(
    annotations: Optional[Sequence[Dict[str, Any]]],
    orig_lookup: Dict[str, str],
) -> Dict[str, Any]:
    dup_groups: List[Dict[str, Any]] = []
    explicit_removed_0based: Set[int] = set()
    gt_cell_expectations: Dict[int, Dict[str, Optional[str]]] = {}
    gt_record_ids: Dict[int, str] = {}

    for ann in annotations or []:
        if not isinstance(ann, dict):
            continue
        etype = str(ann.get("error_type") or "").strip().lower()
        exp_state = str(ann.get("expected_state") or "").strip().lower()
        raw_row = ann.get("row_number")
        row_0: Optional[int] = None
        if raw_row is not None:
            try:
                r_int = int(raw_row)
                if r_int >= 1:
                    row_0 = r_int - 1
            except (TypeError, ValueError):
                row_0 = None
        if row_0 is not None and ann.get("record_id") is not None:
            rk = _norm_record_key(ann.get("record_id"))
            if rk:
                gt_record_ids[row_0] = rk

        if etype == "duplicate" or exp_state == "removed":
            grp_rows_1 = sorted(
                {int(r) for r in (ann.get("duplicate_group_rows") or []) if r is not None and int(r) >= 1}
            )
            if len(grp_rows_1) >= 2:
                raw_primary = ann.get("primary_row")
                p_1 = int(raw_primary) if raw_primary is not None and int(raw_primary) in grp_rows_1 else min(grp_rows_1)
                dup_groups.append(
                    {
                        "rows_0based": {r - 1 for r in grp_rows_1},
                        "primary_0based": p_1 - 1,
                    }
                )
            elif row_0 is not None:
                explicit_removed_0based.add(row_0)
            continue

        raw_col = ann.get("column_name") or ann.get("field_name")
        canon_col = resolve_column_name(raw_col, orig_lookup) if raw_col else None
        if row_0 is not None and canon_col:
            exp_val = None if exp_state == "missing" else normalize_scalar_str(ann.get("expected_value"))
            if exp_val is not None or exp_state == "missing":
                gt_cell_expectations.setdefault(row_0, {})[canon_col] = exp_val

    return {
        "dup_groups": dup_groups,
        "explicit_removed_0based": explicit_removed_0based,
        "gt_cell_expectations": gt_cell_expectations,
        "gt_record_ids": gt_record_ids,
    }


def _select_derived_fingerprint_subsets(
    orig_df: pd.DataFrame,
    shared_cols: List[str],
    max_cols: int = 4,
) -> List[List[str]]:
    """
    Build candidate multi-column composite fingerprint column lists ordered by
    combinatorial discriminating power (no hardcoded column names).
    """
    if len(shared_cols) < 2 or orig_df.empty:
        return []
    n = max(1, len(orig_df))
    col_scores: List[Tuple[float, str]] = []
    for col in shared_cols:
        vals = [_norm_record_key(v) for v in orig_df[col].tolist()]
        nn = [v for v in vals if v is not None]
        if not nn:
            continue
        nn_ratio = len(nn) / n
        uniq_ratio = len(set(nn)) / len(nn)
        col_scores.append((nn_ratio * 0.4 + uniq_ratio * 0.6, col))
    col_scores.sort(key=lambda item: item[0], reverse=True)
    ranked = [c for _s, c in col_scores]
    subsets: List[List[str]] = []

    # Leave-one-out subsets handle single-cell corruptions cleanly across >=3 columns
    if 3 <= len(shared_cols) <= 12:
        for omitted in reversed(ranked):
            cand = [c for c in shared_cols if c != omitted]
            if len(cand) >= 2 and cand not in subsets:
                subsets.append(cand)

    # Top-k subsets (2..min(max_cols, len(ranked)))
    for k in range(min(max_cols, len(ranked)), 1, -1):
        cand = ranked[:k]
        if cand not in subsets:
            subsets.append(cand)

    # Pairwise combinations of top 5 ranked columns
    top_n = ranked[: min(5, len(ranked))]
    for i in range(len(top_n)):
        for j in range(i + 1, len(top_n)):
            pair = [top_n[i], top_n[j]]
            if pair not in subsets:
                subsets.append(pair)
    return subsets


def _classify_deleted_and_ambiguous(
    *,
    n_orig: int,
    n_clean: int,
    row_mapping: Dict[int, Optional[int]],
    reverse_mapping: Dict[int, Optional[int]],
    drops: Set[int],
    gt_hints: Dict[str, Any],
    orig_sigs: List[Tuple[Optional[str], ...]],
    orig_keys_by_idx: Optional[Dict[int, Optional[str]]] = None,
    clean_keys_by_idx: Optional[Dict[int, Optional[str]]] = None,
    orig_key_map: Optional[Dict[str, List[int]]] = None,
    ambiguous_matches: Optional[List[Dict[str, Any]]] = None,
    strategy_breakdown: Optional[Dict[str, int]] = None,
    key_columns: Optional[List[str]] = None,
    alignment_mode: str = "hybrid_multi_strategy",
    duplicate_orig_keys: Optional[List[Dict[str, Any]]] = None,
    duplicate_cleaned_keys: Optional[List[Dict[str, Any]]] = None,
    missing_key_rows_orig: Optional[List[int]] = None,
    missing_key_rows_cleaned: Optional[List[int]] = None,
) -> Dict[str, Any]:
    explicit_removed = set(gt_hints.get("explicit_removed_0based") or set())
    dup_groups = list(gt_hints.get("dup_groups") or [])
    amb_list = list(ambiguous_matches or [])

    # Determine which dropped original rows are legitimately explained by GT duplicate groups
    dup_correctly_removed_0based: Set[int] = set()
    dup_group_resolution: List[Dict[str, Any]] = []
    for gi, grp in enumerate(dup_groups):
        rows_0 = sorted(r for r in grp["rows_0based"] if 0 <= r < n_orig)
        if not rows_0:
            continue
        kept_rows = [r for r in rows_0 if row_mapping.get(r) is not None]
        dropped_rows = [r for r in rows_0 if row_mapping.get(r) is None]
        max_correct_drops = max(0, len(rows_0) - 1)
        # Prefer primary_0based to be kept; if all members identical, any 1 kept canonical copy satisfies deduplication
        identical_group = len({orig_sigs[r] for r in rows_0}) == 1
        primary = grp.get("primary_0based")
        if kept_rows:
            for r in dropped_rows[:max_correct_drops]:
                dup_correctly_removed_0based.add(r)
        else:
            # All copies removed: up to len-1 were redundant duplicates, 1 canonical copy was over-deleted
            grp_added = 0
            for r in dropped_rows:
                if r != primary and grp_added < max_correct_drops:
                    dup_correctly_removed_0based.add(r)
                    grp_added += 1
        status = (
            "correctly_deduplicated"
            if len(kept_rows) == 1 and len(dropped_rows) == len(rows_0) - 1
            else ("partially_deduplicated" if len(kept_rows) > 1 and dropped_rows else ("unremoved_duplicate" if not dropped_rows else "all_copies_deleted"))
        )
        dup_group_resolution.append(
            {
                "group_index": gi + 1,
                "original_rows": [r + 1 for r in rows_0],
                "kept_rows": [r + 1 for r in kept_rows],
                "removed_rows": [r + 1 for r in dropped_rows],
                "identical_content": identical_group,
                "status": status,
            }
        )

    ambiguous_orig_0based: Set[int] = set()
    ambiguous_clean_0based: Set[int] = set()
    for am in amb_list:
        if am.get("original_row_number"):
            ambiguous_orig_0based.add(int(am["original_row_number"]) - 1)
        for cr in am.get("candidate_cleaned_rows") or []:
            ambiguous_clean_0based.add(int(cr) - 1)
        if am.get("cleaned_row_number"):
            ambiguous_clean_0based.add(int(am["cleaned_row_number"]) - 1)

    deleted_records: List[Dict[str, Any]] = []
    correctly_removed_records: List[Dict[str, Any]] = []
    unintentionally_deleted_records: List[Dict[str, Any]] = []
    unmatched_orig_records: List[Dict[str, Any]] = []

    for o_idx in range(n_orig):
        if row_mapping.get(o_idx) is not None:
            continue
        rk = (orig_keys_by_idx or {}).get(o_idx)
        is_expected = o_idx in drops or o_idx in explicit_removed or o_idx in dup_correctly_removed_0based
        is_ambig = (o_idx in ambiguous_orig_0based) and not is_expected
        if is_expected:
            cat = "correctly_removed"
            reason = (
                "Explicitly marked duplicate/redundant removal."
                if o_idx in explicit_removed or o_idx in dup_correctly_removed_0based
                else "Removed by pipeline drop action."
            )
        elif is_ambig:
            cat = "ambiguous_unmatched"
            reason = "Left unaligned because multiple records tied within ambiguity tolerance."
        else:
            cat = "unintentionally_deleted"
            reason = "Original record absent from cleaned dataset without duplicate/removal justification."
        entry = {
            "row_number": o_idx + 1,
            "record_id": rk,
            "expected_drop": is_expected,
            "removal_category": cat,
            "reason": reason,
        }
        deleted_records.append(entry)
        if cat == "correctly_removed":
            correctly_removed_records.append(entry)
        else:
            if cat == "unintentionally_deleted":
                unintentionally_deleted_records.append(entry)
            unmatched_orig_records.append(entry)

    added_records: List[Dict[str, Any]] = []
    newly_added_records: List[Dict[str, Any]] = []
    unmatched_clean_records: List[Dict[str, Any]] = []
    for c_idx in range(n_clean):
        if reverse_mapping.get(c_idx) is not None:
            continue
        ck = (clean_keys_by_idx or {}).get(c_idx)
        if orig_key_map is not None and ck is not None and ck in orig_key_map:
            add_reason = "duplicate_key_in_cleaned"
        elif orig_key_map is not None and ck is not None:
            add_reason = "unexpected_record_id"
        elif c_idx in ambiguous_clean_0based:
            add_reason = "ambiguous_unmatched"
        else:
            add_reason = "newly_added_record"
        a_entry = {
            "cleaned_row_number": c_idx + 1,
            "record_id": ck,
            "reason": add_reason,
            "is_ambiguous": c_idx in ambiguous_clean_0based,
        }
        added_records.append(a_entry)
        unmatched_clean_records.append(a_entry)
        if not a_entry["is_ambiguous"]:
            newly_added_records.append(a_entry)

    mapped_clean_seq = [
        row_mapping[o_idx]
        for o_idx in range(n_orig)
        if row_mapping.get(o_idx) is not None
    ]
    reordered = any(
        mapped_clean_seq[i] > mapped_clean_seq[i + 1]
        for i in range(len(mapped_clean_seq) - 1)
    ) or (n_orig == n_clean and any(row_mapping.get(i) != i for i in range(n_orig)))

    matched_count = len(mapped_clean_seq)
    expected_matchable = max(n_orig - len(correctly_removed_records), n_clean, 0)
    if expected_matchable == 0:
        alignment_accuracy = 100.0
    else:
        alignment_accuracy = round((matched_count / expected_matchable) * 100.0, 2)
    ambiguity_rate_pct = (
        round((len(amb_list) / max(1, n_orig)) * 100.0, 2) if n_orig > 0 else 0.0
    )

    return {
        "key_columns": list(key_columns or []),
        "alignment_mode": alignment_mode,
        "row_mapping": row_mapping,
        "reverse_mapping": reverse_mapping,
        "deleted_records": deleted_records,
        "added_records": added_records,
        "correctly_removed_records": correctly_removed_records,
        "correctly_removed_records_count": len(correctly_removed_records),
        "unintentionally_deleted_records": unintentionally_deleted_records,
        "unintentionally_deleted_records_count": len(unintentionally_deleted_records),
        "newly_added_records": newly_added_records,
        "newly_added_records_count": len(newly_added_records),
        "unmatched_records": {
            "original_unmatched_count": len(unmatched_orig_records),
            "cleaned_unmatched_count": len(unmatched_clean_records),
            "total": len(unmatched_orig_records) + len(unmatched_clean_records),
            "original": unmatched_orig_records[:50],
            "cleaned": unmatched_clean_records[:50],
        },
        "ambiguous_matches": amb_list[:50],
        "ambiguous_matches_count": len(amb_list),
        "ambiguity_rate_pct": ambiguity_rate_pct,
        "alignment_accuracy": alignment_accuracy,
        "matched_records_count": matched_count,
        "strategy_breakdown": dict(strategy_breakdown or {}),
        "duplicate_group_resolution": dup_group_resolution,
        "duplicate_orig_keys": list(duplicate_orig_keys or []),
        "duplicate_cleaned_keys": list(duplicate_cleaned_keys or []),
        "missing_key_rows_orig": list(missing_key_rows_orig or []),
        "missing_key_rows_cleaned": list(missing_key_rows_cleaned or []),
        "reordered": reordered,
    }


def _pair_within_group_by_content(
    rem_orig: List[int],
    rem_clean: List[int],
    orig_work: pd.DataFrame,
    clean_work: pd.DataFrame,
    shared_cols: List[str],
    row_mapping: Dict[int, Optional[int]],
    reverse_mapping: Dict[int, Optional[int]],
    ambiguous_matches: List[Dict[str, Any]],
    strategy_name: str,
    strategy_breakdown: Dict[str, int],
) -> None:
    if not rem_orig or not rem_clean:
        return
    if len(rem_orig) == 1 and len(rem_clean) == 1:
        o_idx, c_idx = rem_orig[0], rem_clean[0]
        row_mapping[o_idx] = c_idx
        reverse_mapping[c_idx] = o_idx
        strategy_breakdown[strategy_name] = strategy_breakdown.get(strategy_name, 0) + 1
        return

    # Identical or multi-row group within same key: greedily pair highest content similarity
    pairs: List[Tuple[float, int, int]] = []
    for o_idx in rem_orig:
        for c_idx in rem_clean:
            if not shared_cols:
                sc = 1.0
            else:
                sc = sum(
                    _cell_similarity_score(orig_work.iloc[o_idx][c], clean_work.iloc[c_idx][c])[0]
                    for c in shared_cols
                ) / len(shared_cols)
            pairs.append((sc, -o_idx, -c_idx))
    pairs.sort(reverse=True)

    used_o: Set[int] = set()
    used_c: Set[int] = set()
    for sc, neg_o, neg_c in pairs:
        o_idx, c_idx = -neg_o, -neg_c
        if o_idx in used_o or c_idx in used_c:
            continue
        row_mapping[o_idx] = c_idx
        reverse_mapping[c_idx] = o_idx
        used_o.add(o_idx)
        used_c.add(c_idx)
        strategy_breakdown[strategy_name] = strategy_breakdown.get(strategy_name, 0) + 1


def align_tabular_records(
    original_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    *,
    key_columns: Optional[Sequence[str]] = None,
    composite_key_columns: Optional[Sequence[str]] = None,
    dropped_indices_0based: Optional[Set[int]] = None,
    annotations: Optional[Sequence[Dict[str, Any]]] = None,
    reference_df: Optional[pd.DataFrame] = None,
    require_key_when_unaligned: bool = True,
) -> Dict[str, Any]:
    """
    Generalized multi-strategy record alignment across tabular datasets.
    Ordered strategies:
      1. Explicit unique identifier column or semantic Identifier (ID) classification.
      2. User-configured composite keys (`composite_key_columns` / multi-column `key_columns`).
      3. Reliable composite record fingerprints (full-row normalized + derived quasi-keys).
      4. Ground-truth record references and duplicate-group annotations.
      5. Content-based similarity matching with strict tie/ambiguity reporting.
    """
    del reference_df  # Reserved for future 3-way anchor extension; GT annotations carry clean hints
    orig_work = original_df.reset_index(drop=True)
    clean_work = cleaned_df.reset_index(drop=True)
    n_orig = len(orig_work)
    n_clean = len(clean_work)
    drops = set(dropped_indices_0based or set())

    orig_lookup = build_column_lookup(orig_work.columns)
    clean_lookup = build_column_lookup(clean_work.columns)
    shared_cols = [
        orig_lookup[norm]
        for norm in orig_lookup
        if norm in clean_lookup
    ]
    shared_clean_cols = [clean_lookup[col.strip().lower()] for col in shared_cols]
    if (n_orig > 0 or n_clean > 0) and not shared_cols and require_key_when_unaligned:
        raise DatasetValidationError(
            "Cannot align tabular datasets that share zero common columns."
        )

    gt_hints = _extract_gt_alignment_hints(annotations, orig_lookup)
    explicit_removed = set(gt_hints["explicit_removed_0based"])
    dup_group_redundant: Set[int] = set()
    dup_group_primaries: Set[int] = set()
    for grp in gt_hints["dup_groups"]:
        prim = grp.get("primary_0based")
        if prim is not None:
            dup_group_primaries.add(prim)
        for r in grp["rows_0based"]:
            if r != prim:
                dup_group_redundant.add(r)

    orig_sigs = [_build_full_row_sig(orig_work, i, shared_cols) for i in range(n_orig)]
    clean_sigs = [_build_full_row_sig(clean_work, i, shared_clean_cols) for i in range(n_clean)]

    requested_keys = list(composite_key_columns or key_columns or [])
    eff_keys, align_mode = resolve_pair_key_columns(
        orig_work,
        clean_work,
        explicit_key_columns=requested_keys if requested_keys else None,
    )
    if eff_keys and align_mode == "explicit_key" and (len(eff_keys) >= 2 or composite_key_columns):
        align_mode = "explicit_key" if len(eff_keys) == 1 else "composite_key"

    strategy_breakdown: Dict[str, int] = {}
    ambiguous_matches: List[Dict[str, Any]] = []

    if eff_keys:
        orig_cols = [orig_lookup[k.strip().lower()] for k in eff_keys]
        clean_cols = [clean_lookup[k.strip().lower()] for k in eff_keys]

        def _extract_key(df_obj: pd.DataFrame, idx: int, cols: List[str]) -> Optional[str]:
            if len(cols) == 1:
                return _norm_record_key(df_obj.iloc[idx][cols[0]])
            parts = [_norm_record_key(df_obj.iloc[idx][c]) for c in cols]
            if all(p is None for p in parts):
                return None
            return " | ".join(p or "" for p in parts)

        orig_key_map: Dict[str, List[int]] = {}
        missing_key_rows_orig: List[int] = []
        orig_keys_by_idx: Dict[int, Optional[str]] = {}
        for i in range(n_orig):
            k = _extract_key(orig_work, i, orig_cols)
            orig_keys_by_idx[i] = k
            if k is None:
                missing_key_rows_orig.append(i + 1)
            else:
                orig_key_map.setdefault(k, []).append(i)

        clean_key_map: Dict[str, List[int]] = {}
        missing_key_rows_cleaned: List[int] = []
        clean_keys_by_idx: Dict[int, Optional[str]] = {}
        for i in range(n_clean):
            k = _extract_key(clean_work, i, clean_cols)
            clean_keys_by_idx[i] = k
            if k is None:
                missing_key_rows_cleaned.append(i + 1)
            else:
                clean_key_map.setdefault(k, []).append(i)

        row_mapping: Dict[int, Optional[int]] = {i: None for i in range(n_orig)}
        reverse_mapping: Dict[int, Optional[int]] = {i: None for i in range(n_clean)}

        for k, o_idxs in orig_key_map.items():
            # Order original candidates: prefer non-dropped and designated primary first
            rem_o = [
                i for i in o_idxs
                if i not in drops and i not in explicit_removed
            ]
            # If cleaning kept a copy of a GT dup group while dropping primary, allow matching redundant copy
            rem_o.sort(
                key=lambda idx: (
                    1 if idx in dup_group_redundant and idx not in dup_group_primaries else 0,
                    idx,
                )
            )
            c_idxs = list(clean_key_map.get(k, []))
            if not c_idxs:
                continue
            if len(rem_o) == 1 and len(c_idxs) == 1:
                o_idx, c_idx = rem_o[0], c_idxs[0]
                row_mapping[o_idx] = c_idx
                reverse_mapping[c_idx] = o_idx
                strategy_breakdown[align_mode] = strategy_breakdown.get(align_mode, 0) + 1
            else:
                # Duplicate keys on one/both sides: align kept copy against most similar content copy
                _pair_within_group_by_content(
                    rem_o,
                    c_idxs,
                    orig_work,
                    clean_work,
                    shared_cols,
                    row_mapping,
                    reverse_mapping,
                    ambiguous_matches,
                    align_mode,
                    strategy_breakdown,
                )

        # Pair remaining unmapped missing-key rows by exact signature then content similarity (never blind zip!)
        rem_missing_o = [r - 1 for r in missing_key_rows_orig if row_mapping.get(r - 1) is None and (r - 1) not in drops]
        rem_missing_c = [r - 1 for r in missing_key_rows_cleaned if reverse_mapping.get(r - 1) is None]
        if rem_missing_o and rem_missing_c:
            _pair_within_group_by_content(
                rem_missing_o,
                rem_missing_c,
                orig_work,
                clean_work,
                shared_cols,
                row_mapping,
                reverse_mapping,
                ambiguous_matches,
                f"{align_mode}_missing_key_content",
                strategy_breakdown,
            )

        duplicate_orig_keys = [
            {"record_id": k, "rows": [i + 1 for i in idxs]}
            for k, idxs in orig_key_map.items()
            if len(idxs) > 1
        ]
        duplicate_cleaned_keys = [
            {"record_id": k, "rows": [i + 1 for i in idxs]}
            for k, idxs in clean_key_map.items()
            if len(idxs) > 1
        ]

        return _classify_deleted_and_ambiguous(
            n_orig=n_orig,
            n_clean=n_clean,
            row_mapping=row_mapping,
            reverse_mapping=reverse_mapping,
            drops=drops,
            gt_hints=gt_hints,
            orig_sigs=orig_sigs,
            orig_keys_by_idx=orig_keys_by_idx,
            clean_keys_by_idx=clean_keys_by_idx,
            orig_key_map=orig_key_map,
            ambiguous_matches=ambiguous_matches,
            strategy_breakdown=strategy_breakdown,
            key_columns=eff_keys,
            alignment_mode=align_mode,
            duplicate_orig_keys=duplicate_orig_keys,
            duplicate_cleaned_keys=duplicate_cleaned_keys,
            missing_key_rows_orig=missing_key_rows_orig,
            missing_key_rows_cleaned=missing_key_rows_cleaned,
        )

    # =========================================================================
    # Strategies 3 -> 4 -> 5 for datasets without a single unique ID column
    # =========================================================================
    if n_orig == 0 and n_clean == 0:
        return _classify_deleted_and_ambiguous(
            n_orig=0,
            n_clean=0,
            row_mapping={},
            reverse_mapping={},
            drops=drops,
            gt_hints=gt_hints,
            orig_sigs=orig_sigs,
            key_columns=[],
            alignment_mode="empty",
        )

    row_mapping = {i: None for i in range(n_orig)}
    reverse_mapping = {i: None for i in range(n_clean)}
    unmatched_o: Set[int] = set(range(n_orig))
    unmatched_c: Set[int] = set(range(n_clean))

    # Do not map explicitly dropped rows when they must be deleted unless no other member survives
    active_o = [
        i for i in range(n_orig)
        if i not in drops and i not in explicit_removed
    ]

    # --- Strategy 3a: Exact normalized full-row signature (handles reordering & exact duplicate groups) ---
    sig_to_orig: Dict[Tuple[Optional[str], ...], List[int]] = {}
    for o_idx in active_o:
        sig_to_orig.setdefault(orig_sigs[o_idx], []).append(o_idx)
    sig_to_clean: Dict[Tuple[Optional[str], ...], List[int]] = {}
    for c_idx in range(n_clean):
        sig_to_clean.setdefault(clean_sigs[c_idx], []).append(c_idx)

    for sig, o_list in sig_to_orig.items():
        c_list = sig_to_clean.get(sig, [])
        if not c_list:
            continue
        # Prefer primary/non-redundant rows inside exact duplicate groups so redundant copies drop cleanly
        ordered_o = sorted(
            o_list,
            key=lambda idx: (
                1 if (idx in dup_group_redundant and idx not in dup_group_primaries) else 0,
                idx,
            ),
        )
        for o_idx, c_idx in zip(ordered_o, c_list):
            if o_idx not in unmatched_o or c_idx not in unmatched_c:
                continue
            row_mapping[o_idx] = c_idx
            reverse_mapping[c_idx] = o_idx
            unmatched_o.discard(o_idx)
            unmatched_c.discard(c_idx)
            strategy_breakdown["exact_fingerprint"] = strategy_breakdown.get("exact_fingerprint", 0) + 1

    # --- Strategy 4: Ground-truth guided clean signature & record_id references ---
    gt_cell_exp = gt_hints["gt_cell_expectations"]
    if unmatched_o and unmatched_c and gt_cell_exp:
        clean_col_pos = {c: idx for idx, c in enumerate(shared_cols)}
        for o_idx in sorted(list(unmatched_o)):
            if o_idx in drops or o_idx in explicit_removed or o_idx not in gt_cell_exp:
                continue
            predicted_sig = list(orig_sigs[o_idx])
            for col, exp_val in gt_cell_exp[o_idx].items():
                if col in clean_col_pos:
                    predicted_sig[clean_col_pos[col]] = exp_val
            pred_t = tuple(predicted_sig)
            cands = [c_idx for c_idx in sorted(unmatched_c) if clean_sigs[c_idx] == pred_t]
            if len(cands) == 1:
                c_idx = cands[0]
                row_mapping[o_idx] = c_idx
                reverse_mapping[c_idx] = o_idx
                unmatched_o.discard(o_idx)
                unmatched_c.discard(c_idx)
                strategy_breakdown["gt_guided"] = strategy_breakdown.get("gt_guided", 0) + 1
            elif len(cands) > 1:
                # Only treat as ambiguous if multiple unmapped orig rows compete non-identically;
                # if cands are exact duplicates of each other, pick first cleanly.
                if len({clean_sigs[c] for c in cands}) == 1 and sum(1 for x in unmatched_o if x in gt_cell_exp) == 1:
                    c_idx = cands[0]
                    row_mapping[o_idx] = c_idx
                    reverse_mapping[c_idx] = o_idx
                    unmatched_o.discard(o_idx)
                    unmatched_c.discard(c_idx)
                    strategy_breakdown["gt_guided"] = strategy_breakdown.get("gt_guided", 0) + 1

    # --- Strategy 3b: Derived composite record fingerprints (quasi-key column subsets) ---
    rem_active_o = sorted(i for i in unmatched_o if i not in drops and i not in explicit_removed)
    if rem_active_o and unmatched_c and len(shared_cols) >= 2:
        fp_subsets = _select_derived_fingerprint_subsets(orig_work, shared_cols)
        for subset in fp_subsets:
            rem_o_now = [i for i in rem_active_o if i in unmatched_o]
            rem_c_now = sorted(unmatched_c)
            if not rem_o_now or not rem_c_now:
                break
            c_sub_cols = [clean_lookup[c.strip().lower()] for c in subset]
            o_fp_map: Dict[Tuple[Optional[str], ...], List[int]] = {}
            c_fp_map: Dict[Tuple[Optional[str], ...], List[int]] = {}
            for o_idx in rem_o_now:
                fp = _build_full_row_sig(orig_work, o_idx, subset)
                if any(v is not None for v in fp):
                    o_fp_map.setdefault(fp, []).append(o_idx)
            for c_idx in rem_c_now:
                fp = _build_full_row_sig(clean_work, c_idx, c_sub_cols)
                if any(v is not None for v in fp):
                    c_fp_map.setdefault(fp, []).append(c_idx)

            # Match only unambiguous unique fingerprint hits (1-to-1 on remaining sets)
            for fp, o_idxs in o_fp_map.items():
                c_idxs = c_fp_map.get(fp, [])
                if len(o_idxs) == 1 and len(c_idxs) == 1:
                    o_idx, c_idx = o_idxs[0], c_idxs[0]
                    # Verify non-trivial non-missing values exist in this subset
                    non_null_vals = sum(1 for v in fp if v is not None)
                    if non_null_vals >= min(2, len(subset)):
                        row_mapping[o_idx] = c_idx
                        reverse_mapping[c_idx] = o_idx
                        unmatched_o.discard(o_idx)
                        unmatched_c.discard(c_idx)
                        strategy_breakdown["derived_composite_fingerprint"] = (
                            strategy_breakdown.get("derived_composite_fingerprint", 0) + 1
                        )

    # --- Strategy 5: Content-based similarity matching with strict ambiguity guard ---
    rem_active_o = sorted(i for i in unmatched_o if i not in drops and i not in explicit_removed)
    rem_active_c = sorted(unmatched_c)
    if rem_active_o and rem_active_c and shared_cols:
        n_cols = len(shared_cols)
        scores: Dict[int, List[Tuple[float, int, int]]] = {}
        min_ratio = 0.50 if n_cols >= 2 else 0.72
        for o_idx in rem_active_o:
            cand_list: List[Tuple[float, int, int]] = []
            for c_idx in rem_active_c:
                tot = 0.0
                exact_non_null = 0
                for col in shared_cols:
                    sc, is_eq = _cell_similarity_score(orig_work.iloc[o_idx][col], clean_work.iloc[c_idx][clean_lookup[col.strip().lower()]])
                    tot += sc
                    if is_eq and not is_missing_cell(orig_work.iloc[o_idx][col]):
                        exact_non_null += 1
                avg = tot / n_cols
                if avg >= min_ratio and (exact_non_null >= 1 or avg >= 0.72):
                    cand_list.append((avg, exact_non_null, c_idx))
            cand_list.sort(key=lambda x: (x[0], x[1], -x[2]), reverse=True)
            if cand_list:
                scores[o_idx] = cand_list

        # Detect ties on original->cleaned side AND cleaned->original side before greedy commitment
        clean_best: Dict[int, List[Tuple[float, int]]] = {}
        for o_idx, cands in scores.items():
            for avg, _ex, c_idx in cands:
                clean_best.setdefault(c_idx, []).append((avg, o_idx))
        for c_idx in clean_best:
            clean_best[c_idx].sort(key=lambda x: (x[0], -x[1]), reverse=True)

        ambig_o_skip: Set[int] = set()
        ambig_c_skip: Set[int] = set()
        for o_idx, cands in scores.items():
            if len(cands) >= 2 and abs(cands[0][0] - cands[1][0]) < 0.03:
                top_cs = [c for s, _e, c in cands if abs(cands[0][0] - s) < 0.03]
                # Only ambiguous if candidate cleaned rows are actually distinct in content
                if len({clean_sigs[c] for c in top_cs}) > 1:
                    ambig_o_skip.add(o_idx)
                    ambig_c_skip.update(top_cs)
                    ambiguous_matches.append(
                        {
                            "side": "original_to_cleaned",
                            "original_row_number": o_idx + 1,
                            "candidate_cleaned_rows": [c + 1 for c in top_cs],
                            "top_score": round(cands[0][0], 4),
                            "reason": "Multiple distinct cleaned rows match within tie margin (< 0.03).",
                        }
                    )

        for c_idx, ocands in clean_best.items():
            if len(ocands) >= 2 and abs(ocands[0][0] - ocands[1][0]) < 0.03:
                top_os = [o for s, o in ocands if abs(ocands[0][0] - s) < 0.03]
                if len({orig_sigs[o] for o in top_os}) > 1:
                    ambig_o_skip.update(top_os)
                    ambig_c_skip.add(c_idx)
                    ambiguous_matches.append(
                        {
                            "side": "cleaned_to_original",
                            "cleaned_row_number": c_idx + 1,
                            "candidate_original_rows": [o + 1 for o in top_os],
                            "original_row_number": top_os[0] + 1,
                            "candidate_cleaned_rows": [c_idx + 1],
                            "top_score": round(ocands[0][0], 4),
                            "reason": "Multiple distinct original rows compete equally for the same cleaned record.",
                        }
                    )

        # Pair surviving high-confidence non-ambiguous pairs
        all_edges: List[Tuple[float, int, int, int]] = []
        for o_idx, cands in scores.items():
            if o_idx in ambig_o_skip:
                continue
            for avg, ex_nn, c_idx in cands:
                if c_idx in ambig_c_skip:
                    continue
                all_edges.append((avg, ex_nn, -o_idx, -c_idx))
        all_edges.sort(reverse=True)
        for avg, _ex, neg_o, neg_c in all_edges:
            o_idx, c_idx = -neg_o, -neg_c
            if o_idx not in unmatched_o or c_idx not in unmatched_c:
                continue
            row_mapping[o_idx] = c_idx
            reverse_mapping[c_idx] = o_idx
            unmatched_o.discard(o_idx)
            unmatched_c.discard(c_idx)
            strategy_breakdown["content_similarity"] = strategy_breakdown.get("content_similarity", 0) + 1

    # Choose dominant human-readable alignment_mode label
    active_strats = [k for k, v in strategy_breakdown.items() if v > 0]
    if len(active_strats) == 1:
        resolved_mode = active_strats[0]
    elif len(active_strats) > 1:
        resolved_mode = "hybrid_multi_strategy"
    elif n_orig > 0 and n_clean == 0:
        resolved_mode = "all_deleted"
    else:
        resolved_mode = "unaligned_no_overlap"

    if (
        require_key_when_unaligned
        and n_orig > 0
        and n_clean > 0
        and sum(strategy_breakdown.values()) == 0
        and not ambiguous_matches
    ):
        raise DatasetValidationError(
            f"Cannot align datasets without a shared identifier or matching record content "
            f"(original has {n_orig} rows, cleaned has {n_clean} rows). "
            f"Configure 'composite_key_columns' or 'modality_config.record_key_columns' explicitly."
        )

    # Also surface duplicate exact groups on orig / cleaned in duplicate_orig_keys / duplicate_cleaned_keys when keyless
    dup_orig_groups_list = [
        {"record_id": f"sig_{i + 1}", "rows": [r + 1 for r in rows]}
        for i, (_sig, rows) in enumerate((s, r) for s, r in sig_to_orig.items() if len(r) > 1)
    ]
    dup_clean_groups_list = [
        {"record_id": f"sig_{i + 1}", "rows": [r + 1 for r in rows]}
        for i, (_sig, rows) in enumerate((s, r) for s, r in sig_to_clean.items() if len(r) > 1)
    ]

    return _classify_deleted_and_ambiguous(
        n_orig=n_orig,
        n_clean=n_clean,
        row_mapping=row_mapping,
        reverse_mapping=reverse_mapping,
        drops=drops,
        gt_hints=gt_hints,
        orig_sigs=orig_sigs,
        ambiguous_matches=ambiguous_matches,
        strategy_breakdown=strategy_breakdown,
        key_columns=[],
        alignment_mode=resolved_mode,
        duplicate_orig_keys=dup_orig_groups_list,
        duplicate_cleaned_keys=dup_clean_groups_list,
    )


def _unified_item_text_sig(item: Dict[str, Any]) -> Tuple[str, ...]:
    """Build modality-agnostic normalized content fingerprint excluding positional `row_number`."""
    ignored = {"row_number", "index", "is_readable", "is_corrupted"}
    parts: List[str] = []
    for k in sorted(item.keys()):
        if k in ignored:
            continue
        v = item.get(k)
        if isinstance(v, (dict, list)):
            continue
        ns = normalize_scalar_str(v)
        parts.append(f"{k}={ns or ''}")
    return tuple(parts)


def align_unified_records(
    original_items: Optional[Sequence[Dict[str, Any]]],
    cleaned_items: Optional[Sequence[Dict[str, Any]]],
    *,
    composite_key_fields: Optional[Sequence[str]] = None,
    annotations: Optional[Sequence[Dict[str, Any]]] = None,
    dropped_indices_0based: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """
    Generalized 5-strategy alignment for non-tabular modality items (text, conversational,
    image, audio, multimodal):
      1. Explicit unique `record_id` / normalized `asset_path` basename.
      2. Composite identity (`conversation_id + turn_number` or explicit `composite_key_fields`).
      3. Modality-appropriate composite content fingerprint (ignoring positional `row_number`).
      4. Ground-truth references & duplicate-group hints.
      5. Text/metadata content similarity matching with strict tie/ambiguity rejection.
    """
    orig_list = list(original_items or [])
    clean_list = list(cleaned_items or [])
    n_orig = len(orig_list)
    n_clean = len(clean_list)
    drops = set(dropped_indices_0based or set())

    def _norm_base(val: Any) -> Optional[str]:
        if not val:
            return None
        s = str(val).replace("\\", "/").strip().lower()
        return posixpath.basename(s) or s

    gt_hints = _extract_gt_alignment_hints(annotations, {})
    explicit_removed = set(gt_hints["explicit_removed_0based"])
    dup_group_redundant: Set[int] = set()
    for grp in gt_hints["dup_groups"]:
        prim = grp.get("primary_0based")
        for r in grp["rows_0based"]:
            if r != prim:
                dup_group_redundant.add(r)

    item_mapping: Dict[int, Optional[int]] = {i: None for i in range(n_orig)}
    reverse_mapping: Dict[int, Optional[int]] = {i: None for i in range(n_clean)}
    unmatched_o: Set[int] = set(range(n_orig))
    unmatched_c: Set[int] = set(range(n_clean))
    strategy_breakdown: Dict[str, int] = {}
    ambiguous_matches: List[Dict[str, Any]] = []

    def _commit(o_idx: int, c_idx: int, strat: str) -> None:
        item_mapping[o_idx] = c_idx
        reverse_mapping[c_idx] = o_idx
        unmatched_o.discard(o_idx)
        unmatched_c.discard(c_idx)
        strategy_breakdown[strat] = strategy_breakdown.get(strat, 0) + 1

    # Helper to extract stable IDs per strategy
    def _extract_primary_id(it: Dict[str, Any]) -> Optional[str]:
        if it.get("record_id") not in (None, ""):
            rk = _norm_record_key(it.get("record_id"))
            if rk:
                return f"rec:{rk}"
        ab = _norm_base(it.get("asset_path") or it.get("image_path") or it.get("audio_path") or it.get("file_id"))
        if ab:
            return f"asset:{ab}"
        return None

    def _extract_composite_id(it: Dict[str, Any]) -> Optional[str]:
        if composite_key_fields:
            vals = [normalize_scalar_str(it.get(f)) for f in composite_key_fields]
            if any(v is not None for v in vals):
                return "comp:" + "|".join(v or "" for v in vals)
        if it.get("conversation_id") and it.get("turn_number") is not None:
            return f"conv:{str(it['conversation_id']).strip().lower()}:{str(it['turn_number']).strip()}"
        return None

    orig_sigs = [_unified_item_text_sig(it) for it in orig_list]
    clean_sigs = [_unified_item_text_sig(it) for it in clean_list]

    # Strategy 1 & 2: Primary unique ID / asset path, then Composite identity
    for strat_name, extractor in (
        ("explicit_or_asset_id", _extract_primary_id),
        ("composite_key", _extract_composite_id),
    ):
        o_map: Dict[str, List[int]] = {}
        c_map: Dict[str, List[int]] = {}
        for o_idx in sorted(unmatched_o):
            if o_idx in drops or o_idx in explicit_removed:
                continue
            k = extractor(orig_list[o_idx])
            if k:
                o_map.setdefault(k, []).append(o_idx)
        for c_idx in sorted(unmatched_c):
            k = extractor(clean_list[c_idx])
            if k:
                c_map.setdefault(k, []).append(c_idx)
        for k, o_idxs in o_map.items():
            c_idxs = c_map.get(k, [])
            if not c_idxs:
                continue
            o_idxs.sort(key=lambda idx: (1 if idx in dup_group_redundant else 0, idx))
            for o_idx, c_idx in zip(o_idxs, c_idxs):
                _commit(o_idx, c_idx, strat_name)

    # Strategy 3: Exact composite fingerprint over non-positional content fields
    if unmatched_o and unmatched_c:
        def _content_fp(it: Dict[str, Any]) -> Optional[Tuple[str, ...]]:
            fields = [
                f"{k}={normalize_scalar_str(it.get(k)) or ''}"
                for k in sorted(it.keys())
                if k not in {"row_number", "record_id", "index", "is_readable", "is_corrupted"}
                and not isinstance(it.get(k), (dict, list))
                and not is_missing_cell(it.get(k))
            ]
            return tuple(fields) if fields else None

        o_fps: Dict[Tuple[str, ...], List[int]] = {}
        c_fps: Dict[Tuple[str, ...], List[int]] = {}
        for o_idx in sorted(unmatched_o):
            if o_idx in drops or o_idx in explicit_removed:
                continue
            fp = _content_fp(orig_list[o_idx])
            if fp:
                o_fps.setdefault(fp, []).append(o_idx)
        for c_idx in sorted(unmatched_c):
            fp = _content_fp(clean_list[c_idx])
            if fp:
                c_fps.setdefault(fp, []).append(c_idx)
        for fp, o_idxs in o_fps.items():
            c_idxs = c_fps.get(fp, [])
            if not c_idxs:
                continue
            o_idxs.sort(key=lambda idx: (1 if idx in dup_group_redundant else 0, idx))
            for o_idx, c_idx in zip(o_idxs, c_idxs):
                _commit(o_idx, c_idx, "composite_fingerprint")

    # Strategy 4: Ground-truth expected content matching on remaining items
    if unmatched_o and unmatched_c and annotations:
        exp_by_row: Dict[int, str] = {}
        for ann in annotations:
            if not isinstance(ann, dict):
                continue
            r_raw = ann.get("row_number")
            ev = ann.get("expected_value")
            if r_raw is not None and ev is not None:
                try:
                    r0 = int(r_raw) - 1
                    exp_by_row[r0] = str(ev).strip().lower()
                except (TypeError, ValueError):
                    pass
        for o_idx in sorted(list(unmatched_o)):
            if o_idx in drops or o_idx in explicit_removed or o_idx not in exp_by_row:
                continue
            exp_txt = exp_by_row[o_idx]
            cands = [
                c_idx
                for c_idx in sorted(unmatched_c)
                if str(clean_list[c_idx].get("text") or clean_list[c_idx].get("transcript") or clean_list[c_idx].get("label") or "").strip().lower()
                == exp_txt
            ]
            if len(cands) == 1:
                _commit(o_idx, cands[0], "gt_guided")

    # Strategy 5: Modality-aware content similarity matching with strict tie/ambiguity rejection
    rem_o = [i for i in sorted(unmatched_o) if i not in drops and i not in explicit_removed]
    rem_c = sorted(unmatched_c)
    if rem_o and rem_c:
        def _item_sim(o_it: Dict[str, Any], c_it: Dict[str, Any]) -> float:
            # Shared scalar keys excluding row_number/record_id
            keys = [
                k for k in o_it.keys()
                if k in c_it and k not in {"row_number", "index", "is_readable", "is_corrupted"}
                and not isinstance(o_it.get(k), (dict, list))
                and not isinstance(c_it.get(k), (dict, list))
            ]
            if not keys:
                return 0.0
            tot = 0.0
            wt = 0.0
            for k in keys:
                w = 2.0 if k in {"text", "message", "transcript", "label", "sha256", "checksum"} else 1.0
                s1 = str(o_it.get(k) or "").strip().lower()
                s2 = str(c_it.get(k) or "").strip().lower()
                if not s1 and not s2:
                    tot += 0.5 * w
                elif s1 == s2:
                    tot += 1.0 * w
                elif k in {"text", "message", "transcript"} and s1 and s2:
                    tot += SequenceMatcher(None, s1, s2).ratio() * w
                elif not s1 or not s2:
                    tot += 0.1 * w
                wt += w
            return tot / max(1e-9, wt)

        o_scores: Dict[int, List[Tuple[float, int]]] = {}
        for o_idx in rem_o:
            cands = []
            for c_idx in rem_c:
                sc = _item_sim(orig_list[o_idx], clean_list[c_idx])
                if sc >= 0.52:
                    cands.append((sc, c_idx))
            cands.sort(key=lambda x: (x[0], -x[1]), reverse=True)
            if cands:
                o_scores[o_idx] = cands

        c_best: Dict[int, List[Tuple[float, int]]] = {}
        for o_idx, cands in o_scores.items():
            for sc, c_idx in cands:
                c_best.setdefault(c_idx, []).append((sc, o_idx))
        for c_idx in c_best:
            c_best[c_idx].sort(key=lambda x: (x[0], -x[1]), reverse=True)

        ambig_o: Set[int] = set()
        ambig_c: Set[int] = set()
        for o_idx, cands in o_scores.items():
            if len(cands) >= 2 and abs(cands[0][0] - cands[1][0]) < 0.03:
                top_cs = [c for s, c in cands if abs(cands[0][0] - s) < 0.03]
                if len({clean_sigs[c] for c in top_cs}) > 1:
                    ambig_o.add(o_idx)
                    ambig_c.update(top_cs)
                    ambiguous_matches.append(
                        {
                            "side": "original_to_cleaned",
                            "original_row_number": orig_list[o_idx].get("row_number") or (o_idx + 1),
                            "candidate_cleaned_rows": [clean_list[c].get("row_number") or (c + 1) for c in top_cs],
                            "top_score": round(cands[0][0], 4),
                            "reason": "Multiple distinct cleaned items match equally well.",
                        }
                    )
        for c_idx, ocands in c_best.items():
            if len(ocands) >= 2 and abs(ocands[0][0] - ocands[1][0]) < 0.03:
                top_os = [o for s, o in ocands if abs(ocands[0][0] - s) < 0.03]
                if len({orig_sigs[o] for o in top_os}) > 1:
                    ambig_o.update(top_os)
                    ambig_c.add(c_idx)
                    ambiguous_matches.append(
                        {
                            "side": "cleaned_to_original",
                            "original_row_number": orig_list[top_os[0]].get("row_number") or (top_os[0] + 1),
                            "cleaned_row_number": clean_list[c_idx].get("row_number") or (c_idx + 1),
                            "candidate_cleaned_rows": [clean_list[c_idx].get("row_number") or (c_idx + 1)],
                            "candidate_original_rows": [orig_list[o].get("row_number") or (o + 1) for o in top_os],
                            "top_score": round(ocands[0][0], 4),
                            "reason": "Multiple distinct original items compete equally for the same cleaned item.",
                        }
                    )

        edges: List[Tuple[float, int, int]] = []
        for o_idx, cands in o_scores.items():
            if o_idx in ambig_o:
                continue
            for sc, c_idx in cands:
                if c_idx not in ambig_c:
                    edges.append((sc, -o_idx, -c_idx))
        edges.sort(reverse=True)
        for _sc, neg_o, neg_c in edges:
            o_idx, c_idx = -neg_o, -neg_c
            if o_idx in unmatched_o and c_idx in unmatched_c:
                _commit(o_idx, c_idx, "content_similarity")

    active_strats = [k for k, v in strategy_breakdown.items() if v > 0]
    mode = (
        active_strats[0]
        if len(active_strats) == 1
        else ("hybrid_multi_strategy" if len(active_strats) > 1 else ("all_deleted" if n_orig > 0 and n_clean == 0 else "unaligned"))
    )
    res = _classify_deleted_and_ambiguous(
        n_orig=n_orig,
        n_clean=n_clean,
        row_mapping=item_mapping,
        reverse_mapping=reverse_mapping,
        drops=drops,
        gt_hints=gt_hints,
        orig_sigs=orig_sigs,
        orig_keys_by_idx={i: orig_list[i].get("record_id") for i in range(n_orig)},
        clean_keys_by_idx={i: clean_list[i].get("record_id") for i in range(n_clean)},
        ambiguous_matches=ambiguous_matches,
        strategy_breakdown=strategy_breakdown,
        key_columns=list(composite_key_fields or []),
        alignment_mode=mode,
    )
    res["item_mapping"] = item_mapping
    return res


def build_row_alignment(
    original_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    dropped_indices_0based: Optional[Set[int]] = None,
    key_columns: Optional[Sequence[str]] = None,
    annotations: Optional[Sequence[Dict[str, Any]]] = None,
    reference_df: Optional[pd.DataFrame] = None,
) -> Dict[int, Optional[int]]:
    """
    Map 0-based original/corrupted DataFrame row index -> 0-based cleaned DataFrame row index (or None if dropped).
    Uses the generalized multi-strategy record aligner (explicit/semantic IDs, composite keys,
    composite record fingerprints, GT hints, and content similarity).
    """
    aligned = align_tabular_records(
        original_df,
        cleaned_df,
        key_columns=key_columns,
        dropped_indices_0based=dropped_indices_0based,
        annotations=annotations,
        reference_df=reference_df,
        require_key_when_unaligned=False,
    )
    return aligned["row_mapping"]
