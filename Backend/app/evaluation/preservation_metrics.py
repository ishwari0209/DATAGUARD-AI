"""Unified Modality-Specific Valid Data Preservation Evaluation."""

from __future__ import annotations

import posixpath
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

from app.evaluation.benchmark_manager import (
    align_tabular_records,
    align_unified_records,
    build_column_lookup,
    build_tabular_record_index,
    is_missing_cell,
    normalize_scalar_str,
    resolve_annotation_rows,
    resolve_column_name,
    values_equivalent,
)
from app.evaluation.correction_metrics import _extract_dropped_orig_indices


def evaluate_preservation(
    original_df: pd.DataFrame,
    cleaned_df: Optional[pd.DataFrame],
    has_ground_truth: bool,
    annotations: Sequence[Dict[str, Any]],
    suggestions: Sequence[Any],
    explicit_cleaned_output: bool = False,
    clean_ref_df: Optional[pd.DataFrame] = None,
    key_columns: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate whether originally valid cells and valid rows were preserved without
    accidental modifications or unintended deletions.
    Formula: Preservation Rate = (Valid Original Data Preserved / Total Original Valid Data) * 100
    """
    if cleaned_df is None:
        return {
            "available": False,
            "reason": "No cleaned dataset export is available yet to compare against the original dataset.",
            "ground_truth_verified": has_ground_truth,
            "preservation_rate": None,
            "total_original_valid_cells": 0,
            "preserved_valid_cells": 0,
            "modified_valid_cells_count": 0,
            "total_original_valid_rows": 0,
            "preserved_valid_rows": 0,
            "unintended_deleted_rows_count": 0,
            "modified_valid_cells": [],
            "unintended_deleted_rows": [],
        }

    orig_work = original_df.reset_index(drop=True)
    clean_work = cleaned_df.reset_index(drop=True)
    shared_cols = [str(c) for c in orig_work.columns if str(c) in set(str(cc) for cc in clean_work.columns)]

    if orig_work.empty or not shared_cols:
        return {
            "available": False,
            "reason": "Dataset has no rows or shared columns to evaluate data preservation.",
            "ground_truth_verified": has_ground_truth,
            "preservation_rate": None,
            "total_original_valid_cells": 0,
            "preserved_valid_cells": 0,
            "modified_valid_cells_count": 0,
            "total_original_valid_rows": 0,
            "preserved_valid_rows": 0,
            "unintended_deleted_rows_count": 0,
            "modified_valid_cells": [],
            "unintended_deleted_rows": [],
        }

    col_lookup = build_column_lookup(orig_work.columns)
    rec_index = build_tabular_record_index(orig_work, key_columns=key_columns)
    clean_ref_cols = build_column_lookup(clean_ref_df.columns) if clean_ref_df is not None else {}
    clean_ref_align = (
        align_tabular_records(
            orig_work,
            clean_ref_df,
            key_columns=key_columns,
            require_key_when_unaligned=False,
        )["row_mapping"]
        if clean_ref_df is not None
        else {}
    )

    corrupted_cells: Set[Tuple[int, str]] = set()
    removable_rows_0based: Set[int] = set()

    if has_ground_truth and annotations:
        for ann in annotations:
            etype = str(ann.get("error_type") or "").strip().lower()
            exp_state = str(ann.get("expected_state") or "").strip().lower()
            row_num, all_rows = resolve_annotation_rows(ann, df=orig_work, rec_index=rec_index)
            col_name = resolve_column_name(ann.get("column_name") or ann.get("field_name"), col_lookup)
            if etype == "duplicate" or exp_state == "removed":
                grp_rows = [int(r) for r in (ann.get("duplicate_group_rows") or []) if r is not None] or list(all_rows)
                primary = ann.get("primary_row")
                if len(grp_rows) >= 2:
                    eff_primary = int(primary) if primary is not None else min(grp_rows)
                    for r in grp_rows:
                        if r != eff_primary:
                            removable_rows_0based.add(r - 1)
                elif row_num is not None:
                    removable_rows_0based.add(int(row_num) - 1)
            elif row_num is not None and col_name:
                corrupted_cells.add((int(row_num), col_name))
    else:
        for s in suggestions:
            status_val = s.get("status") if isinstance(s, dict) else getattr(s, "status", None)
            if status_val != "applied":
                continue
            act = s.get("action_type") if isinstance(s, dict) else getattr(s, "action_type", None)
            row_num = s.get("row_number") if isinstance(s, dict) else getattr(s, "row_number", None)
            col_name = resolve_column_name(
                s.get("target_column") if isinstance(s, dict) else getattr(s, "target_column", None),
                col_lookup,
            )
            ev = (s.get("evidence") if isinstance(s, dict) else getattr(s, "evidence", None)) or {}
            ref_vals = ev.get("reference_values") if isinstance(ev, dict) else {}
            if not isinstance(ref_vals, dict):
                ref_vals = {}
            if act in ("drop_duplicate_row", "remove_record", "remove_row") and row_num:
                removable_rows_0based.add(int(row_num) - 1)
            elif act in ("keep_one_remove_duplicates", "merge_records", "keep_original_delete_copy", "delete_copies", "keep_one"):
                grp_rows = ev.get("row_numbers") or ref_vals.get("row_numbers") or ([row_num] if row_num else [])
                primary = ev.get("primary_row") or ref_vals.get("primary_row") or (grp_rows[0] if grp_rows else None)
                for r in grp_rows:
                    if r is not None and r != primary:
                        removable_rows_0based.add(int(r) - 1)
            elif row_num and col_name:
                corrupted_cells.add((int(row_num), col_name))

    dropped_orig = _extract_dropped_orig_indices(suggestions)
    alignment_info = align_tabular_records(
        orig_work,
        clean_work,
        key_columns=key_columns,
        dropped_indices_0based=dropped_orig,
        annotations=annotations,
        reference_df=clean_ref_df,
        require_key_when_unaligned=explicit_cleaned_output,
    )
    row_align = alignment_info["row_mapping"]
    eff_key_cols = alignment_info["key_columns"]

    # Recognize valid canonical member choice inside duplicate groups:
    # if cleaning dropped an unmapped member of a duplicate group while retaining a canonical copy,
    # treat the dropped member as removable rather than unintended deletion.
    correctly_removed_set: Set[int] = {
        int(d["row_number"]) - 1
        for d in alignment_info.get("correctly_removed_records") or []
        if d.get("row_number") is not None
    }
    for grp_res in alignment_info.get("duplicate_group_resolution") or []:
        if grp_res.get("kept_rows"):
            for r_1 in grp_res.get("removed_rows") or []:
                correctly_removed_set.add(int(r_1) - 1)

    def _row_record_key(o_idx: int) -> Optional[str]:
        if len(eff_key_cols) == 1 and eff_key_cols[0] in orig_work.columns:
            return normalize_scalar_str(orig_work.iloc[o_idx][eff_key_cols[0]])
        if len(eff_key_cols) > 1:
            parts = [
                normalize_scalar_str(orig_work.iloc[o_idx][kc])
                for kc in eff_key_cols
                if kc in orig_work.columns
            ]
            return " | ".join(p or "" for p in parts) if any(p is not None for p in parts) else None
        return None

    total_valid_rows = 0
    preserved_valid_rows = 0
    unintended_deleted_rows: List[int] = []
    unintended_deleted_records: List[Dict[str, Any]] = []

    total_valid_cells = 0
    preserved_valid_cells = 0
    modified_valid_cells: List[Dict[str, Any]] = []
    modified_records: Set[int] = set()
    pre_existing_missing_preserved_count = 0
    pre_existing_missing_imputed_count = 0
    modified_non_missing_valid_cells_count = 0

    for o_idx in range(len(orig_work)):
        if o_idx in removable_rows_0based or o_idx in correctly_removed_set:
            continue
        row_num = o_idx + 1
        rec_key = _row_record_key(o_idx)
        total_valid_rows += 1
        c_idx = row_align.get(o_idx)

        if c_idx is None or not (0 <= c_idx < len(clean_work)):
            unintended_deleted_rows.append(row_num)
            unintended_deleted_records.append(
                {
                    "row_number": row_num,
                    "record_id": rec_key,
                    "reason": "Record absent from cleaned output",
                }
            )
            for col in shared_cols:
                if (row_num, col) not in corrupted_cells:
                    total_valid_cells += 1
            continue

        row_all_valid_preserved = True
        ref_idx_0 = clean_ref_align.get(o_idx) if clean_ref_df is not None else None
        for col in shared_cols:
            if (row_num, col) in corrupted_cells:
                continue
            total_valid_cells += 1
            orig_val = orig_work.iloc[o_idx][col]
            clean_val = clean_work.iloc[c_idx][col]
            is_pre_miss = is_missing_cell(orig_val)
            if is_pre_miss and clean_ref_df is not None and ref_idx_0 is not None and 0 <= ref_idx_0 < len(clean_ref_df):
                ref_col = resolve_column_name(col, clean_ref_cols)
                if ref_col and ref_col in clean_ref_df.columns:
                    is_pre_miss = is_missing_cell(clean_ref_df.iloc[ref_idx_0][ref_col])

            if values_equivalent(orig_val, clean_val):
                preserved_valid_cells += 1
                if is_pre_miss:
                    pre_existing_missing_preserved_count += 1
            else:
                row_all_valid_preserved = False
                modified_records.add(row_num)
                if is_pre_miss:
                    pre_existing_missing_imputed_count += 1
                else:
                    modified_non_missing_valid_cells_count += 1
                modified_valid_cells.append(
                    {
                        "row_number": row_num,
                        "record_id": rec_key,
                        "cleaned_row_number": int(c_idx) + 1,
                        "column_name": col,
                        "original_value": "[null]" if is_missing_cell(orig_val) else normalize_scalar_str(orig_val),
                        "cleaned_value": "[null]" if is_missing_cell(clean_val) else normalize_scalar_str(clean_val),
                        "is_pre_existing_missing": bool(is_pre_miss),
                    }
                )
        if row_all_valid_preserved:
            preserved_valid_rows += 1

    preservation_rate = (
        round((preserved_valid_cells / total_valid_cells) * 100.0, 2)
        if total_valid_cells > 0
        else None
    )

    reason = None
    if not has_ground_truth:
        reason = (
            "Evaluated against non-targeted cells in the original dataset because "
            "ground-truth annotations were not provided."
        )
    amb_cnt = int(alignment_info.get("ambiguous_matches_count") or 0)
    if amb_cnt > 0:
        amb_note = f"{amb_cnt} record match(es) were left unaligned due to ambiguous content ties."
        reason = f"{reason} {amb_note}".strip() if reason else amb_note

    return {
        "available": total_valid_cells > 0,
        "reason": reason,
        "ground_truth_verified": bool(has_ground_truth and annotations),
        "preservation_rate": preservation_rate,
        "total_original_valid_cells": total_valid_cells,
        "preserved_valid_cells": preserved_valid_cells,
        "modified_valid_cells_count": len(modified_valid_cells),
        "modified_non_missing_valid_cells_count": modified_non_missing_valid_cells_count,
        "pre_existing_missing_preserved_count": pre_existing_missing_preserved_count,
        "pre_existing_missing_imputed_count": pre_existing_missing_imputed_count,
        "modified_records_count": len(modified_records),
        "total_original_valid_rows": total_valid_rows,
        "preserved_valid_rows": preserved_valid_rows,
        "unintended_deleted_rows_count": len(unintended_deleted_rows),
        "correctly_removed_records_count": alignment_info.get("correctly_removed_records_count", 0),
        "newly_added_records_count": alignment_info.get("newly_added_records_count", len(alignment_info["added_records"])),
        "added_records_count": len(alignment_info["added_records"]),
        "unmatched_records_count": (alignment_info.get("unmatched_records") or {}).get("total", 0),
        "ambiguous_matches_count": amb_cnt,
        "modified_valid_cells": modified_valid_cells[:50],
        "unintended_deleted_rows": unintended_deleted_rows[:50],
        "unintended_deleted_records": unintended_deleted_records[:50],
        "correctly_removed_records": (alignment_info.get("correctly_removed_records") or [])[:50],
        "added_records": alignment_info["added_records"][:50],
        "ambiguous_matches": (alignment_info.get("ambiguous_matches") or [])[:50],
        "record_alignment": {
            "key_columns": eff_key_cols,
            "alignment_mode": alignment_info["alignment_mode"],
            "alignment_accuracy": alignment_info.get("alignment_accuracy"),
            "ambiguity_rate_pct": alignment_info.get("ambiguity_rate_pct", 0.0),
            "reordered": alignment_info["reordered"],
            "strategy_breakdown": alignment_info.get("strategy_breakdown", {}),
            "duplicate_group_resolution": alignment_info.get("duplicate_group_resolution", []),
            "duplicate_orig_keys_count": len(alignment_info["duplicate_orig_keys"]),
            "duplicate_cleaned_keys_count": len(alignment_info["duplicate_cleaned_keys"]),
            "missing_key_rows_orig_count": len(alignment_info["missing_key_rows_orig"]),
            "missing_key_rows_cleaned_count": len(alignment_info["missing_key_rows_cleaned"]),
        },
    }


def _norm_asset_base(val: Optional[str]) -> Optional[str]:
    if not val:
        return None
    norm = str(val).replace("\\", "/").strip().lower()
    return posixpath.basename(norm) or norm


def evaluate_unified_preservation(
    *,
    dataset_type: str,
    corrupted_items: Sequence[Dict[str, Any]],
    cleaned_items: Optional[Sequence[Dict[str, Any]]],
    has_ground_truth: bool,
    annotations: Sequence[Dict[str, Any]],
    compare_fields: Sequence[str],
    composite_key_fields: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate valid record, message, metadata, and media asset preservation across Text,
    Conversational, Image, Audio, and Multimodal datasets using generalized 5-strategy alignment.
    """
    if cleaned_items is None:
        return {
            "available": False,
            "reason": "No cleaned dataset output is available yet to compare preservation.",
            "ground_truth_verified": has_ground_truth,
            "preservation_rate": None,
            "total_original_valid_cells": 0,
            "preserved_valid_cells": 0,
            "modified_valid_cells_count": 0,
            "total_original_valid_rows": 0,
            "preserved_valid_rows": 0,
            "unintended_deleted_rows_count": 0,
            "modified_valid_cells": [],
            "unintended_deleted_rows": [],
        }

    if not corrupted_items:
        return {
            "available": False,
            "reason": f"No records available to evaluate preservation for '{dataset_type}'.",
            "ground_truth_verified": has_ground_truth,
            "preservation_rate": None,
            "total_original_valid_cells": 0,
            "preserved_valid_cells": 0,
            "modified_valid_cells_count": 0,
            "total_original_valid_rows": 0,
            "preserved_valid_rows": 0,
            "unintended_deleted_rows_count": 0,
            "modified_valid_cells": [],
            "unintended_deleted_rows": [],
        }

    corrupted_locators: Set[Tuple[Optional[int], Optional[str], Optional[str]]] = set()
    removable_rows: Set[int] = set()
    removable_assets: Set[str] = set()

    for ann in annotations or []:
        etype = str(ann.get("error_type") or "").strip().lower()
        rnum = ann.get("row_number")
        fld = ann.get("field_name") or ann.get("column_name")
        abase = _norm_asset_base(ann.get("asset_path") or ann.get("file_id"))
        if ann.get("expected_state") == "removed" or "duplicate" in etype:
            grp = [int(r) for r in (ann.get("duplicate_group_rows") or []) if r is not None]
            prim = ann.get("primary_row")
            if grp and prim is not None:
                for r in grp:
                    if r != int(prim):
                        removable_rows.add(r)
            elif rnum is not None:
                removable_rows.add(int(rnum))
            if abase:
                removable_assets.add(abase)
        else:
            corrupted_locators.add(
                (int(rnum) if rnum is not None else None, str(fld).lower() if fld else None, abase)
            )

    orig_list = list(corrupted_items)
    clean_list = list(cleaned_items)
    alignment_info = align_unified_records(
        orig_list,
        clean_list,
        composite_key_fields=composite_key_fields,
        annotations=annotations,
    )
    item_mapping = alignment_info["item_mapping"]
    correctly_removed_0based: Set[int] = {
        int(d["row_number"]) - 1
        for d in alignment_info.get("correctly_removed_records") or []
        if d.get("row_number") is not None
    }
    for grp_res in alignment_info.get("duplicate_group_resolution") or []:
        if grp_res.get("kept_rows"):
            for r_1 in grp_res.get("removed_rows") or []:
                correctly_removed_0based.add(int(r_1) - 1)

    total_valid_rows = 0
    preserved_valid_rows = 0
    unintended_deleted_rows: List[int] = []
    unintended_deleted_records: List[Dict[str, Any]] = []
    total_valid_cells = 0
    preserved_valid_cells = 0
    modified_valid_cells: List[Dict[str, Any]] = []

    for idx, orig in enumerate(orig_list):
        row_num = orig.get("row_number") or (idx + 1)
        rec_id = str(orig["record_id"]) if orig.get("record_id") else None
        asset_base = _norm_asset_base(orig.get("asset_path"))
        if (
            idx in correctly_removed_0based
            or row_num in removable_rows
            or (asset_base and asset_base in removable_assets)
        ):
            continue

        total_valid_rows += 1
        c_idx = item_mapping.get(idx)
        matched = clean_list[c_idx] if (c_idx is not None and 0 <= c_idx < len(clean_list)) else None

        row_fields = [f for f in compare_fields if f in orig]
        if matched is None:
            unintended_deleted_rows.append(int(row_num))
            unintended_deleted_records.append(
                {
                    "row_number": int(row_num),
                    "record_id": rec_id,
                    "reason": "Record absent from cleaned output",
                }
            )
            for f in row_fields:
                if (int(row_num), f.lower(), None) not in corrupted_locators:
                    total_valid_cells += 1
            if not row_fields:
                total_valid_cells += 1
            continue

        row_ok = True
        if not row_fields:
            total_valid_cells += 1
            if orig.get("sha256_hash") == matched.get("sha256_hash") or matched.get("is_readable"):
                preserved_valid_cells += 1
            else:
                row_ok = False
                modified_valid_cells.append(
                    {
                        "row_number": int(row_num),
                        "record_id": rec_id,
                        "column_name": "asset",
                        "original_value": orig.get("asset_path"),
                        "cleaned_value": matched.get("asset_path"),
                    }
                )
        else:
            for f in row_fields:
                if (int(row_num), f.lower(), None) in corrupted_locators or (
                    None, None, asset_base
                ) in corrupted_locators:
                    continue
                total_valid_cells += 1
                if values_equivalent(orig.get(f), matched.get(f)):
                    preserved_valid_cells += 1
                else:
                    row_ok = False
                    modified_valid_cells.append(
                        {
                            "row_number": int(row_num),
                            "record_id": rec_id,
                            "column_name": f,
                            "original_value": normalize_scalar_str(orig.get(f)),
                            "cleaned_value": normalize_scalar_str(matched.get(f)),
                        }
                    )
        if row_ok:
            preserved_valid_rows += 1

    preservation_rate = (
        round((preserved_valid_cells / total_valid_cells) * 100.0, 2)
        if total_valid_cells > 0
        else None
    )

    reason = (
        None
        if has_ground_truth
        else "Evaluated preservation against non-targeted original valid items."
    )
    amb_cnt = int(alignment_info.get("ambiguous_matches_count") or 0)
    if amb_cnt > 0:
        amb_note = f"{amb_cnt} item match(es) were left unaligned due to ambiguous ties."
        reason = f"{reason} {amb_note}".strip() if reason else amb_note

    return {
        "available": total_valid_cells > 0,
        "reason": reason,
        "ground_truth_verified": bool(has_ground_truth and annotations),
        "preservation_rate": preservation_rate,
        "total_original_valid_cells": total_valid_cells,
        "preserved_valid_cells": preserved_valid_cells,
        "modified_valid_cells_count": len(modified_valid_cells),
        "total_original_valid_rows": total_valid_rows,
        "preserved_valid_rows": preserved_valid_rows,
        "unintended_deleted_rows_count": len(unintended_deleted_rows),
        "correctly_removed_records_count": alignment_info.get("correctly_removed_records_count", 0),
        "newly_added_records_count": alignment_info.get("newly_added_records_count", 0),
        "added_records_count": len(alignment_info.get("added_records") or []),
        "unmatched_records_count": (alignment_info.get("unmatched_records") or {}).get("total", 0),
        "ambiguous_matches_count": amb_cnt,
        "modified_valid_cells": modified_valid_cells[:50],
        "unintended_deleted_rows": unintended_deleted_rows[:50],
        "unintended_deleted_records": unintended_deleted_records[:50],
        "correctly_removed_records": (alignment_info.get("correctly_removed_records") or [])[:50],
        "added_records": (alignment_info.get("added_records") or [])[:50],
        "ambiguous_matches": (alignment_info.get("ambiguous_matches") or [])[:50],
        "record_alignment": {
            "key_columns": alignment_info.get("key_columns") or [],
            "alignment_mode": alignment_info.get("alignment_mode"),
            "alignment_accuracy": alignment_info.get("alignment_accuracy"),
            "ambiguity_rate_pct": alignment_info.get("ambiguity_rate_pct", 0.0),
            "reordered": alignment_info.get("reordered", False),
            "strategy_breakdown": alignment_info.get("strategy_breakdown", {}),
            "duplicate_group_resolution": alignment_info.get("duplicate_group_resolution", []),
        },
    }
