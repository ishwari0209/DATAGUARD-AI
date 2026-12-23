from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

from app.evaluation.benchmark_manager import (
    build_row_alignment,
    is_missing_cell,
    normalize_scalar_str,
    values_equivalent,
)
from app.evaluation.correction_metrics import _extract_dropped_orig_indices


def evaluate_preservation(
    original_df: pd.DataFrame,
    cleaned_df: Optional[pd.DataFrame],
    has_ground_truth: bool,
    annotations: Sequence[Dict[str, Any]],
    suggestions: Sequence[Any],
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

    # Build sets of non-valid (corrupted/removable) cells and removable duplicate rows
    corrupted_cells: Set[Tuple[int, str]] = set()
    removable_rows_0based: Set[int] = set()

    if has_ground_truth and annotations:
        for ann in annotations:
            etype = str(ann.get("error_type") or "").strip().lower()
            row_num = ann.get("row_number")
            col_name = ann.get("column_name")
            if etype == "duplicate":
                grp_rows = [int(r) for r in (ann.get("duplicate_group_rows") or []) if r is not None]
                primary = ann.get("primary_row")
                if grp_rows and primary is not None:
                    for r in grp_rows:
                        if r != int(primary):
                            removable_rows_0based.add(r - 1)
                elif row_num is not None:
                    removable_rows_0based.add(int(row_num) - 1)
            elif row_num is not None and col_name:
                corrupted_cells.add((int(row_num), str(col_name)))
    else:
        # Without ground truth, treat cells/rows targeted by applied corrections as non-original-valid
        for s in suggestions:
            status_val = s.get("status") if isinstance(s, dict) else getattr(s, "status", None)
            if status_val != "applied":
                continue
            act = s.get("action_type") if isinstance(s, dict) else getattr(s, "action_type", None)
            row_num = s.get("row_number") if isinstance(s, dict) else getattr(s, "row_number", None)
            col_name = s.get("target_column") if isinstance(s, dict) else getattr(s, "target_column", None)
            ev = (s.get("evidence") if isinstance(s, dict) else getattr(s, "evidence", None)) or {}
            if act in ("drop_duplicate_row", "remove_record") and row_num:
                removable_rows_0based.add(int(row_num) - 1)
            elif act in ("keep_one_remove_duplicates", "merge_records"):
                grp_rows = ev.get("row_numbers") or ([row_num] if row_num else [])
                primary = ev.get("primary_row") or (grp_rows[0] if grp_rows else None)
                for r in grp_rows:
                    if r is not None and r != primary:
                        removable_rows_0based.add(int(r) - 1)
            elif row_num and col_name:
                corrupted_cells.add((int(row_num), str(col_name)))

    dropped_orig = _extract_dropped_orig_indices(suggestions)
    row_align = build_row_alignment(orig_work, clean_work, dropped_orig)

    total_valid_rows = 0
    preserved_valid_rows = 0
    unintended_deleted_rows: List[int] = []

    total_valid_cells = 0
    preserved_valid_cells = 0
    modified_valid_cells: List[Dict[str, Any]] = []

    for o_idx in range(len(orig_work)):
        if o_idx in removable_rows_0based:
            continue
        row_num = o_idx + 1
        total_valid_rows += 1
        c_idx = row_align.get(o_idx)

        if c_idx is None or not (0 <= c_idx < len(clean_work)):
            unintended_deleted_rows.append(row_num)
            # Every originally valid cell in an unintentionally deleted row was not preserved
            for col in shared_cols:
                if (row_num, col) not in corrupted_cells:
                    total_valid_cells += 1
            continue

        row_all_valid_preserved = True
        for col in shared_cols:
            if (row_num, col) in corrupted_cells:
                continue
            total_valid_cells += 1
            orig_val = orig_work.iloc[o_idx][col]
            clean_val = clean_work.iloc[c_idx][col]
            if values_equivalent(orig_val, clean_val):
                preserved_valid_cells += 1
            else:
                row_all_valid_preserved = False
                modified_valid_cells.append(
                    {
                        "row_number": row_num,
                        "column_name": col,
                        "original_value": "[null]" if is_missing_cell(orig_val) else normalize_scalar_str(orig_val),
                        "cleaned_value": "[null]" if is_missing_cell(clean_val) else normalize_scalar_str(clean_val),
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
        "modified_valid_cells": modified_valid_cells[:50],
        "unintended_deleted_rows": unintended_deleted_rows[:50],
    }
