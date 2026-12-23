from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

from app.evaluation.benchmark_manager import (
    build_row_alignment,
    is_missing_cell,
    normalize_scalar_str,
    values_equivalent,
)

NON_CORRECTION_ACTIONS = frozenset({"manual_review", "preserve_missing", "keep_all", "mark_not_duplicate"})
DROP_ROW_ACTIONS = frozenset({"drop_duplicate_row", "keep_one_remove_duplicates", "merge_records", "remove_record"})


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _extract_dropped_orig_indices(suggestions: Sequence[Any]) -> Set[int]:
    dropped: Set[int] = set()
    for s in suggestions:
        if _get_field(s, "status") != "applied":
            continue
        act = _get_field(s, "action_type")
        ev = _get_field(s, "evidence") or {}
        row_num = _get_field(s, "row_number")
        if act in ("drop_duplicate_row", "remove_record") and row_num:
            dropped.add(int(row_num) - 1)
        elif act in ("keep_one_remove_duplicates", "merge_records"):
            group_rows = ev.get("row_numbers") or ([row_num] if row_num else [])
            primary_row = ev.get("primary_row") or (group_rows[0] if group_rows else None)
            for r in group_rows:
                if r is not None and r != primary_row:
                    dropped.add(int(r) - 1)
    return dropped


def evaluate_corrections(
    has_ground_truth: bool,
    annotations: Sequence[Dict[str, Any]],
    suggestions: Sequence[Any],
    corrupted_df: pd.DataFrame,
    cleaned_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Evaluate correction accuracy against ground-truth expected values.
    Formula: Correction Accuracy = (Correct Corrections / Total Evaluated Corrections) * 100
    Distinguishes suggested vs applied corrections and never counts unevaluated items as correct.
    """
    suggested_items = [
        s for s in suggestions if _get_field(s, "action_type") not in NON_CORRECTION_ACTIONS
    ]
    applied_items = [s for s in suggested_items if _get_field(s, "status") == "applied"]

    if not has_ground_truth or not annotations:
        return {
            "available": False,
            "reason": (
                "Ground-truth expected values are unavailable; cannot verify whether "
                "suggested or applied corrections match true values."
            ),
            "correction_accuracy": None,
            "suggested_accuracy": None,
            "total_ground_truth_errors": 0,
            "total_suggested_corrections": len(suggested_items),
            "total_applied_corrections": len(applied_items),
            "total_evaluated_corrections": 0,
            "correct_corrections": 0,
            "incorrect_corrections_count": 0,
            "unresolved_errors_count": 0,
            "correct_suggested_count": 0,
            "evaluated_suggested_count": 0,
            "by_agent": {},
            "by_correction_type": {},
            "incorrect_corrections": [],
            "unresolved_errors": [],
        }

    # Build lookup maps for GT annotations
    cell_gt: Dict[Tuple[int, str], Dict[str, Any]] = {}
    dup_gts: List[Dict[str, Any]] = []
    for ann in annotations:
        etype = str(ann.get("error_type") or "").strip().lower()
        row_num = ann.get("row_number")
        col_name = ann.get("column_name")
        if etype == "duplicate":
            dup_gts.append(ann)
        elif row_num is not None and col_name:
            cell_gt[(int(row_num), str(col_name))] = ann

    dropped_orig = _extract_dropped_orig_indices(suggestions)
    row_align = (
        build_row_alignment(corrupted_df, cleaned_df, dropped_orig)
        if cleaned_df is not None
        else {}
    )

    by_agent: Dict[str, Dict[str, Any]] = {}
    by_type: Dict[str, Dict[str, Any]] = {}

    def _bump(bucket_map: Dict[str, Dict[str, Any]], key: str, field: str) -> None:
        entry = bucket_map.setdefault(
            key,
            {
                "suggested": 0,
                "applied": 0,
                "evaluated": 0,
                "correct": 0,
                "incorrect": 0,
                "accuracy_pct": None,
            },
        )
        entry[field] += 1

    # Evaluate suggested corrections
    evaluated_suggested = 0
    correct_suggested = 0

    for s in suggested_items:
        agent = str(_get_field(s, "agent_source") or "data_correction")
        act = str(_get_field(s, "action_type") or "unknown")
        row_num = _get_field(s, "row_number")
        col_name = _get_field(s, "target_column")
        proposed = _get_field(s, "proposed_value")
        ev = _get_field(s, "evidence") or {}

        _bump(by_agent, agent, "suggested")
        _bump(by_type, act, "suggested")

        if act in DROP_ROW_ACTIONS:
            group_rows = {int(r) for r in (ev.get("row_numbers") or ([row_num] if row_num else [])) if r is not None}
            matched_dup = any(
                (set(d.get("duplicate_group_rows") or []) & group_rows)
                or (d.get("row_number") in group_rows)
                for d in dup_gts
            )
            if matched_dup:
                evaluated_suggested += 1
                correct_suggested += 1
        elif row_num is not None and col_name and (int(row_num), str(col_name)) in cell_gt:
            gt = cell_gt[(int(row_num), str(col_name))]
            exp_val = gt.get("expected_value")
            if exp_val is not None or act == "set_missing":
                evaluated_suggested += 1
                actual_sugg = None if act == "set_missing" else proposed
                if values_equivalent(actual_sugg, exp_val):
                    correct_suggested += 1

    # Evaluate applied corrections (primary Correction Accuracy)
    evaluated_applied = 0
    correct_applied = 0
    incorrect_list: List[Dict[str, Any]] = []
    resolved_gt_keys: Set[Tuple[int, str]] = set()
    resolved_dup_indices: Set[int] = set()

    for s in applied_items:
        agent = str(_get_field(s, "agent_source") or "data_correction")
        act = str(_get_field(s, "action_type") or "unknown")
        row_num = _get_field(s, "row_number")
        col_name = _get_field(s, "target_column")
        orig_val = _get_field(s, "original_value")
        proposed = _get_field(s, "proposed_value")
        ev = _get_field(s, "evidence") or {}

        _bump(by_agent, agent, "applied")
        _bump(by_type, act, "applied")

        if act in DROP_ROW_ACTIONS:
            group_rows = {int(r) for r in (ev.get("row_numbers") or ([row_num] if row_num else [])) if r is not None}
            primary_row = ev.get("primary_row") or (min(group_rows) if group_rows else row_num)
            matched_indices = [
                idx
                for idx, d in enumerate(dup_gts)
                if (set(d.get("duplicate_group_rows") or []) & group_rows)
                or (d.get("row_number") in group_rows)
            ]
            if matched_indices:
                evaluated_applied += 1
                _bump(by_agent, agent, "evaluated")
                _bump(by_type, act, "evaluated")
                redundant_rows = {r for r in group_rows if r != primary_row}
                removed_ok = all((r - 1) in dropped_orig for r in redundant_rows) if redundant_rows else True
                kept_ok = True if primary_row is None else (
                    cleaned_df is None or row_align.get(int(primary_row) - 1) is not None
                )
                if removed_ok and kept_ok:
                    correct_applied += 1
                    _bump(by_agent, agent, "correct")
                    _bump(by_type, act, "correct")
                    resolved_dup_indices.update(matched_indices)
                else:
                    _bump(by_agent, agent, "incorrect")
                    _bump(by_type, act, "incorrect")
                    incorrect_list.append(
                        {
                            "row_number": row_num,
                            "column_name": col_name,
                            "original_value": orig_val,
                            "corrected_value": proposed,
                            "expected_value": f"Keep primary row and drop redundant duplicate(s)",
                            "agent_source": agent,
                            "correction_type": act,
                            "reason": "Duplicate removal did not remove expected redundant row(s).",
                        }
                    )
        elif row_num is not None and col_name:
            gt_key = (int(row_num), str(col_name))
            if gt_key not in cell_gt:
                # Correction applied to a cell that is NOT in GT errors -> incorrect (unnecessary edit)
                evaluated_applied += 1
                _bump(by_agent, agent, "evaluated")
                _bump(by_type, act, "evaluated")
                _bump(by_agent, agent, "incorrect")
                _bump(by_type, act, "incorrect")
                incorrect_list.append(
                    {
                        "row_number": int(row_num),
                        "column_name": str(col_name),
                        "original_value": orig_val,
                        "corrected_value": proposed,
                        "expected_value": orig_val,
                        "agent_source": agent,
                        "correction_type": act,
                        "reason": "Modified a cell that had no ground-truth error annotation.",
                    }
                )
                continue

            gt = cell_gt[gt_key]
            exp_val = gt.get("expected_value")
            if exp_val is None and act != "set_missing":
                # Unevaluated: GT has no expected_value; do NOT count as correct!
                continue

            evaluated_applied += 1
            _bump(by_agent, agent, "evaluated")
            _bump(by_type, act, "evaluated")

            # Read actual value from cleaned_df if available
            actual_val: Any = None if act == "set_missing" else proposed
            if cleaned_df is not None and str(col_name) in cleaned_df.columns:
                c_idx = row_align.get(int(row_num) - 1)
                if c_idx is not None and 0 <= c_idx < len(cleaned_df):
                    actual_val = cleaned_df.iloc[c_idx][str(col_name)]

            if values_equivalent(actual_val, exp_val):
                correct_applied += 1
                _bump(by_agent, agent, "correct")
                _bump(by_type, act, "correct")
                resolved_gt_keys.add(gt_key)
            else:
                _bump(by_agent, agent, "incorrect")
                _bump(by_type, act, "incorrect")
                incorrect_list.append(
                    {
                        "row_number": int(row_num),
                        "column_name": str(col_name),
                        "original_value": orig_val,
                        "corrected_value": normalize_scalar_str(actual_val) if not is_missing_cell(actual_val) else "[null]",
                        "expected_value": exp_val,
                        "agent_source": agent,
                        "correction_type": act,
                        "reason": "Applied value does not match ground-truth expected value.",
                    }
                )

    for bucket in list(by_agent.values()) + list(by_type.values()):
        if bucket["evaluated"] > 0:
            bucket["accuracy_pct"] = round((bucket["correct"] / bucket["evaluated"]) * 100.0, 2)

    unresolved_errors: List[Dict[str, Any]] = []
    for (r_num, c_name), gt in sorted(cell_gt.items()):
        if (r_num, c_name) not in resolved_gt_keys:
            unresolved_errors.append(
                {
                    "error_type": gt.get("error_type"),
                    "row_number": r_num,
                    "column_name": c_name,
                    "corrupted_value": gt.get("corrupted_value"),
                    "expected_value": gt.get("expected_value"),
                }
            )
    for idx, d in enumerate(dup_gts):
        if idx not in resolved_dup_indices:
            unresolved_errors.append(
                {
                    "error_type": "duplicate",
                    "row_number": d.get("row_number"),
                    "column_name": d.get("column_name"),
                    "corrupted_value": d.get("corrupted_value"),
                    "expected_value": d.get("expected_value"),
                }
            )

    correction_accuracy = (
        round((correct_applied / evaluated_applied) * 100.0, 2)
        if evaluated_applied > 0
        else None
    )
    suggested_accuracy = (
        round((correct_suggested / evaluated_suggested) * 100.0, 2)
        if evaluated_suggested > 0
        else None
    )

    reason = None
    if evaluated_applied == 0:
        reason = (
            "No evaluated corrections have been applied yet; "
            "apply corrections to measure applied Correction Accuracy."
        )

    return {
        "available": True,
        "reason": reason,
        "correction_accuracy": correction_accuracy,
        "suggested_accuracy": suggested_accuracy,
        "total_ground_truth_errors": len(cell_gt) + len(dup_gts),
        "total_suggested_corrections": len(suggested_items),
        "total_applied_corrections": len(applied_items),
        "total_evaluated_corrections": evaluated_applied,
        "correct_corrections": correct_applied,
        "incorrect_corrections_count": len(incorrect_list),
        "unresolved_errors_count": len(unresolved_errors),
        "correct_suggested_count": correct_suggested,
        "evaluated_suggested_count": evaluated_suggested,
        "by_agent": by_agent,
        "by_correction_type": by_type,
        "incorrect_corrections": incorrect_list[:50],
        "unresolved_errors": unresolved_errors[:50],
    }
