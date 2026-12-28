from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

from app.evaluation.benchmark_manager import (
    _build_full_row_sig,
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

NON_CORRECTION_ACTIONS = frozenset({"manual_review", "preserve_missing", "keep_all", "mark_not_duplicate", "keep_both", "skip"})
DROP_ROW_ACTIONS = frozenset(
    {
        "drop_duplicate_row",
        "remove_duplicate_row",
        "keep_one_remove_duplicates",
        "merge_records",
        "remove_record",
        "keep_original_delete_copy",
        "delete_copies",
        "keep_one",
        "remove_row",
    }
)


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
        ref_vals = ev.get("reference_values") if isinstance(ev, dict) else {}
        if not isinstance(ref_vals, dict):
            ref_vals = {}
        row_num = _get_field(s, "row_number")
        if act in ("drop_duplicate_row", "remove_record", "remove_row") and row_num:
            dropped.add(int(row_num) - 1)
        elif act in ("keep_one_remove_duplicates", "merge_records", "keep_original_delete_copy", "delete_copies", "keep_one"):
            group_rows = ev.get("row_numbers") or ref_vals.get("row_numbers") or ([row_num] if row_num else [])
            primary_row = ev.get("primary_row") or ref_vals.get("primary_row") or (group_rows[0] if group_rows else None)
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
    clean_ref_df: Optional[pd.DataFrame] = None,
    explicit_cleaned_output: bool = False,
    key_columns: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate correction accuracy against ground-truth expected values.
    Formula: Correction Accuracy = (Correct Corrections / Total Evaluated Corrections) * 100
    Distinguishes suggested vs applied corrections and user approval rate from clean-reference accuracy.
    """
    suggested_items = [
        s for s in suggestions if _get_field(s, "action_type") not in NON_CORRECTION_ACTIONS
    ]
    approved_only_items = [
        s for s in suggested_items if _get_field(s, "status") in {"approved", "applied"}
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
            "approval_rate_pct": (
                round((len(approved_only_items) / len(suggested_items)) * 100.0, 2)
                if suggested_items
                else None
            ),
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

    col_lookup = build_column_lookup(corrupted_df.columns)
    rec_index = build_tabular_record_index(corrupted_df, key_columns=key_columns)
    clean_ref_rec_index = (
        build_tabular_record_index(clean_ref_df, key_columns=key_columns)
        if clean_ref_df is not None
        else {}
    )
    clean_ref_cols = build_column_lookup(clean_ref_df.columns) if clean_ref_df is not None else {}
    clean_ref_align = (
        align_tabular_records(
            corrupted_df,
            clean_ref_df,
            key_columns=key_columns,
            annotations=annotations,
            require_key_when_unaligned=False,
        )["row_mapping"]
        if clean_ref_df is not None
        else {}
    )

    # Build lookup maps for GT annotations (resolving record_id, field_name, and column casing)
    cell_gt: Dict[Tuple[int, str], Dict[str, Any]] = {}
    dup_gts: List[Dict[str, Any]] = []
    for ann in annotations:
        etype = str(ann.get("error_type") or "").strip().lower()
        row_num, all_rows = resolve_annotation_rows(ann, df=corrupted_df, rec_index=rec_index)
        col_name = resolve_column_name(ann.get("column_name") or ann.get("field_name"), col_lookup)
        if etype == "duplicate":
            dup_copy = dict(ann)
            if not dup_copy.get("duplicate_group_rows") and all_rows:
                dup_copy["duplicate_group_rows"] = all_rows
            if dup_copy.get("row_number") is None and row_num is not None:
                dup_copy["row_number"] = row_num
            dup_gts.append(dup_copy)
        elif row_num is not None and col_name:
            gt_copy = dict(ann)
            gt_copy["row_number"] = int(row_num)
            gt_copy["column_name"] = col_name
            if gt_copy.get("expected_value") is None and clean_ref_df is not None:
                ref_col = resolve_column_name(col_name, clean_ref_cols)
                if ref_col and ref_col in clean_ref_df.columns:
                    ref_c_idx = clean_ref_align.get(int(row_num) - 1)
                    if ref_c_idx is not None and 0 <= ref_c_idx < len(clean_ref_df):
                        gt_copy["expected_value"] = normalize_scalar_str(clean_ref_df.iloc[ref_c_idx][ref_col])
                    else:
                        ref_row, _ = resolve_annotation_rows(
                            gt_copy, df=clean_ref_df, rec_index=clean_ref_rec_index
                        )
                        if ref_row is not None and 1 <= ref_row <= len(clean_ref_df):
                            gt_copy["expected_value"] = normalize_scalar_str(clean_ref_df.iloc[ref_row - 1][ref_col])
            cell_gt[(int(row_num), col_name)] = gt_copy

    dropped_orig = _extract_dropped_orig_indices(suggestions)
    alignment_info: Optional[Dict[str, Any]] = (
        align_tabular_records(
            corrupted_df,
            cleaned_df,
            key_columns=key_columns,
            dropped_indices_0based=dropped_orig,
            annotations=annotations,
            reference_df=clean_ref_df,
            require_key_when_unaligned=explicit_cleaned_output,
        )
        if cleaned_df is not None
        else None
    )
    row_align: Dict[int, Optional[int]] = alignment_info["row_mapping"] if alignment_info else {}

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
        col_name = resolve_column_name(_get_field(s, "target_column"), col_lookup)
        proposed = _get_field(s, "proposed_value")
        ev = _get_field(s, "evidence") or {}
        ref_vals = ev.get("reference_values") if isinstance(ev, dict) else {}
        if not isinstance(ref_vals, dict):
            ref_vals = {}

        _bump(by_agent, agent, "suggested")
        _bump(by_type, act, "suggested")

        if act in DROP_ROW_ACTIONS:
            group_rows = {
                int(r)
                for r in (ev.get("row_numbers") or ref_vals.get("row_numbers") or ([row_num] if row_num else []))
                if r is not None
            }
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

    # Evaluate applied corrections (or direct three-artifact comparison when explicit_cleaned_output=True)
    evaluated_applied = 0
    correct_applied = 0
    incorrect_list: List[Dict[str, Any]] = []
    resolved_gt_keys: Set[Tuple[int, str]] = set()
    resolved_dup_indices: Set[int] = set()

    pre_existing_missing_summary: Dict[str, Any] = {
        "total_pre_existing_missing": 0,
        "preserved_missing_count": 0,
        "imputed_count": 0,
        "deleted_row_missing_count": 0,
        "imputed_samples": [],
    }

    if explicit_cleaned_output and cleaned_df is not None:
        sugg_by_cell: Dict[Tuple[int, str], Any] = {}
        for s in suggested_items:
            r_s = _get_field(s, "row_number")
            c_s = resolve_column_name(_get_field(s, "target_column"), col_lookup)
            if r_s is not None and c_s and (int(r_s), str(c_s)) not in sugg_by_cell:
                sugg_by_cell[(int(r_s), str(c_s))] = s

        gt_dup_rows_0based: Set[int] = set()
        shared_for_sig = [str(c) for c in corrupted_df.columns]
        dup_groups_evaluated = 0
        dup_groups_correct = 0
        dup_groups_incorrect = 0
        dup_expected_removed_rows = 0
        dup_correctly_removed_rows = 0

        for idx, d in enumerate(dup_gts):
            group_rows = {
                int(r)
                for r in (d.get("duplicate_group_rows") or ([d.get("row_number")] if d.get("row_number") else []))
                if r is not None
            }
            for r in group_rows:
                gt_dup_rows_0based.add(int(r) - 1)
            if not group_rows:
                continue

            if len(group_rows) == 1:
                only_r = next(iter(group_rows))
                is_removed = row_align.get(only_r - 1) is None
                dup_expected_removed_rows += 1
                if is_removed:
                    dup_correctly_removed_rows += 1
                    dup_groups_evaluated += 1
                    dup_groups_correct += 1
                    ag = "duplicate_detection"
                    act_k = "remove_duplicate_row"
                    _bump(by_agent, ag, "applied")
                    _bump(by_type, act_k, "applied")
                    evaluated_applied += 1
                    _bump(by_agent, ag, "evaluated")
                    _bump(by_type, act_k, "evaluated")
                    correct_applied += 1
                    _bump(by_agent, ag, "correct")
                    _bump(by_type, act_k, "correct")
                    resolved_dup_indices.add(idx)
                continue

            primary_row = d.get("primary_row") or min(group_rows)
            kept_rows = [r for r in sorted(group_rows) if row_align.get(int(r) - 1) is not None]
            removed_rows = [r for r in sorted(group_rows) if row_align.get(int(r) - 1) is None]
            expected_drops = max(1, len(group_rows) - 1)
            dup_expected_removed_rows += expected_drops

            # Check whether group members are identical in original data (any canonical copy suffices)
            valid_member_idxs = [int(r) - 1 for r in group_rows if 1 <= int(r) <= len(corrupted_df)]
            identical_members = (
                len({_build_full_row_sig(corrupted_df, i, shared_for_sig) for i in valid_member_idxs}) <= 1
                if valid_member_idxs
                else False
            )
            kept_ok = (len(kept_rows) == 1) if identical_members else (
                len(kept_rows) == 1 and (primary_row is None or int(primary_row) in kept_rows)
            )
            removed_ok = len(removed_rows) == expected_drops

            if removed_rows or not kept_rows:
                dup_groups_evaluated += 1
                ag = "duplicate_detection"
                act_k = "drop_duplicate_row"
                _bump(by_agent, ag, "applied")
                _bump(by_type, act_k, "applied")
                evaluated_applied += 1
                _bump(by_agent, ag, "evaluated")
                _bump(by_type, act_k, "evaluated")
                if removed_ok and kept_ok:
                    dup_correctly_removed_rows += min(len(removed_rows), expected_drops)
                    dup_groups_correct += 1
                    correct_applied += 1
                    _bump(by_agent, ag, "correct")
                    _bump(by_type, act_k, "correct")
                    resolved_dup_indices.add(idx)
                else:
                    dup_groups_incorrect += 1
                    _bump(by_agent, ag, "incorrect")
                    _bump(by_type, act_k, "incorrect")
                    incorrect_list.append(
                        {
                            "row_number": d.get("row_number"),
                            "record_id": d.get("record_id"),
                            "column_name": d.get("column_name"),
                            "original_value": d.get("corrupted_value"),
                            "corrected_value": f"kept={kept_rows}, removed={removed_rows}",
                            "expected_value": "Keep canonical record and drop redundant duplicate(s)",
                            "agent_source": ag,
                            "correction_type": act_k,
                            "reason": "AI-Cleaned Output did not cleanly keep 1 canonical record and drop redundant duplicate(s).",
                        }
                    )

        for (r_num, c_name), gt in sorted(cell_gt.items()):
            exp_val = gt.get("expected_value")
            exp_state = str(gt.get("expected_state") or "").strip().lower() or None
            if exp_val is None and exp_state != "missing":
                continue

            matched_s = sugg_by_cell.get((int(r_num), str(c_name)))
            ag = str((_get_field(matched_s, "agent_source") if matched_s else None) or gt.get("error_type") or "explicit_cleaned_output")
            act_k = str((_get_field(matched_s, "action_type") if matched_s else None) or gt.get("error_type") or "explicit_cleaned_cell")

            orig_raw = (
                corrupted_df.iloc[int(r_num) - 1][str(c_name)]
                if str(c_name) in corrupted_df.columns and 1 <= int(r_num) <= len(corrupted_df)
                else gt.get("corrupted_value")
            )
            c_idx = row_align.get(int(r_num) - 1)
            if c_idx is None or str(c_name) not in cleaned_df.columns or not (0 <= c_idx < len(cleaned_df)):
                # Non-duplicate GT target row or column was removed instead of corrected
                _bump(by_agent, ag, "applied")
                _bump(by_type, act_k, "applied")
                evaluated_applied += 1
                _bump(by_agent, ag, "evaluated")
                _bump(by_type, act_k, "evaluated")
                _bump(by_agent, ag, "incorrect")
                _bump(by_type, act_k, "incorrect")
                incorrect_list.append(
                    {
                        "row_number": int(r_num),
                        "record_id": gt.get("record_id"),
                        "column_name": str(c_name),
                        "original_value": "[null]" if is_missing_cell(orig_raw) else normalize_scalar_str(orig_raw),
                        "corrected_value": "[row/column missing]",
                        "expected_value": exp_val,
                        "agent_source": ag,
                        "correction_type": act_k,
                        "reason": "Target record or column is missing/deleted in uploaded AI-Cleaned Output.",
                    }
                )
                continue

            actual_val = cleaned_df.iloc[c_idx][str(c_name)]
            if values_equivalent(actual_val, orig_raw):
                # Left unmodified in uploaded AI-Cleaned Output -> stays unresolved
                continue

            _bump(by_agent, ag, "applied")
            _bump(by_type, act_k, "applied")
            evaluated_applied += 1
            _bump(by_agent, ag, "evaluated")
            _bump(by_type, act_k, "evaluated")

            if (exp_state == "missing" and is_missing_cell(actual_val)) or (
                exp_val is not None and values_equivalent(actual_val, exp_val)
            ):
                correct_applied += 1
                _bump(by_agent, ag, "correct")
                _bump(by_type, act_k, "correct")
                resolved_gt_keys.add((int(r_num), str(c_name)))
            else:
                _bump(by_agent, ag, "incorrect")
                _bump(by_type, act_k, "incorrect")
                incorrect_list.append(
                    {
                        "row_number": int(r_num),
                        "record_id": gt.get("record_id"),
                        "column_name": str(c_name),
                        "original_value": "[null]" if is_missing_cell(orig_raw) else normalize_scalar_str(orig_raw),
                        "corrected_value": "[null]" if is_missing_cell(actual_val) else normalize_scalar_str(actual_val),
                        "expected_value": exp_val,
                        "agent_source": ag,
                        "correction_type": act_k,
                        "reason": "AI-Cleaned Output value does not match Clean Reference expected value.",
                    }
                )

        # Track pre-existing missing values separately from injected errors
        shared_cols = [str(c) for c in corrupted_df.columns if str(c) in set(str(cc) for cc in cleaned_df.columns)]
        key_cols = alignment_info["key_columns"] if alignment_info else []
        for o_idx in range(len(corrupted_df)):
            if o_idx in gt_dup_rows_0based:
                continue
            r_num = o_idx + 1
            c_idx = row_align.get(o_idx)
            ref_idx_0 = clean_ref_align.get(o_idx) if clean_ref_df is not None else None
            rec_key = (
                normalize_scalar_str(corrupted_df.iloc[o_idx][key_cols[0]])
                if len(key_cols) == 1 and key_cols[0] in corrupted_df.columns
                else None
            )
            for col in shared_cols:
                if (r_num, col) in cell_gt:
                    continue
                orig_val = corrupted_df.iloc[o_idx][col]
                if not is_missing_cell(orig_val):
                    continue
                if clean_ref_df is not None and ref_idx_0 is not None and 0 <= ref_idx_0 < len(clean_ref_df):
                    ref_col = resolve_column_name(col, clean_ref_cols)
                    if ref_col and ref_col in clean_ref_df.columns and not is_missing_cell(clean_ref_df.iloc[ref_idx_0][ref_col]):
                        continue
                pre_existing_missing_summary["total_pre_existing_missing"] += 1
                if c_idx is None or not (0 <= c_idx < len(cleaned_df)):
                    pre_existing_missing_summary["deleted_row_missing_count"] += 1
                    continue
                clean_val = cleaned_df.iloc[c_idx][col]
                if is_missing_cell(clean_val):
                    pre_existing_missing_summary["preserved_missing_count"] += 1
                else:
                    pre_existing_missing_summary["imputed_count"] += 1
                    if len(pre_existing_missing_summary["imputed_samples"]) < 25:
                        pre_existing_missing_summary["imputed_samples"].append(
                            {
                                "row_number": r_num,
                                "record_id": rec_key,
                                "column_name": col,
                                "cleaned_value": normalize_scalar_str(clean_val),
                            }
                        )
    else:
        for s in applied_items:
            agent = str(_get_field(s, "agent_source") or "data_correction")
            act = str(_get_field(s, "action_type") or "unknown")
            row_num = _get_field(s, "row_number")
            col_name = resolve_column_name(_get_field(s, "target_column"), col_lookup)
            orig_val = _get_field(s, "original_value")
            proposed = _get_field(s, "proposed_value")
            ev = _get_field(s, "evidence") or {}
            ref_vals = ev.get("reference_values") if isinstance(ev, dict) else {}
            if not isinstance(ref_vals, dict):
                ref_vals = {}

            _bump(by_agent, agent, "applied")
            _bump(by_type, act, "applied")

            if act in DROP_ROW_ACTIONS:
                group_rows = {
                    int(r)
                    for r in (ev.get("row_numbers") or ref_vals.get("row_numbers") or ([row_num] if row_num else []))
                    if r is not None
                }
                primary_row = ev.get("primary_row") or ref_vals.get("primary_row") or (min(group_rows) if group_rows else row_num)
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
            corr_val = gt.get("corrupted_value")
            if corr_val is None and str(c_name) in corrupted_df.columns and 1 <= r_num <= len(corrupted_df):
                raw_c = corrupted_df.iloc[r_num - 1][str(c_name)]
                corr_val = "[null]" if is_missing_cell(raw_c) else normalize_scalar_str(raw_c)
            unresolved_errors.append(
                {
                    "error_type": gt.get("error_type"),
                    "row_number": r_num,
                    "column_name": c_name,
                    "corrupted_value": corr_val,
                    "expected_value": gt.get("expected_value"),
                }
            )
    for idx, d in enumerate(dup_gts):
        if idx not in resolved_dup_indices:
            dup_corr = d.get("corrupted_value")
            r_dup = d.get("row_number")
            if dup_corr is None and r_dup is not None and 1 <= int(r_dup) <= len(corrupted_df):
                dup_corr = ", ".join(
                    f"{c}={normalize_scalar_str(corrupted_df.iloc[int(r_dup) - 1][c])}"
                    for c in list(corrupted_df.columns)[:4]
                )
            unresolved_errors.append(
                {
                    "error_type": "duplicate",
                    "row_number": d.get("row_number"),
                    "column_name": d.get("column_name"),
                    "corrupted_value": dup_corr,
                    "expected_value": d.get("expected_value") or "removed",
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
        if explicit_cleaned_output:
            reason = (
                "No injected ground-truth errors were modified or removed in the uploaded AI-Cleaned Output; "
                "Correction Accuracy is unavailable."
            )
        else:
            reason = (
                "No evaluated corrections have been applied yet; "
                "supply an AI-Cleaned Output or apply corrections to measure Correction Accuracy."
            )

    approval_rate_pct = (
        round((len(approved_only_items) / len(suggested_items)) * 100.0, 2)
        if suggested_items
        else None
    )

    row_del_evaluated = sum(by_type[t]["evaluated"] for t in DROP_ROW_ACTIONS if t in by_type)
    row_del_correct = sum(by_type[t]["correct"] for t in DROP_ROW_ACTIONS if t in by_type)
    cell_evaluated = max(0, evaluated_applied - row_del_evaluated)
    cell_correct = max(0, correct_applied - row_del_correct)
    total_applied_count = evaluated_applied if explicit_cleaned_output else len(applied_items)
    unresolved_dup_groups = max(0, len(dup_gts) - len(resolved_dup_indices))
    dup_acc_pct = (
        round((row_del_correct / row_del_evaluated) * 100.0, 2)
        if row_del_evaluated > 0
        else None
    )

    return {
        "available": True,
        "reason": reason,
        "correction_accuracy": correction_accuracy,
        "suggested_accuracy": suggested_accuracy,
        "approval_rate_pct": approval_rate_pct,
        "total_ground_truth_errors": len(cell_gt) + len(dup_gts),
        "total_suggested_corrections": len(suggested_items),
        "total_applied_corrections": total_applied_count,
        "total_evaluated_corrections": evaluated_applied,
        "correct_corrections": correct_applied,
        "incorrect_corrections_count": len(incorrect_list),
        "unresolved_errors_count": len(unresolved_errors),
        "correct_suggested_count": correct_suggested,
        "evaluated_suggested_count": evaluated_suggested,
        "row_deletion_metrics": {
            "evaluated": row_del_evaluated,
            "correct": row_del_correct,
            "accuracy_pct": dup_acc_pct,
        },
        "duplicate_correction_metrics": {
            "total_gt_duplicate_groups": len(dup_gts),
            "evaluated_groups": row_del_evaluated,
            "correctly_deduplicated_groups": row_del_correct,
            "incorrect_or_unremoved_groups": max(0, row_del_evaluated - row_del_correct),
            "unresolved_duplicate_groups": unresolved_dup_groups,
            "correctly_removed_rows": (
                alignment_info.get("correctly_removed_records_count", 0)
                if alignment_info
                else row_del_correct
            ),
            "accuracy_pct": dup_acc_pct,
        },
        "cell_correction_metrics": {
            "evaluated": cell_evaluated,
            "correct": cell_correct,
            "accuracy_pct": round((cell_correct / cell_evaluated) * 100.0, 2) if cell_evaluated > 0 else None,
        },
        "by_agent": by_agent,
        "by_correction_type": by_type,
        "incorrect_corrections": incorrect_list[:50],
        "unresolved_errors": unresolved_errors[:50],
        "pre_existing_missing_summary": pre_existing_missing_summary,
        "alignment_summary": (
            {
                "key_columns": alignment_info["key_columns"],
                "alignment_mode": alignment_info["alignment_mode"],
                "alignment_accuracy": alignment_info.get("alignment_accuracy"),
                "reordered": alignment_info["reordered"],
                "deleted_records_count": len(alignment_info["deleted_records"]),
                "correctly_removed_records_count": alignment_info.get("correctly_removed_records_count", 0),
                "unintentionally_deleted_records_count": alignment_info.get("unintentionally_deleted_records_count", 0),
                "newly_added_records_count": alignment_info.get("newly_added_records_count", 0),
                "added_records_count": len(alignment_info["added_records"]),
                "unmatched_records_count": (alignment_info.get("unmatched_records") or {}).get("total", 0),
                "ambiguous_matches_count": alignment_info.get("ambiguous_matches_count", 0),
                "strategy_breakdown": alignment_info.get("strategy_breakdown", {}),
            }
            if alignment_info
            else None
        ),
    }


def evaluate_unified_corrections(
    *,
    dataset_type: str,
    has_ground_truth: bool,
    annotations: Sequence[Dict[str, Any]],
    suggestions: Sequence[Dict[str, Any]],
    corrupted_items: Sequence[Dict[str, Any]],
    cleaned_items: Optional[Sequence[Dict[str, Any]]],
    clean_ref_items: Optional[Sequence[Dict[str, Any]]] = None,
    explicit_cleaned_output: bool = False,
) -> Dict[str, Any]:
    """
    Three-artifact Correction Accuracy Evaluation across Text, Conversational, Image,
    Audio, and Multimodal datasets comparing Clean Reference vs Corrupted Input vs AI-Cleaned Output.
    Keeps user approvals strictly separate from clean-reference accuracy.
    """
    import posixpath

    suggested_items = [
        s for s in suggestions if str(s.get("recommended_action") or s.get("action_type") or "") not in NON_CORRECTION_ACTIONS
    ]
    approved_only_items = [s for s in suggested_items if s.get("status") in {"approved", "applied"}]
    applied_items = [s for s in suggested_items if s.get("status") == "applied"]

    if not has_ground_truth or not annotations:
        return {
            "available": False,
            "reason": (
                "Ground-truth expected values or a clean reference dataset are required "
                "to compute independent Correction Accuracy."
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

    def _norm_base(val: Any) -> Optional[str]:
        if not val:
            return None
        s = str(val).replace("\\", "/").strip().lower()
        return posixpath.basename(s) or s

    def _index_items(items: Optional[Sequence[Dict[str, Any]]]):
        by_rec: Dict[str, Dict[str, Any]] = {}
        by_row: Dict[int, Dict[str, Any]] = {}
        by_asset: Dict[str, Dict[str, Any]] = {}
        by_conv_turn: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for it in items or []:
            if it.get("record_id"):
                by_rec.setdefault(str(it["record_id"]), it)
            if it.get("row_number") is not None:
                by_row.setdefault(int(it["row_number"]), it)
            ab = _norm_base(it.get("asset_path"))
            if ab:
                by_asset.setdefault(ab, it)
            if it.get("conversation_id") and it.get("turn_number") is not None:
                by_conv_turn.setdefault((str(it["conversation_id"]), str(it["turn_number"])), it)
        return by_rec, by_row, by_asset, by_conv_turn

    corr_list = list(corrupted_items or [])
    clean_list = list(cleaned_items or []) if cleaned_items is not None else None
    ref_list = list(clean_ref_items or []) if clean_ref_items is not None else None

    corr_row_to_idx = {
        int(it.get("row_number") or (i + 1)): i
        for i, it in enumerate(corr_list)
    }
    corr_rec_to_idx = {
        str(it["record_id"]): i
        for i, it in enumerate(corr_list)
        if it.get("record_id")
    }
    corr_asset_to_idx = {
        _norm_base(it.get("asset_path")): i
        for i, it in enumerate(corr_list)
        if _norm_base(it.get("asset_path"))
    }

    unified_align = (
        align_unified_records(
            corr_list,
            clean_list,
            annotations=annotations,
        )
        if clean_list is not None
        else None
    )
    ref_align = (
        align_unified_records(corr_list, ref_list)
        if ref_list is not None
        else None
    )

    corr_idx = _index_items(corrupted_items)
    clean_idx = _index_items(cleaned_items)
    ref_idx = _index_items(clean_ref_items)

    def _resolve_corr_idx(ann: Dict[str, Any]) -> Optional[int]:
        if ann.get("record_id") and str(ann["record_id"]) in corr_rec_to_idx:
            return corr_rec_to_idx[str(ann["record_id"])]
        if ann.get("row_number") is not None and int(ann["row_number"]) in corr_row_to_idx:
            return corr_row_to_idx[int(ann["row_number"])]
        ab = _norm_base(ann.get("asset_path") or ann.get("file_id"))
        if ab and ab in corr_asset_to_idx:
            return corr_asset_to_idx[ab]
        return None

    def _lookup_clean_for_ann(ann: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if unified_align is not None and clean_list is not None:
            o_i = _resolve_corr_idx(ann)
            if o_i is not None:
                c_i = unified_align["item_mapping"].get(o_i)
                if c_i is not None and 0 <= c_i < len(clean_list):
                    return clean_list[c_i]
                # Explicitly deleted/unmatched in alignment -> do not guess by row position!
                if ann.get("row_number") is not None and not ann.get("record_id"):
                    return None
        return _lookup(clean_idx, ann)

    def _lookup_ref_for_ann(ann: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if ref_align is not None and ref_list is not None:
            o_i = _resolve_corr_idx(ann)
            if o_i is not None:
                r_i = ref_align["item_mapping"].get(o_i)
                if r_i is not None and 0 <= r_i < len(ref_list):
                    return ref_list[r_i]
        return _lookup(ref_idx, ann)

    def _lookup(idx_tuple, ann: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        by_rec, by_row, by_asset, by_conv_turn = idx_tuple
        if ann.get("record_id") and str(ann["record_id"]) in by_rec:
            return by_rec[str(ann["record_id"])]
        if ann.get("conversation_id") and ann.get("turn_number") is not None:
            key = (str(ann["conversation_id"]), str(ann["turn_number"]))
            if key in by_conv_turn:
                return by_conv_turn[key]
        if ann.get("row_number") is not None and int(ann["row_number"]) in by_row:
            return by_row[int(ann["row_number"])]
        ab = _norm_base(ann.get("asset_path") or ann.get("file_id"))
        if ab and ab in by_asset:
            return by_asset[ab]
        return None

    def _lookup_sugg_target(ann: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        a_row = ann.get("row_number")
        a_rec = str(ann.get("record_id") or "")
        a_col = str(ann.get("field_name") or ann.get("column_name") or "").lower()
        for s in suggested_items:
            s_row = s.get("row_number")
            s_rec = str(s.get("record_id") or "")
            s_col = str(s.get("field_name") or s.get("target_column") or "").lower()
            if (a_row is not None and s_row == a_row) or (a_rec and s_rec == a_rec):
                if not a_col or not s_col or a_col == s_col:
                    return s
        return None

    by_agent: Dict[str, Dict[str, Any]] = {}
    by_type: Dict[str, Dict[str, Any]] = {}

    def _bump(m: Dict[str, Dict[str, Any]], key: str, field: str) -> None:
        b = m.setdefault(
            key,
            {"suggested": 0, "applied": 0, "evaluated": 0, "correct": 0, "incorrect": 0, "accuracy_pct": None},
        )
        b[field] += 1

    for s in suggested_items:
        ag = str(s.get("agent_name") or s.get("agent_source") or dataset_type)
        act = str(s.get("recommended_action") or s.get("action_type") or "fix")
        _bump(by_agent, ag, "suggested")
        _bump(by_type, act, "suggested")
        if s.get("status") == "applied":
            _bump(by_agent, ag, "applied")
            _bump(by_type, act, "applied")

    evaluated_applied = 0
    correct_applied = 0
    evaluated_suggested = 0
    correct_suggested = 0
    incorrect_list: List[Dict[str, Any]] = []
    unresolved_list: List[Dict[str, Any]] = []

    for ann in annotations:
        etype = str(ann.get("error_type") or "").strip().lower()
        fld = ann.get("field_name") or ann.get("column_name")
        exp_val = ann.get("expected_value")
        exp_state = str(ann.get("expected_state") or "").strip().lower() or None

        if exp_val is None and exp_state is None and clean_ref_items:
            ref_row = _lookup_ref_for_ann(ann)
            if ref_row is not None and fld and fld in ref_row:
                exp_val = ref_row[fld]

        # Score suggested proposal accuracy independently of applied status
        matched_sugg = _lookup_sugg_target(ann)
        if matched_sugg is not None:
            prop_val = matched_sugg.get("edited_value") or matched_sugg.get("suggested_value") or matched_sugg.get("proposed_value")
            act = str(matched_sugg.get("recommended_action") or matched_sugg.get("action_type") or "")
            if exp_state == "removed" and act in {"delete_copies", "keep_original_delete_copy", "remove_row", "keep_one"}:
                evaluated_suggested += 1
                correct_suggested += 1
            elif exp_val is not None and prop_val is not None:
                evaluated_suggested += 1
                if values_equivalent(prop_val, exp_val):
                    correct_suggested += 1

        if cleaned_items is None:
            unresolved_list.append(
                {
                    "error_type": etype,
                    "row_number": ann.get("row_number"),
                    "column_name": fld,
                    "corrupted_value": ann.get("corrupted_value"),
                    "expected_value": exp_val or exp_state,
                }
            )
            continue

        cleaned_row = _lookup_clean_for_ann(ann)
        corr_row = _lookup(corr_idx, ann)
        sugg_applied = matched_sugg is not None and matched_sugg.get("status") == "applied"
        ag_key = str(
            (matched_sugg.get("agent_name") if matched_sugg else None) or dataset_type
        )
        act_key = str(
            (matched_sugg.get("recommended_action") if matched_sugg else None) or etype or "explicit_cleaned"
        )

        # Case 1: Duplicate / expected removed record
        if exp_state == "removed" or "duplicate" in etype:
            if not explicit_cleaned_output and not sugg_applied:
                unresolved_list.append(
                    {
                        "error_type": etype,
                        "row_number": ann.get("row_number"),
                        "column_name": fld,
                        "corrupted_value": ann.get("corrupted_value"),
                        "expected_value": "removed",
                    }
                )
                continue
            if explicit_cleaned_output and cleaned_row is not None:
                # Duplicate record remains present in uploaded AI-Cleaned Output
                unresolved_list.append(
                    {
                        "error_type": etype,
                        "row_number": ann.get("row_number"),
                        "column_name": fld,
                        "corrupted_value": ann.get("corrupted_value"),
                        "expected_value": "removed",
                    }
                )
                continue
            if explicit_cleaned_output:
                _bump(by_agent, ag_key, "applied")
                _bump(by_type, act_key, "applied")
            evaluated_applied += 1
            _bump(by_agent, ag_key, "evaluated")
            _bump(by_type, act_key, "evaluated")
            if cleaned_row is None:
                correct_applied += 1
                _bump(by_agent, ag_key, "correct")
                _bump(by_type, act_key, "correct")
            else:
                _bump(by_agent, ag_key, "incorrect")
                _bump(by_type, act_key, "incorrect")
                incorrect_list.append(
                    {
                        "row_number": ann.get("row_number"),
                        "column_name": fld,
                        "original_value": ann.get("corrupted_value"),
                        "corrected_value": "still present",
                        "expected_value": "removed",
                        "agent_source": ag_key,
                        "correction_type": act_key,
                        "reason": "Duplicate item was still present in cleaned dataset.",
                    }
                )
                unresolved_list.append({"error_type": etype, "row_number": ann.get("row_number"), "column_name": fld})
            continue

        # Case 2: Media asset expected valid/present
        if exp_state in {"valid", "present"} and not fld:
            ok_asset = cleaned_row is not None and bool(cleaned_row.get("is_readable", True)) and not bool(cleaned_row.get("is_corrupted", False))
            was_bad = corr_row is None or not bool(corr_row.get("is_readable", True)) or bool(corr_row.get("is_corrupted", False))
            if explicit_cleaned_output:
                if not ok_asset and was_bad:
                    unresolved_list.append(
                        {
                            "error_type": etype,
                            "asset_path": ann.get("asset_path"),
                            "corrupted_value": ann.get("corrupted_value"),
                            "expected_value": exp_state,
                        }
                    )
                    continue
                _bump(by_agent, ag_key, "applied")
                _bump(by_type, act_key, "applied")
            elif not sugg_applied:
                unresolved_list.append(
                    {
                        "error_type": etype,
                        "asset_path": ann.get("asset_path"),
                        "corrupted_value": ann.get("corrupted_value"),
                        "expected_value": exp_state,
                    }
                )
                continue
            evaluated_applied += 1
            _bump(by_agent, ag_key, "evaluated")
            _bump(by_type, act_key, "evaluated")
            if ok_asset:
                correct_applied += 1
                _bump(by_agent, ag_key, "correct")
                _bump(by_type, act_key, "correct")
            else:
                _bump(by_agent, ag_key, "incorrect")
                _bump(by_type, act_key, "incorrect")
                incorrect_list.append(
                    {
                        "row_number": ann.get("row_number"),
                        "column_name": ann.get("asset_path") or "asset",
                        "original_value": ann.get("corrupted_value"),
                        "corrected_value": "corrupted/missing",
                        "expected_value": exp_state,
                        "agent_source": ag_key,
                        "correction_type": act_key,
                        "reason": "Asset did not reach valid readable state in cleaned output.",
                    }
                )
            continue

        # Case 3: Field-level value check against Clean Reference / Expected Value
        if exp_val is not None:
            actual_val = cleaned_row.get(fld) if (cleaned_row and fld) else (cleaned_row.get("text") if cleaned_row else None)
            orig_val = corr_row.get(fld) if (corr_row and fld) else (corr_row.get("text") if corr_row else ann.get("corrupted_value"))
            if explicit_cleaned_output:
                if cleaned_row is not None and values_equivalent(actual_val, orig_val):
                    unresolved_list.append(
                        {
                            "error_type": etype,
                            "row_number": ann.get("row_number"),
                            "column_name": fld,
                            "corrupted_value": ann.get("corrupted_value"),
                            "expected_value": str(exp_val),
                        }
                    )
                    continue
                _bump(by_agent, ag_key, "applied")
                _bump(by_type, act_key, "applied")
            elif not sugg_applied:
                unresolved_list.append(
                    {
                        "error_type": etype,
                        "row_number": ann.get("row_number"),
                        "column_name": fld,
                        "corrupted_value": ann.get("corrupted_value"),
                        "expected_value": str(exp_val),
                    }
                )
                continue
            evaluated_applied += 1
            _bump(by_agent, ag_key, "evaluated")
            _bump(by_type, act_key, "evaluated")
            if values_equivalent(actual_val, exp_val):
                correct_applied += 1
                _bump(by_agent, ag_key, "correct")
                _bump(by_type, act_key, "correct")
            else:
                _bump(by_agent, ag_key, "incorrect")
                _bump(by_type, act_key, "incorrect")
                incorrect_list.append(
                    {
                        "row_number": ann.get("row_number"),
                        "column_name": fld,
                        "original_value": ann.get("corrupted_value"),
                        "corrected_value": normalize_scalar_str(actual_val),
                        "expected_value": normalize_scalar_str(exp_val),
                        "agent_source": ag_key,
                        "correction_type": act_key,
                        "reason": "AI-cleaned value does not match Clean Reference expected value.",
                    }
                )
                unresolved_list.append(
                    {
                        "error_type": etype,
                        "row_number": ann.get("row_number"),
                        "column_name": fld,
                        "corrupted_value": ann.get("corrupted_value"),
                        "expected_value": str(exp_val),
                    }
                )

    for bucket in list(by_agent.values()) + list(by_type.values()):
        if bucket["evaluated"] > 0:
            bucket["accuracy_pct"] = round((bucket["correct"] / bucket["evaluated"]) * 100.0, 2)

    correction_accuracy = (
        round((correct_applied / evaluated_applied) * 100.0, 2) if evaluated_applied > 0 else None
    )
    suggested_accuracy = (
        round((correct_suggested / evaluated_suggested) * 100.0, 2) if evaluated_suggested > 0 else None
    )
    approval_rate = (
        round((len(approved_only_items) / len(suggested_items)) * 100.0, 2) if suggested_items else None
    )

    reason = None
    if evaluated_applied == 0:
        if explicit_cleaned_output:
            reason = (
                "No differences were found between Corrupted Input and the uploaded AI-Cleaned Output; "
                "Correction Accuracy is unavailable."
            )
        else:
            reason = (
                "No evaluated deterministic fixes were applied automatically; upload an AI-Cleaned Output "
                "or review/apply suggestions to measure Correction Accuracy against Clean Reference."
            )

    total_applied_count = evaluated_applied if explicit_cleaned_output else len(applied_items)
    dup_total_gt = sum(1 for a in annotations if str(a.get("expected_state") or "").strip().lower() == "removed" or "duplicate" in str(a.get("error_type") or "").strip().lower())
    dup_eval_cnt = sum(
        b["evaluated"] for k, b in by_type.items()
        if "duplicate" in k or k in DROP_ROW_ACTIONS or k == "removed"
    )
    dup_corr_cnt = sum(
        b["correct"] for k, b in by_type.items()
        if "duplicate" in k or k in DROP_ROW_ACTIONS or k == "removed"
    )

    return {
        "available": True,
        "reason": reason,
        "correction_accuracy": correction_accuracy,
        "suggested_accuracy": suggested_accuracy,
        "approval_rate_pct": approval_rate,
        "total_ground_truth_errors": len(annotations),
        "total_suggested_corrections": len(suggested_items),
        "total_applied_corrections": total_applied_count,
        "total_evaluated_corrections": evaluated_applied,
        "correct_corrections": correct_applied,
        "incorrect_corrections_count": len(incorrect_list),
        "unresolved_errors_count": len(unresolved_list),
        "correct_suggested_count": correct_suggested,
        "evaluated_suggested_count": evaluated_suggested,
        "duplicate_correction_metrics": {
            "total_gt_duplicate_groups": dup_total_gt,
            "evaluated_groups": dup_eval_cnt,
            "correctly_deduplicated_groups": dup_corr_cnt,
            "incorrect_or_unremoved_groups": max(0, dup_eval_cnt - dup_corr_cnt),
            "correctly_removed_rows": (
                unified_align.get("correctly_removed_records_count", 0)
                if unified_align
                else dup_corr_cnt
            ),
            "accuracy_pct": round((dup_corr_cnt / dup_eval_cnt) * 100.0, 2) if dup_eval_cnt > 0 else None,
        },
        "alignment_summary": (
            {
                "key_columns": unified_align["key_columns"],
                "alignment_mode": unified_align["alignment_mode"],
                "alignment_accuracy": unified_align.get("alignment_accuracy"),
                "reordered": unified_align["reordered"],
                "correctly_removed_records_count": unified_align.get("correctly_removed_records_count", 0),
                "unintentionally_deleted_records_count": unified_align.get("unintentionally_deleted_records_count", 0),
                "newly_added_records_count": unified_align.get("newly_added_records_count", 0),
                "unmatched_records_count": (unified_align.get("unmatched_records") or {}).get("total", 0),
                "ambiguous_matches_count": unified_align.get("ambiguous_matches_count", 0),
                "strategy_breakdown": unified_align.get("strategy_breakdown", {}),
            }
            if unified_align
            else None
        ),
        "by_agent": by_agent,
        "by_correction_type": by_type,
        "incorrect_corrections": incorrect_list[:50],
        "unresolved_errors": unresolved_list[:50],
    }
