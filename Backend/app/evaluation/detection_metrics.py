"""Unified Modality-Aware Issue-Instance-Level Detection Metrics (Precision, Recall, F1)."""

from __future__ import annotations

import posixpath
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

from app.evaluation.benchmark_manager import (
    align_tabular_records,
    build_column_lookup,
    build_tabular_record_index,
    is_missing_cell,
    resolve_annotation_rows,
    resolve_column_name,
    values_equivalent,
)


def _prf(tp: int, fp: int, fn: int) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if tp == 0 and fp == 0 and fn == 0:
        return None, None, None
    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    f1 = (
        round((2.0 * precision * recall) / (precision + recall), 4)
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1


def _extract_predicted_missing_cells(
    missing_report: Dict[str, Any],
    col_lookup: Optional[Dict[str, str]] = None,
) -> Set[Tuple[int, str]]:
    predicted: Set[Tuple[int, str]] = set()
    clookup = col_lookup or {}
    for col_stat in missing_report.get("column_stats", []) or []:
        col_name = resolve_column_name(col_stat.get("column"), clookup) or ""
        if not col_name:
            continue
        per_row = col_stat.get("per_row_proposals") or {}
        for row_k in per_row.keys():
            try:
                predicted.add((int(row_k), col_name))
            except (TypeError, ValueError):
                pass
        for row_num in col_stat.get("sample_row_numbers", []) or []:
            if row_num is not None:
                predicted.add((int(row_num), col_name))

    for finding in missing_report.get("findings", []) or []:
        col_name = resolve_column_name(finding.get("column_name"), clookup) or ""
        details = finding.get("details") or {}
        for row_num in details.get("row_numbers", []) or []:
            if col_name and row_num is not None:
                predicted.add((int(row_num), col_name))
        if col_name and finding.get("row_number") is not None:
            predicted.add((int(finding["row_number"]), col_name))

    return predicted


def _extract_predicted_duplicate_groups(duplicate_report: Dict[str, Any]) -> List[Dict[str, Any]]:
    groups: List[Dict[str, Any]] = []
    seen_row_sets: Set[Tuple[int, ...]] = set()
    for grp in duplicate_report.get("duplicate_groups", []) or []:
        rows = sorted({int(r) for r in (grp.get("row_numbers") or []) if r is not None})
        redundant = sorted({int(r) for r in (grp.get("redundant_rows") or []) if r is not None})
        if not rows:
            continue
        seen_row_sets.add(tuple(rows))
        groups.append(
            {
                "group_id": grp.get("group_id"),
                "duplicate_type": grp.get("duplicate_type", "exact_duplicate"),
                "rows": set(rows),
                "redundant": set(redundant) if redundant else set(rows[1:]),
            }
        )
    # Fallback when exact_duplicate_rows are reported without populated duplicate_groups
    exact_rows = sorted({int(r) for r in (duplicate_report.get("exact_duplicate_rows") or []) if r is not None})
    if exact_rows and not any(exact_rows[0] in g["rows"] for g in groups):
        groups.append(
            {
                "group_id": "EXACT-FALLBACK",
                "duplicate_type": "exact_duplicate",
                "rows": set(exact_rows),
                "redundant": set(exact_rows),
            }
        )
    return groups


def _extract_predicted_anomalies(
    anomaly_report: Dict[str, Any],
    col_lookup: Optional[Dict[str, str]] = None,
) -> Set[Tuple[int, str]]:
    predicted: Set[Tuple[int, str]] = set()
    clookup = col_lookup or {}
    for anom in anomaly_report.get("anomalies", []) or []:
        row_num = anom.get("row_number")
        col_name = resolve_column_name(anom.get("column_name"), clookup)
        if row_num is not None and col_name:
            predicted.add((int(row_num), col_name))
    return predicted


def _extract_predicted_invalid_cells(
    invalid_report: Optional[Dict[str, Any]],
    col_lookup: Optional[Dict[str, str]] = None,
) -> Set[Tuple[int, str]]:
    predicted: Set[Tuple[int, str]] = set()
    if not invalid_report:
        return predicted
    clookup = col_lookup or {}
    for item in invalid_report.get("invalid_findings", []) or []:
        row_num = item.get("row_number")
        col_name = resolve_column_name(item.get("column_name"), clookup)
        if row_num is not None and col_name:
            predicted.add((int(row_num), col_name))
    if not predicted:
        for finding in invalid_report.get("findings", []) or []:
            col_name = resolve_column_name(finding.get("column_name"), clookup)
            if not col_name:
                continue
            details = finding.get("details") or {}
            for row_num in details.get("row_numbers", []) or []:
                if row_num is not None:
                    predicted.add((int(row_num), col_name))
            if finding.get("row_number") is not None:
                predicted.add((int(finding["row_number"]), col_name))
    return predicted


def _extract_predicted_formatting_cells(
    formatting_suggestions: Optional[Sequence[Any]],
    formatting_findings: Optional[Sequence[Dict[str, Any]]],
    col_lookup: Optional[Dict[str, str]] = None,
) -> Set[Tuple[int, str]]:
    predicted: Set[Tuple[int, str]] = set()
    clookup = col_lookup or {}
    for s in formatting_suggestions or []:
        cat = s.get("issue_category") if isinstance(s, dict) else getattr(s, "issue_category", None)
        act = s.get("action_type") if isinstance(s, dict) else getattr(s, "action_type", None)
        if cat == "formatting_inconsistency" or act in {"standardize_text", "normalize_date"}:
            row_num = s.get("row_number") if isinstance(s, dict) else getattr(s, "row_number", None)
            col_raw = s.get("target_column") if isinstance(s, dict) else getattr(s, "target_column", None)
            col_name = resolve_column_name(col_raw, clookup)
            if row_num is not None and col_name:
                predicted.add((int(row_num), col_name))

    # Ambiguous or invalid date findings aren't auto-suggested, so include them explicitly
    for f in formatting_findings or []:
        itype = str(f.get("issue_type") or "").lower()
        if itype in {"ambiguous_date", "invalid_date"}:
            col_name = resolve_column_name(f.get("column_name"), clookup)
            if not col_name:
                continue
            details = f.get("details") or {}
            for row_num in details.get("row_numbers", []) or []:
                if row_num is not None:
                    predicted.add((int(row_num), col_name))
            if f.get("row_number") is not None:
                predicted.add((int(f["row_number"]), col_name))
    return predicted


def _evaluate_cell_agent(
    agent_key: str,
    label: str,
    gt_cells: Set[Tuple[int, Optional[str]]],
    pred_cells: Set[Tuple[int, str]],
) -> Dict[str, Any]:
    matched_preds: Set[Tuple[int, str]] = set()
    matched_gt: Set[Tuple[int, Optional[str]]] = set()

    for gt_row, gt_col in gt_cells:
        if gt_col is not None:
            cand = (gt_row, gt_col)
            if cand in pred_cells:
                matched_gt.add((gt_row, gt_col))
                matched_preds.add(cand)
        else:
            row_hits = [p for p in pred_cells if p[0] == gt_row]
            if row_hits:
                matched_gt.add((gt_row, gt_col))
                matched_preds.add(row_hits[0])

    tp = len(matched_gt)
    fp_items = sorted(pred_cells - matched_preds)
    fn_items = sorted((r, c or "") for (r, c) in (gt_cells - matched_gt))
    fp = len(fp_items)
    fn = len(fn_items)
    evaluated = (len(gt_cells) + len(pred_cells)) > 0
    precision, recall, f1 = _prf(tp, fp, fn)

    return {
        "agent_key": agent_key,
        "label": label,
        "modality": "tabular",
        "applicable": True,
        "evaluated": evaluated,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "ground_truth_count": len(gt_cells),
        "predicted_count": len(pred_cells),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "evidence": {
            "true_positives": [{"row_number": r, "column_name": c} for r, c in sorted(matched_preds)[:25]],
            "false_positives": [{"row_number": r, "column_name": c} for r, c in fp_items[:25]],
            "false_negatives": [{"row_number": r, "column_name": c} for r, c in fn_items[:25]],
        },
    }


def _evaluate_duplicate_agent(
    gt_dup_annotations: Sequence[Dict[str, Any]],
    pred_groups: List[Dict[str, Any]],
    rec_index: Optional[Dict[str, List[int]]] = None,
    df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    gt_units: List[Dict[str, Any]] = []
    unresolved_fn_units: List[Dict[str, Any]] = []
    for ann in gt_dup_annotations:
        resolved_row, all_rows = resolve_annotation_rows(ann, df=df, rec_index=rec_index)
        grp_rows = sorted({int(r) for r in (ann.get("duplicate_group_rows") or []) if r is not None})
        if grp_rows:
            gt_units.append({"rows": set(grp_rows), "label_row": resolved_row or grp_rows[-1]})
        elif len(all_rows) >= 2:
            gt_units.append({"rows": set(all_rows), "label_row": resolved_row or all_rows[-1]})
        elif resolved_row is not None:
            gt_units.append({"rows": {int(resolved_row)}, "label_row": int(resolved_row)})
        else:
            unresolved_fn_units.append({"rows": [], "record_id": ann.get("record_id")})

    matched_gt_indices: Set[int] = set()
    matched_pred_indices: Set[int] = set()

    for gi, gt in enumerate(gt_units):
        gt_rows = gt["rows"]
        for pi, pg in enumerate(pred_groups):
            if pi in matched_pred_indices:
                continue
            overlap = gt_rows & pg["rows"]
            if (len(gt_rows) >= 2 and len(overlap) >= 2) or (
                len(gt_rows) == 1 and gt["label_row"] in pg["rows"]
            ):
                matched_gt_indices.add(gi)
                matched_pred_indices.add(pi)
                break

    tp = len(matched_gt_indices)
    fp_groups = [pg for pi, pg in enumerate(pred_groups) if pi not in matched_pred_indices]
    fn_units = [gt for gi, gt in enumerate(gt_units) if gi not in matched_gt_indices]
    fp = len(fp_groups)
    fn = len(fn_units) + len(unresolved_fn_units)
    total_gt = len(gt_units) + len(unresolved_fn_units)
    evaluated = (total_gt + len(pred_groups)) > 0
    precision, recall, f1 = _prf(tp, fp, fn)

    return {
        "agent_key": "duplicate",
        "label": "Duplicate Detection",
        "modality": "tabular",
        "applicable": True,
        "evaluated": evaluated,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "ground_truth_count": total_gt,
        "predicted_count": len(pred_groups),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "evidence": {
            "true_positives": [
                {"rows": sorted(gt_units[gi]["rows"])} for gi in sorted(matched_gt_indices)[:25]
            ],
            "false_positives": [
                {"group_id": pg.get("group_id"), "rows": sorted(pg["rows"])} for pg in fp_groups[:25]
            ],
            "false_negatives": (
                [{"rows": sorted(gt["rows"])} for gt in fn_units] + unresolved_fn_units
            )[:25],
        },
    }


def evaluate_detection(
    has_ground_truth: bool,
    annotations: Sequence[Dict[str, Any]],
    missing_report: Dict[str, Any],
    duplicate_report: Dict[str, Any],
    anomaly_report: Dict[str, Any],
    annotation_source: str = "explicit_verified",
    invalid_report: Optional[Dict[str, Any]] = None,
    formatting_suggestions: Optional[Sequence[Any]] = None,
    formatting_findings: Optional[Sequence[Dict[str, Any]]] = None,
    corrupted_df: Optional[pd.DataFrame] = None,
    clean_ref_df: Optional[pd.DataFrame] = None,
    key_columns: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate tabular agent error detection performance (Precision, Recall, F1, TP, FP, FN)
    against ground-truth annotations. Never uses DataGuard's own predictions as ground truth.
    Resolves `row_number`, `record_id`, and case-insensitive `column_name`/`field_name`, and
    guarantees every valid GT annotation contributes to either TP or FN.
    """
    if not has_ground_truth or not annotations:
        return {
            "available": False,
            "reason": (
                "Ground-truth error annotations or a clean reference dataset are required "
                "to compute Precision, Recall, F1-score, TP, FP, and FN."
            ),
            "annotation_source": annotation_source,
            "partial_ground_truth": False,
            "inapplicable_issue_types": [],
            "overall": {},
            "agents": {},
            "by_modality": {},
        }

    col_lookup = build_column_lookup(corrupted_df.columns) if corrupted_df is not None else {}
    rec_index = (
        build_tabular_record_index(corrupted_df, key_columns=key_columns)
        if corrupted_df is not None
        else {}
    )

    gt_missing: Set[Tuple[int, Optional[str]]] = set()
    gt_dup_anns: List[Dict[str, Any]] = []
    gt_anom: Set[Tuple[int, Optional[str]]] = set()
    gt_invalid: Set[Tuple[int, Optional[str]]] = set()
    gt_formatting: Set[Tuple[int, Optional[str]]] = set()

    unresolved_by_agent: Dict[str, List[Dict[str, Any]]] = {
        "missing_value": [],
        "anomaly": [],
        "invalid_value": [],
        "formatting_inconsistency": [],
        "other": [],
    }

    for ann in annotations:
        etype = str(ann.get("error_type") or "").strip().lower()
        row_num, _ = resolve_annotation_rows(ann, df=corrupted_df, rec_index=rec_index)
        raw_col = ann.get("column_name") or ann.get("field_name")
        col_name = resolve_column_name(raw_col, col_lookup)

        if etype == "missing_value":
            if row_num is not None:
                gt_missing.add((int(row_num), col_name))
            else:
                unresolved_by_agent["missing_value"].append(ann)
        elif etype == "duplicate":
            gt_dup_anns.append(ann)
        elif etype in ("anomaly", "statistical_anomaly"):
            if row_num is not None:
                gt_anom.add((int(row_num), col_name))
            else:
                unresolved_by_agent["anomaly"].append(ann)
        elif etype == "invalid_value":
            if row_num is not None:
                gt_invalid.add((int(row_num), col_name))
            else:
                unresolved_by_agent["invalid_value"].append(ann)
        elif etype == "formatting_inconsistency":
            if row_num is not None:
                gt_formatting.add((int(row_num), col_name))
            else:
                unresolved_by_agent["formatting_inconsistency"].append(ann)
        else:
            unresolved_by_agent["other"].append(ann)

    pred_missing = _extract_predicted_missing_cells(missing_report, col_lookup)
    pred_dups = _extract_predicted_duplicate_groups(duplicate_report)
    pred_anom = _extract_predicted_anomalies(anomaly_report, col_lookup)
    pred_invalid = _extract_predicted_invalid_cells(invalid_report, col_lookup)
    pred_fmt = _extract_predicted_formatting_cells(formatting_suggestions, formatting_findings, col_lookup)

    # Separate pre-existing missing cells (missing in BOTH Clean Reference and Corrupted Input)
    # so they are reported explicitly and not penalized as False Positives on injected-error checks.
    pre_existing_missing_cells: Set[Tuple[int, str]] = set()
    pre_existing_by_col: Dict[str, int] = {}
    pred_missing_for_scoring: Set[Tuple[int, str]] = set(pred_missing)
    all_gt_cells: Set[Tuple[int, Optional[str]]] = (
        gt_missing | gt_anom | gt_invalid | gt_formatting
    )

    ref_cols = build_column_lookup(clean_ref_df.columns) if clean_ref_df is not None else {}
    clean_ref_align: Dict[int, Optional[int]] = (
        align_tabular_records(
            corrupted_df,
            clean_ref_df,
            key_columns=key_columns,
            annotations=annotations,
            require_key_when_unaligned=False,
        )["row_mapping"]
        if (clean_ref_df is not None and corrupted_df is not None and (pred_missing or pred_anom))
        else {}
    )

    if clean_ref_df is not None and corrupted_df is not None and pred_missing:
        filtered_missing: Set[Tuple[int, str]] = set()
        for row_num, col_name in pred_missing:
            is_explicit_gt = any(
                gt_r == row_num and (gt_c is None or gt_c == col_name)
                for gt_r, gt_c in gt_missing
            )
            if is_explicit_gt:
                filtered_missing.add((row_num, col_name))
                continue
            o_idx = int(row_num) - 1
            ref_idx = clean_ref_align.get(o_idx)
            corr_col = resolve_column_name(col_name, col_lookup)
            ref_col = resolve_column_name(col_name, ref_cols)
            if (
                0 <= o_idx < len(corrupted_df)
                and ref_idx is not None
                and 0 <= ref_idx < len(clean_ref_df)
                and corr_col in corrupted_df.columns
                and ref_col in clean_ref_df.columns
                and is_missing_cell(corrupted_df.iloc[o_idx][corr_col])
                and is_missing_cell(clean_ref_df.iloc[ref_idx][ref_col])
            ):
                pre_existing_missing_cells.add((row_num, col_name))
                pre_existing_by_col[col_name] = pre_existing_by_col.get(col_name, 0) + 1
            else:
                filtered_missing.add((row_num, col_name))
        pred_missing_for_scoring = filtered_missing

    # Separate legitimate pre-existing statistical outliers (unchanged from Clean Reference and not in GT)
    pre_existing_outlier_cells: Set[Tuple[int, str]] = set()
    pre_existing_outlier_by_col: Dict[str, int] = {}
    pred_anom_for_scoring: Set[Tuple[int, str]] = set(pred_anom)
    if clean_ref_df is not None and corrupted_df is not None and pred_anom:
        filtered_anom: Set[Tuple[int, str]] = set()
        for row_num, col_name in pred_anom:
            is_any_gt = any(
                gt_r == row_num and (gt_c is None or gt_c == col_name)
                for gt_r, gt_c in all_gt_cells
            )
            if is_any_gt:
                filtered_anom.add((row_num, col_name))
                continue
            o_idx = int(row_num) - 1
            ref_idx = clean_ref_align.get(o_idx)
            corr_col = resolve_column_name(col_name, col_lookup)
            ref_col = resolve_column_name(col_name, ref_cols)
            if (
                0 <= o_idx < len(corrupted_df)
                and ref_idx is not None
                and 0 <= ref_idx < len(clean_ref_df)
                and corr_col in corrupted_df.columns
                and ref_col in clean_ref_df.columns
                and values_equivalent(
                    corrupted_df.iloc[o_idx][corr_col],
                    clean_ref_df.iloc[ref_idx][ref_col],
                )
            ):
                pre_existing_outlier_cells.add((row_num, col_name))
                pre_existing_outlier_by_col[col_name] = pre_existing_outlier_by_col.get(col_name, 0) + 1
            else:
                filtered_anom.add((row_num, col_name))
        pred_anom_for_scoring = filtered_anom

    # Prevent cross-agent double-counting between Anomaly Detection and Invalid Value Detection:
    # - Anomaly Agent skips invalid_cells_set to prevent duplicate alerts (e.g., Age=999, Age=250).
    #   Credit those GT anomalies detected by Invalid Value without penalizing Invalid Value as FP or Anomaly as FN.
    # - Invalid GT cells detected statistically by Anomaly Agent (e.g., negative/out-of-range without built-in rules)
    #   are genuine corrupted cells, not Anomaly FPs (while keeping Invalid Value FN honest).
    anom_caught_by_invalid: Set[Tuple[int, Optional[str]]] = set()
    for gt_r, gt_c in gt_anom:
        anom_hit = (
            (gt_r, gt_c) in pred_anom_for_scoring
            if gt_c is not None
            else any(p[0] == gt_r for p in pred_anom_for_scoring)
        )
        if not anom_hit:
            if gt_c is not None and (gt_r, gt_c) in pred_invalid:
                anom_caught_by_invalid.add((gt_r, gt_c))
                pred_anom_for_scoring.add((gt_r, gt_c))
            elif gt_c is None:
                inv_hits = [p for p in pred_invalid if p[0] == gt_r]
                if inv_hits:
                    anom_caught_by_invalid.add((gt_r, gt_c))
                    pred_anom_for_scoring.add(inv_hits[0])

    pred_invalid_for_scoring: Set[Tuple[int, str]] = {
        (r, c)
        for (r, c) in pred_invalid
        if not any(
            gt_r == r and (gt_c is None or gt_c == c)
            for gt_r, gt_c in anom_caught_by_invalid
        )
    }

    invalid_caught_by_anom: Set[Tuple[int, str]] = {
        (r, c)
        for (r, c) in pred_anom_for_scoring
        if any(gt_r == r and (gt_c is None or gt_c == c) for gt_r, gt_c in gt_invalid)
        and (r, c) not in pred_invalid_for_scoring
    }
    pred_anom_for_scoring = pred_anom_for_scoring - invalid_caught_by_anom

    def _add_unresolved_fns(eval_dict: Dict[str, Any], extra_fns: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not extra_fns:
            return eval_dict
        eval_dict["fn"] += len(extra_fns)
        eval_dict["ground_truth_count"] += len(extra_fns)
        eval_dict["evaluated"] = True
        p, r, f1 = _prf(eval_dict["tp"], eval_dict["fp"], eval_dict["fn"])
        eval_dict["precision"] = p
        eval_dict["recall"] = r
        eval_dict["f1_score"] = f1
        fns = list(eval_dict["evidence"].get("false_negatives") or [])
        for ex in extra_fns:
            fns.append(
                {
                    "row_number": ex.get("row_number"),
                    "record_id": ex.get("record_id"),
                    "column_name": ex.get("column_name") or ex.get("field_name") or "",
                }
            )
        eval_dict["evidence"]["false_negatives"] = fns[:25]
        return eval_dict

    missing_eval = _add_unresolved_fns(
        _evaluate_cell_agent("missing_value", "Missing Value Detection", gt_missing, pred_missing_for_scoring),
        unresolved_by_agent["missing_value"],
    )
    missing_eval["raw_predicted_count"] = len(pred_missing)
    missing_eval["pre_existing_missing_count"] = len(pre_existing_missing_cells)
    dup_eval = _evaluate_duplicate_agent(gt_dup_anns, pred_dups, rec_index=rec_index, df=corrupted_df)
    anom_eval = _add_unresolved_fns(
        _evaluate_cell_agent("anomaly", "Anomaly Detection", gt_anom, pred_anom_for_scoring),
        unresolved_by_agent["anomaly"],
    )
    anom_eval["raw_predicted_count"] = len(pred_anom)
    anom_eval["pre_existing_outlier_count"] = len(pre_existing_outlier_cells)
    anom_eval["cross_agent_reconciled_tp_count"] = len(anom_caught_by_invalid)
    anom_eval["cross_agent_overlap_count"] = len(invalid_caught_by_anom)

    agents: Dict[str, Dict[str, Any]] = {
        "missing_value": missing_eval,
        "duplicate": dup_eval,
        "anomaly": anom_eval,
    }

    if invalid_report is not None or gt_invalid or unresolved_by_agent["invalid_value"]:
        inv_eval = _add_unresolved_fns(
            _evaluate_cell_agent("invalid_value", "Invalid Value Detection", gt_invalid, pred_invalid_for_scoring),
            unresolved_by_agent["invalid_value"],
        )
        inv_eval["raw_predicted_count"] = len(pred_invalid)
        inv_eval["cross_agent_overlap_count"] = len(anom_caught_by_invalid)
        inv_eval["caught_by_other_agent_fn_count"] = len(invalid_caught_by_anom)
        agents["invalid_value"] = inv_eval

    if formatting_suggestions is not None or gt_formatting or unresolved_by_agent["formatting_inconsistency"]:
        if gt_formatting or pred_fmt or unresolved_by_agent["formatting_inconsistency"]:
            agents["formatting_inconsistency"] = _add_unresolved_fns(
                _evaluate_cell_agent(
                    "formatting_inconsistency",
                    "Formatting Consistency Detection",
                    gt_formatting,
                    pred_fmt,
                ),
                unresolved_by_agent["formatting_inconsistency"],
            )

    extra_fn = len(unresolved_by_agent["other"])
    total_tp = sum(a["tp"] for a in agents.values())
    total_fp = sum(a["fp"] for a in agents.values())
    total_fn = sum(a["fn"] for a in agents.values()) + extra_fn
    total_gt = sum(a["ground_truth_count"] for a in agents.values()) + extra_fn
    overall_p, overall_r, overall_f1 = _prf(total_tp, total_fp, total_fn)

    overall = {
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "ground_truth_count": total_gt,
        "predicted_count": sum(a["predicted_count"] for a in agents.values()),
        "precision": overall_p,
        "recall": overall_r,
        "f1_score": overall_f1,
    }

    return {
        "available": True,
        "reason": None,
        "annotation_source": annotation_source,
        "partial_ground_truth": False,
        "inapplicable_issue_types": [],
        "overall": overall,
        "agents": agents,
        "by_modality": {"tabular": {"available": True, **overall}},
        "pre_existing_missing": {
            "available": bool(clean_ref_df is not None),
            "total": len(pre_existing_missing_cells),
            "by_column": dict(sorted(pre_existing_by_col.items(), key=lambda kv: (-kv[1], kv[0]))),
            "raw_missing_detected_total": len(pred_missing),
            "sample_cells": [
                {"row_number": r, "column_name": c}
                for r, c in sorted(pre_existing_missing_cells)[:25]
            ],
        },
        "pre_existing_outliers": {
            "available": bool(clean_ref_df is not None),
            "total": len(pre_existing_outlier_cells),
            "by_column": dict(sorted(pre_existing_outlier_by_col.items(), key=lambda kv: (-kv[1], kv[0]))),
            "raw_anomalies_detected_total": len(pred_anom),
            "sample_cells": [
                {"row_number": r, "column_name": c}
                for r, c in sorted(pre_existing_outlier_cells)[:25]
            ],
        },
        "cross_agent_overlap": {
            "anomaly_gt_caught_by_invalid_value": [
                {"row_number": r, "column_name": c or ""}
                for r, c in sorted(anom_caught_by_invalid)
            ],
            "invalid_gt_caught_by_anomaly": [
                {"row_number": r, "column_name": c}
                for r, c in sorted(invalid_caught_by_anom)
            ],
            "total_gt_detected_by_any_agent": total_tp + len(invalid_caught_by_anom),
        },
    }


_ERROR_FAMILY_MAP: Dict[str, str] = {
    # Missing text / empty message
    "missing_text": "missing_text",
    "empty_string": "missing_text",
    "whitespace_only": "missing_text",
    "null_text": "missing_text",
    "empty_message": "missing_text",
    "missing_value": "missing_value",
    # Duplicates
    "duplicate": "duplicate",
    "exact_duplicate": "duplicate_text",
    "normalized_duplicate": "duplicate_text",
    "semantic_duplicate": "duplicate_text",
    "duplicate_message": "duplicate_text",
    # Text noise / formatting
    "html_tags": "text_noise",
    "html_noise": "text_noise",
    "whitespace_noise": "text_noise",
    "special_chars": "text_noise",
    "ocr_artifacts": "text_noise",
    "encoding_corruption": "text_noise",
    "garbled_text": "text_noise",
    "repeated_chars": "text_noise",
    "excessive_whitespace": "text_noise",
    "noise_text": "text_noise",
    "text_noise": "text_noise",
    "spelling_typo": "spelling_grammar",
    "grammar_issue": "spelling_grammar",
    "spelling_grammar": "spelling_grammar",
    "casing_inconsistency": "text_formatting",
    "extremely_short_text": "structure_label",
    "label_inconsistency": "label_issue",
    "inconsistent_label": "label_issue",
    "missing_label": "label_issue",
    "image_label_conflict": "label_issue",
    "audio_label_conflict": "label_issue",
    # Conversational structure & consistency
    "missing_conversation_id": "missing_conversation_id",
    "missing_turn_number": "turn_number_issue",
    "invalid_turn_number": "turn_number_issue",
    "duplicate_turn_number": "duplicate_turn_number",
    "turn_sequence_gap": "turn_sequence_issue",
    "incorrect_turn_sequence": "turn_sequence_issue",
    "invalid_conversation_grouping": "conversation_grouping",
    "invalid_speaker_role": "speaker_role_issue",
    "missing_speaker_role": "speaker_role_issue",
    "missing_timestamp": "timestamp_issue",
    "invalid_timestamp": "timestamp_issue",
    "inconsistent_timestamp_ordering": "timestamp_issue",
    # Image integrity / quality
    "missing_image": "missing_image",
    "missing_image_reference": "missing_image",
    "broken_image_url": "missing_image",
    "corrupted_image": "corrupted_image",
    "unreadable_image": "corrupted_image",
    "exact_image_duplicate": "duplicate_image",
    "near_image_duplicate": "duplicate_image",
    "blurry_image": "image_quality",
    "low_resolution": "image_quality",
    "extreme_aspect_ratio": "image_quality",
    "overexposed_image": "image_quality",
    "underexposed_image": "image_quality",
    "format_mismatch": "image_format",
    "unsupported_image_format": "image_format",
    # Audio integrity / quality / metadata
    "missing_audio": "missing_audio",
    "broken_audio_url": "missing_audio",
    "corrupted_audio": "corrupted_audio",
    "unreadable_audio": "corrupted_audio",
    "invalid_audio_signature": "corrupted_audio",
    "exact_audio_duplicate": "duplicate_audio",
    "near_audio_duplicate": "duplicate_audio",
    "silence_only": "audio_signal",
    "excessive_silence": "audio_signal",
    "clipping": "audio_signal",
    "distortion": "audio_signal",
    "abnormal_volume": "audio_signal",
    "high_noise_floor": "audio_signal",
    "sample_rate_inconsistency": "audio_metadata",
    "channel_inconsistency": "audio_metadata",
    "format_inconsistency": "audio_metadata",
    "duration_outlier": "audio_metadata",
    "invalid_duration": "audio_metadata",
    "missing_audio_metadata": "audio_metadata",
}

_MODALITY_ALLOWED_FAMILIES: Dict[str, Set[str]] = {
    "tabular": {"missing_value", "duplicate", "anomaly", "invalid_value", "formatting_inconsistency"},
    "text": {"missing_text", "duplicate_text", "text_noise", "spelling_grammar", "text_formatting", "structure_label", "label_issue"},
    "conversational": {
        "missing_text", "duplicate_text", "text_noise", "spelling_grammar", "text_formatting",
        "missing_conversation_id", "turn_number_issue", "duplicate_turn_number",
        "turn_sequence_issue", "conversation_grouping", "speaker_role_issue", "timestamp_issue",
    },
    "image": {"missing_image", "corrupted_image", "duplicate_image", "image_quality", "image_format", "label_issue"},
    "audio": {"missing_audio", "corrupted_audio", "duplicate_audio", "audio_signal", "audio_metadata", "label_issue"},
}


def _infer_issue_modality(issue: Dict[str, Any], default_modality: str) -> str:
    if issue.get("modality"):
        return str(issue["modality"]).lower()
    cat = str(issue.get("issue_category") or "").lower()
    itype = str(issue.get("issue_type") or issue.get("error_type") or "").lower()
    if "audio" in cat or "audio" in itype or itype in {"silence_only", "clipping", "excessive_silence", "high_noise_floor"}:
        return "audio"
    if "image" in cat or "image" in itype or itype in {"blurry_image", "low_resolution", "format_mismatch"}:
        return "image"
    if "conversation" in cat or itype in {
        "missing_conversation_id", "duplicate_turn_number", "turn_sequence_gap",
        "incorrect_turn_sequence", "invalid_speaker_role", "missing_timestamp",
        "inconsistent_timestamp_ordering", "empty_message",
    }:
        return "conversational"
    if cat in {"missing_text", "duplicate_text", "text_noise", "spelling_grammar", "structure_label", "text_metadata"}:
        return "conversational" if default_modality == "conversational" else "text"
    if cat in {"tabular_metadata", "missing_value", "duplicate", "anomaly", "invalid_value"}:
        return "tabular"
    return default_modality


def _norm_asset(val: Optional[str]) -> Optional[str]:
    if not val:
        return None
    clean = str(val).replace("\\", "/").strip().lower()
    return posixpath.basename(clean) or clean


def _canonicalize_issue_instance(item: Dict[str, Any], default_modality: str) -> Dict[str, Any]:
    raw_type = str(item.get("issue_type") or item.get("error_type") or "unknown").strip().lower()
    raw_cat = str(item.get("issue_category") or "").strip().lower()
    family = _ERROR_FAMILY_MAP.get(raw_type) or _ERROR_FAMILY_MAP.get(raw_cat) or raw_type
    mod = _infer_issue_modality(item, default_modality)

    row_num = item.get("row_number")
    row_int = int(row_num) if row_num is not None and str(row_num).isdigit() else None
    rec_id = str(item.get("record_id")).strip() if item.get("record_id") else None
    field_name = item.get("field_name") or item.get("column_name")
    field_str = str(field_name).strip().lower() if field_name else None
    conv_id = str(item.get("conversation_id")).strip() if item.get("conversation_id") else None
    turn_str = str(item.get("turn_number")).strip() if item.get("turn_number") is not None else None
    asset_raw = item.get("asset_path") or item.get("image_path") or item.get("audio_path") or item.get("file_id")
    asset_base = _norm_asset(asset_raw)

    dup_rows: Set[int] = {int(r) for r in (item.get("duplicate_group_rows") or []) if r is not None}
    if row_int is not None and ("duplicate" in family):
        dup_rows.add(row_int)
    details = item.get("details") or {}
    if isinstance(details, dict):
        for occ in details.get("occurrences") or []:
            if isinstance(occ, dict) and occ.get("row_number") is not None:
                dup_rows.add(int(occ["row_number"]))

    agent_name = str(item.get("agent_name") or item.get("agent_source") or f"{mod}_detector")
    dedup_key = (mod, family, row_int, asset_base or rec_id, field_str, conv_id, turn_str)

    return {
        "raw_type": raw_type,
        "family": family,
        "modality": mod,
        "row_number": row_int,
        "record_id": rec_id,
        "field_name": field_str,
        "conversation_id": conv_id,
        "turn_number": turn_str,
        "asset_base": asset_base,
        "dup_rows": dup_rows,
        "matched_record_id": str(item.get("matched_record_id")).strip() if item.get("matched_record_id") else None,
        "agent_name": agent_name,
        "dedup_key": dedup_key,
    }


def _instances_match(gt: Dict[str, Any], pred: Dict[str, Any]) -> bool:
    if gt["modality"] != pred["modality"]:
        # Allow conversational vs text overlap on shared text checks when conversational routes text agents
        if not ({gt["modality"], pred["modality"]} <= {"conversational", "text"}):
            return False

    # Same error family OR exact raw type
    if gt["family"] != pred["family"] and gt["raw_type"] != pred["raw_type"]:
        return False

    # Asset match (image / audio)
    if gt["asset_base"] and pred["asset_base"]:
        return gt["asset_base"] == pred["asset_base"]

    # Duplicate group overlap match
    if "duplicate" in gt["family"] and gt["dup_rows"] and pred["dup_rows"]:
        if len(gt["dup_rows"] & pred["dup_rows"]) >= 1:
            return True

    # Conversational match
    if gt["conversation_id"] and pred["conversation_id"]:
        if gt["conversation_id"] != pred["conversation_id"]:
            return False
        if gt["turn_number"] and pred["turn_number"] and gt["turn_number"] != pred["turn_number"]:
            return False
        if gt["field_name"] and pred["field_name"] and gt["field_name"] != pred["field_name"]:
            return False
        return True

    # Row / record locator match
    row_match = gt["row_number"] is not None and pred["row_number"] is not None and gt["row_number"] == pred["row_number"]
    rec_match = bool(gt["record_id"] and pred["record_id"] and gt["record_id"] == pred["record_id"])
    if not (row_match or rec_match):
        return False

    if gt["field_name"] and pred["field_name"] and gt["field_name"] != pred["field_name"]:
        return False
    return True


def evaluate_unified_detection(
    *,
    dataset_type: str,
    detected_modalities: Sequence[str],
    has_ground_truth: bool,
    annotations: Sequence[Dict[str, Any]],
    detected_issues: Sequence[Dict[str, Any]],
    annotation_source: str = "explicit_verified",
    tabular_reports: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Modality-aware issue-instance-level Detection Evaluation across all 6 DataGuard AI dataset types.
    Deduplicates multi-agent reports on identical underlying issues before scoring TP/FP/FN,
    excludes inapplicable issue types, and handles missing or partial ground truth explicitly.
    """
    if not has_ground_truth or not annotations:
        return {
            "available": False,
            "reason": (
                "Ground-truth error annotations or a clean reference dataset are required "
                "to compute Precision, Recall, F1-score, TP, FP, and FN."
            ),
            "annotation_source": annotation_source,
            "partial_ground_truth": False,
            "inapplicable_issue_types": [],
            "overall": {},
            "agents": {},
            "by_modality": {},
        }

    # For tabular datasets when tabular_reports are supplied, preserve exact legacy tabular agent structure
    if dataset_type == "tabular" and tabular_reports is not None:
        return evaluate_detection(
            has_ground_truth=has_ground_truth,
            annotations=annotations,
            missing_report=tabular_reports.get("missing_report") or {},
            duplicate_report=tabular_reports.get("duplicate_report") or {},
            anomaly_report=tabular_reports.get("anomaly_report") or {},
            annotation_source=annotation_source,
            invalid_report=tabular_reports.get("invalid_report"),
            corrupted_df=tabular_reports.get("corrupted_df"),
            clean_ref_df=tabular_reports.get("clean_ref_df"),
            key_columns=tabular_reports.get("key_columns"),
        )

    active_mods = set(detected_modalities or [dataset_type])
    allowed_families: Set[str] = set()
    for m in active_mods:
        allowed_families |= _MODALITY_ALLOWED_FAMILIES.get(m, set())

    inapplicable: List[str] = []
    gt_items: List[Dict[str, Any]] = []
    for ann in annotations:
        raw_t = str(ann.get("error_type") or "").strip().lower()
        fam = _ERROR_FAMILY_MAP.get(raw_t, raw_t)
        if dataset_type != "multimodal" and allowed_families and fam not in allowed_families:
            inapplicable.append(raw_t)
            continue
        gt_items.append(_canonicalize_issue_instance(ann, dataset_type if dataset_type != "multimodal" else "image"))

    if not gt_items:
        return {
            "available": False,
            "reason": "None of the supplied ground-truth annotations apply to this dataset modality.",
            "annotation_source": annotation_source,
            "partial_ground_truth": True,
            "inapplicable_issue_types": sorted(set(inapplicable)),
            "overall": {},
            "agents": {},
            "by_modality": {},
        }

    # Deduplicate overlapping predictions across agents so the same underlying issue isn't double-counted
    seen_pred_keys: Set[Tuple[Any, ...]] = set()
    pred_items: List[Dict[str, Any]] = []
    for iss in detected_issues:
        inst = _canonicalize_issue_instance(iss, dataset_type if dataset_type != "multimodal" else "image")
        if inst["dedup_key"] in seen_pred_keys:
            continue
        seen_pred_keys.add(inst["dedup_key"])
        pred_items.append(inst)

    gt_modalities = {g["modality"] for g in gt_items}
    pred_modalities = {p["modality"] for p in pred_items}
    gt_families = {g["family"] for g in gt_items}
    pred_families = {p["family"] for p in pred_items}
    unannotated_mods = sorted(m for m in pred_modalities if m not in gt_modalities and m in active_mods)
    partial_gt = (
        bool(unannotated_mods)
        or (dataset_type == "multimodal" and len(active_mods) > len(gt_modalities))
        or (annotation_source == "explicit_verified" and bool(pred_families - gt_families))
    )

    # Filter predictions to modalities covered by GT when evaluating partial multimodal GT
    scorable_preds = [p for p in pred_items if p["modality"] in gt_modalities] if unannotated_mods else pred_items

    matched_gt: Set[int] = set()
    matched_pred: Set[int] = set()
    for gi, gt in enumerate(gt_items):
        for pi, pred in enumerate(scorable_preds):
            if pi in matched_pred:
                continue
            if _instances_match(gt, pred):
                matched_gt.add(gi)
                matched_pred.add(pi)
                break

    # Aggregate by agent and by modality
    agents_out: Dict[str, Dict[str, Any]] = {}
    by_modality: Dict[str, Dict[str, Any]] = {}

    def _ensure_bucket(target: Dict[str, Dict[str, Any]], key: str, label: str, mod: Optional[str]) -> Dict[str, Any]:
        return target.setdefault(
            key,
            {
                "agent_key": key,
                "label": label,
                "modality": mod,
                "applicable": True,
                "evaluated": True,
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "ground_truth_count": 0,
                "predicted_count": 0,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "evidence": {"true_positives": [], "false_positives": [], "false_negatives": []},
            },
        )

    for pi, pred in enumerate(scorable_preds):
        akey = pred["agent_name"].lower().replace(" ", "_").replace("&", "and")
        ab = _ensure_bucket(agents_out, akey, pred["agent_name"], pred["modality"])
        mb = _ensure_bucket(by_modality, pred["modality"], pred["modality"].title(), pred["modality"])
        ab["predicted_count"] += 1
        mb["predicted_count"] += 1
        if pi in matched_pred:
            ab["tp"] += 1
            mb["tp"] += 1
            ab["ground_truth_count"] += 1
            mb["ground_truth_count"] += 1
        else:
            ab["fp"] += 1
            mb["fp"] += 1

    for gi, gt in enumerate(gt_items):
        if gi in matched_gt:
            continue
        mb = _ensure_bucket(by_modality, gt["modality"], gt["modality"].title(), gt["modality"])
        mb["fn"] += 1
        mb["ground_truth_count"] += 1
        # Assign FN to family/modality bucket so FN is reflected in agent table too
        fn_key = f"{gt['modality']}_{gt['family']}"
        ab = _ensure_bucket(agents_out, fn_key, f"{gt['modality'].title()} ({gt['family']})", gt["modality"])
        ab["fn"] += 1
        ab["ground_truth_count"] += 1

    for m_unann in unannotated_mods:
        by_modality[m_unann] = {
            "available": False,
            "evaluated": False,
            "reason": f"Partial ground truth: no ground-truth annotations provided for modality '{m_unann}'.",
            "predicted_count": sum(1 for p in pred_items if p["modality"] == m_unann),
        }

    for bucket in list(agents_out.values()) + [v for v in by_modality.values() if v.get("evaluated")]:
        p, r, f1 = _prf(bucket["tp"], bucket["fp"], bucket["fn"])
        bucket["precision"] = p
        bucket["recall"] = r
        bucket["f1_score"] = f1

    total_tp = len(matched_gt)
    total_fp = len(scorable_preds) - len(matched_pred)
    total_fn = len(gt_items) - len(matched_gt)
    ov_p, ov_r, ov_f1 = _prf(total_tp, total_fp, total_fn)

    reason = None
    if partial_gt:
        reason = (
            "Partial ground truth: annotations cover only a subset of present modalities "
            f"({sorted(gt_modalities)}); unannotated modalities ({unannotated_mods}) were excluded from false positives."
        )

    return {
        "available": True,
        "reason": reason,
        "annotation_source": annotation_source,
        "partial_ground_truth": partial_gt,
        "inapplicable_issue_types": sorted(set(inapplicable)),
        "overall": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "ground_truth_count": len(gt_items),
            "predicted_count": len(scorable_preds),
            "precision": ov_p,
            "recall": ov_r,
            "f1_score": ov_f1,
        },
        "agents": agents_out,
        "by_modality": by_modality,
    }
