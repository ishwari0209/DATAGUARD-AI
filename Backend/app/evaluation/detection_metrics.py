from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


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


def _extract_predicted_missing_cells(missing_report: Dict[str, Any]) -> Set[Tuple[int, str]]:
    predicted: Set[Tuple[int, str]] = set()
    for col_stat in missing_report.get("column_stats", []) or []:
        col_name = str(col_stat.get("column") or "")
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
        col_name = str(finding.get("column_name") or "")
        details = finding.get("details") or {}
        for row_num in details.get("row_numbers", []) or []:
            if col_name and row_num is not None:
                predicted.add((int(row_num), col_name))
        if col_name and finding.get("row_number") is not None:
            predicted.add((int(finding["row_number"]), col_name))

    return predicted


def _extract_predicted_duplicate_groups(duplicate_report: Dict[str, Any]) -> List[Dict[str, Any]]:
    groups: List[Dict[str, Any]] = []
    for grp in duplicate_report.get("duplicate_groups", []) or []:
        rows = sorted({int(r) for r in (grp.get("row_numbers") or []) if r is not None})
        redundant = sorted({int(r) for r in (grp.get("redundant_rows") or []) if r is not None})
        if not rows:
            continue
        groups.append(
            {
                "group_id": grp.get("group_id"),
                "duplicate_type": grp.get("duplicate_type", "exact_duplicate"),
                "rows": set(rows),
                "redundant": set(redundant) if redundant else set(rows[1:]),
            }
        )
    return groups


def _extract_predicted_anomalies(anomaly_report: Dict[str, Any]) -> Set[Tuple[int, str]]:
    predicted: Set[Tuple[int, str]] = set()
    for anom in anomaly_report.get("anomalies", []) or []:
        row_num = anom.get("row_number")
        col_name = anom.get("column_name")
        if row_num is not None and col_name:
            predicted.add((int(row_num), str(col_name)))
    return predicted


def _evaluate_cell_agent(
    agent_key: str,
    label: str,
    gt_cells: Set[Tuple[int, Optional[str]]],
    pred_cells: Set[Tuple[int, str]],
) -> Dict[str, Any]:
    # Match (row, col) exactly; if GT omitted column_name, match on row_number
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
    fn_items = sorted(
        (r, c or "") for (r, c) in (gt_cells - matched_gt)
    )
    fp = len(fp_items)
    fn = len(fn_items)
    evaluated = (len(gt_cells) + len(pred_cells)) > 0
    precision, recall, f1 = _prf(tp, fp, fn)

    return {
        "agent_key": agent_key,
        "label": label,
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
) -> Dict[str, Any]:
    # Build GT units: each unit is a set of row_numbers in the group or a target duplicate row
    gt_units: List[Dict[str, Any]] = []
    for ann in gt_dup_annotations:
        grp_rows = sorted({int(r) for r in (ann.get("duplicate_group_rows") or []) if r is not None})
        row_num = ann.get("row_number")
        if grp_rows:
            gt_units.append({"rows": set(grp_rows), "label_row": row_num or grp_rows[-1]})
        elif row_num is not None:
            gt_units.append({"rows": {int(row_num)}, "label_row": int(row_num)})

    matched_gt_indices: Set[int] = set()
    matched_pred_indices: Set[int] = set()

    for gi, gt in enumerate(gt_units):
        gt_rows = gt["rows"]
        for pi, pg in enumerate(pred_groups):
            if pi in matched_pred_indices:
                continue
            overlap = gt_rows & pg["rows"]
            # Match if >=2 rows overlap in a group OR target row is in predicted duplicate group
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
    fn = len(fn_units)
    evaluated = (len(gt_units) + len(pred_groups)) > 0
    precision, recall, f1 = _prf(tp, fp, fn)

    return {
        "agent_key": "duplicate",
        "label": "Duplicate Detection",
        "evaluated": evaluated,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "ground_truth_count": len(gt_units),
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
            "false_negatives": [
                {"rows": sorted(gt["rows"])} for gt in fn_units[:25]
            ],
        },
    }


def evaluate_detection(
    has_ground_truth: bool,
    annotations: Sequence[Dict[str, Any]],
    missing_report: Dict[str, Any],
    duplicate_report: Dict[str, Any],
    anomaly_report: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluate agent error detection performance (Precision, Recall, F1, TP, FP, FN)
    against ground-truth annotations. Never uses DataGuard's own predictions as ground truth.
    """
    if not has_ground_truth or not annotations:
        return {
            "available": False,
            "reason": (
                "Ground-truth error annotations or a clean reference dataset are required "
                "to compute Precision, Recall, F1-score, TP, FP, and FN."
            ),
            "overall": {},
            "agents": {},
        }

    gt_missing: Set[Tuple[int, Optional[str]]] = set()
    gt_dup_anns: List[Dict[str, Any]] = []
    gt_anom: Set[Tuple[int, Optional[str]]] = set()

    for ann in annotations:
        etype = str(ann.get("error_type") or "").strip().lower()
        row_num = ann.get("row_number")
        col_name = ann.get("column_name")
        if etype == "missing_value" and row_num is not None:
            gt_missing.add((int(row_num), str(col_name) if col_name else None))
        elif etype == "duplicate":
            gt_dup_anns.append(ann)
        elif etype in ("anomaly", "statistical_anomaly") and row_num is not None:
            gt_anom.add((int(row_num), str(col_name) if col_name else None))

    pred_missing = _extract_predicted_missing_cells(missing_report)
    pred_dups = _extract_predicted_duplicate_groups(duplicate_report)
    pred_anom = _extract_predicted_anomalies(anomaly_report)

    missing_eval = _evaluate_cell_agent("missing_value", "Missing Value Detection", gt_missing, pred_missing)
    dup_eval = _evaluate_duplicate_agent(gt_dup_anns, pred_dups)
    anom_eval = _evaluate_cell_agent("anomaly", "Anomaly Detection", gt_anom, pred_anom)

    agents = {
        "missing_value": missing_eval,
        "duplicate": dup_eval,
        "anomaly": anom_eval,
    }

    total_tp = sum(a["tp"] for a in agents.values())
    total_fp = sum(a["fp"] for a in agents.values())
    total_fn = sum(a["fn"] for a in agents.values())
    overall_p, overall_r, overall_f1 = _prf(total_tp, total_fp, total_fn)

    return {
        "available": True,
        "reason": None,
        "overall": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "ground_truth_count": sum(a["ground_truth_count"] for a in agents.values()),
            "predicted_count": sum(a["predicted_count"] for a in agents.values()),
            "precision": overall_p,
            "recall": overall_r,
            "f1_score": overall_f1,
        },
        "agents": agents,
    }
