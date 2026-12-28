import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from app.agents.anomaly_agent import run_anomaly_agent
from app.agents.data_correction_agent import (
    detect_date_formatting_issues,
    detect_text_formatting_issues,
)
from app.agents.duplicate_agent import run_duplicate_agent
from app.agents.invalid_value_agent import _build_effective_rules, run_invalid_value_agent
from app.agents.missing_value_agent import run_missing_value_agent
from app.agents.quality_scorer import compute_quality_scores


def _normalize_scalar_token(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val).strip()
    if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
        s = s[:-2]
    return s


def _col_validation_context_hash(validation_rules: Optional[Dict[str, Any]], col_name: str) -> str:
    rules = _build_effective_rules(validation_rules)
    payload = {
        "ranges": (rules.get("ranges") or {}).get(col_name),
        "domain_rules": (rules.get("domain_rules") or {}).get(col_name),
        "format_rules": (rules.get("format_rules") or {}).get(col_name),
        "reference_lists": (rules.get("reference_lists") or {}).get(col_name),
        "business_rules": rules.get("business_rules") or {},
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _finding_signature(issue_type: str, column_name: Any, observed_value: Any) -> tuple:
    """Create a stable comparison signature across original and cleaned datasets."""
    if issue_type in {"numerical_anomaly", "statistical_anomaly"}:
        return ("statistical_anomaly", column_name or "", _normalize_scalar_token(observed_value))
    return (issue_type, column_name or "", "")


def _summarize_cleaned_duplicates(
    duplicate_report: Dict[str, Any],
    original_findings: List[Any],
    corrected_history: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build synchronized group-vs-row duplicate validation counts for the cleaned dataset."""
    dup_groups = list(duplicate_report.get("duplicate_groups") or [])

    kept_sigs = set()
    dismissed_sigs = set()
    applied_dup_groups = 0
    applied_dup_rows = 0
    kept_groups = 0
    dismissed_groups = 0

    for entry in corrected_history or []:
        act = entry.get("action_type")
        orig_sig = _normalize_scalar_token(entry.get("original"))
        if act in ("keep_one_remove_duplicates", "merge_records", "drop_duplicate_row"):
            applied_dup_groups += 1
            dropped = entry.get("dropped_rows") or []
            applied_dup_rows += len(dropped) if isinstance(dropped, list) else 0
        elif act == "keep_all" and entry.get("group_id"):
            kept_groups += 1
            if orig_sig:
                kept_sigs.add(orig_sig)
        elif act in ("mark_not_duplicate", "dismiss_issue") and entry.get("group_id"):
            dismissed_groups += 1
            if orig_sig:
                dismissed_sigs.add(orig_sig)

    exact_groups = [g for g in dup_groups if g.get("duplicate_type") == "exact_duplicate"]
    key_groups = [g for g in dup_groups if g.get("duplicate_type") == "key_based_duplicate"]
    near_groups = [g for g in dup_groups if g.get("duplicate_type") == "near_duplicate"]
    comp_groups = [g for g in dup_groups if g.get("duplicate_type") == "composite_key_duplicate"]
    conflict_groups = [g for g in dup_groups if g.get("duplicate_type") == "potential_key_conflict"]

    def _group_sig(grp: Dict[str, Any]) -> str:
        matching_vals = grp.get("matching_values") or {}
        if matching_vals:
            return _normalize_scalar_token(
                ", ".join(f"{k}={v}" for k, v in matching_vals.items())
            )
        return _normalize_scalar_token(
            f"Rows {', '.join(str(r) for r in (grp.get('row_numbers') or []))}"
        )

    unresolved_groups: List[Dict[str, Any]] = []
    for grp in dup_groups:
        sig = _group_sig(grp)
        if sig and (sig in kept_sigs or sig in dismissed_sigs):
            continue
        unresolved_groups.append(
            {
                "group_id": grp.get("group_id"),
                "duplicate_type": grp.get("duplicate_type"),
                "row_numbers": list(grp.get("row_numbers") or []),
                "primary_row": grp.get("primary_row"),
                "redundant_rows": list(grp.get("redundant_rows") or []),
                "matching_columns": list(grp.get("matching_columns") or []),
                "matching_values": dict(grp.get("matching_values") or {}),
                "conflicting_columns": list(grp.get("conflicting_columns") or []),
                "similarity_score": grp.get("similarity_score", 1.0),
                "reason": grp.get("reason", ""),
                "recommended_action": grp.get("recommended_action", "manual_review"),
                "can_safe_merge": bool(grp.get("can_safe_merge", False)),
            }
        )

    orig_exact_rows = 0
    for f in original_findings or []:
        if getattr(f, "issue_type", None) == "exact_duplicate":
            orig_exact_rows += int(getattr(f, "affected_count", 0) or 0)

    rem_exact_rows = int(duplicate_report.get("exact_duplicate_count", 0) or 0)
    resolved_rows = max(applied_dup_rows, max(0, orig_exact_rows - rem_exact_rows))

    return {
        "remaining_duplicate_groups": len(dup_groups),
        "remaining_unresolved_groups": len(unresolved_groups),
        "remaining_exact_duplicate_groups": len(exact_groups),
        "remaining_exact_duplicate_rows": rem_exact_rows,
        "remaining_key_duplicate_groups": len(key_groups),
        "remaining_near_duplicate_groups": len(near_groups),
        "remaining_composite_duplicate_groups": len(comp_groups),
        "remaining_conflict_groups": len(conflict_groups),
        "remaining_affected_rows": int(duplicate_report.get("affected_row_count", 0) or 0),
        "resolved_duplicate_groups": applied_dup_groups,
        "resolved_duplicate_rows": resolved_rows,
        "kept_duplicate_groups": kept_groups,
        "dismissed_duplicate_groups": dismissed_groups,
        "unresolved_duplicate_groups": unresolved_groups[:40],
        "summary": duplicate_report.get("summary", ""),
    }


def validate_cleaned_dataset(
    df_clean: pd.DataFrame,
    original_run: Any,
    dataset_version: str,
    corrections_approved_count: int,
    corrections_applied_count: int,
    validation_rules_override: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Post-Correction Validation:
    Validates the separate cleaned dataset against deterministic rules and Isolation Forest,
    calculates updated quality scores, and clearly separates:
      - confirmed issues remaining
      - verified legitimate anomalies (confirmed valid; original preserved)
      - dismissed alerts (suppressed false positives; NOT counted as confirmed valid values)
      - newly discovered anomalies/issues
      - corrections actually applied
    Never triggers another correction cycle or generates new CorrectionSuggestion rows.
    """
    work_df = df_clean.reset_index(drop=True)

    missing_report = run_missing_value_agent(work_df)
    duplicate_report = run_duplicate_agent(work_df)

    effective_validation_rules = (
        validation_rules_override
        if validation_rules_override is not None
        else (original_run.summary_report or {}).get("invalid_overview", {}).get("rule_config_used")
    )
    inv_report = run_invalid_value_agent(
        work_df,
        validation_rules=effective_validation_rules,
        corrected_cells_history=original_run.corrected_cells_history or [],
    )
    invalid_cells = int(inv_report.get("total_invalid_values", 0))
    invalid_cell_keys = {
        (f.get("row_number"), str(f.get("column_name") or ""))
        for f in inv_report.get("invalid_findings", [])
        if f.get("row_number") is not None and f.get("column_name") is not None
    }

    parent_anomaly_keys = [
        {
            "column_name": f.column_name,
            "observed_value": f.observed_value,
        }
        for f in original_run.findings
        if f.agent_name == "anomaly"
    ]
    anomaly_report = run_anomaly_agent(
        work_df,
        parent_anomaly_keys=parent_anomaly_keys,
        corrected_cells_history=original_run.corrected_cells_history or [],
        invalid_report=inv_report,
    )

    # Index resolved anomalies strictly by (row_number, column_name) while verifying
    # underlying cell value & validation context have not changed.
    verified_entries: List[Dict[str, Any]] = []
    dismissed_entries: List[Dict[str, Any]] = []
    verified_cell_keys: Dict[Tuple[int, str], Dict[str, Any]] = {}
    dismissed_cell_keys: Dict[Tuple[int, str], Dict[str, Any]] = {}

    dropped_orig_rows: set[int] = set()
    for h_entry in (original_run.corrected_cells_history or []):
        if isinstance(h_entry.get("dropped_rows"), list):
            for dr in h_entry["dropped_rows"]:
                try:
                    dropped_orig_rows.add(int(dr))
                except (TypeError, ValueError):
                    pass

    for entry in (original_run.corrected_cells_history or []):
        act = entry.get("action_type")
        if act not in ("anomaly_verified", "anomaly_dismissed"):
            continue
        r_num = entry.get("row_number")
        col_name = str(entry.get("column") or "")
        orig_tok = _normalize_scalar_token(entry.get("original"))
        if r_num is None or not col_name or col_name not in work_df.columns:
            continue
        r_int = int(r_num)
        resolved_r: Optional[int] = None
        if 1 <= r_int <= len(work_df) and _normalize_scalar_token(work_df.iloc[r_int - 1][col_name]) == orig_tok:
            resolved_r = r_int
        elif dropped_orig_rows and r_int not in dropped_orig_rows:
            shifted_r = r_int - sum(1 for d in dropped_orig_rows if d < r_int)
            if 1 <= shifted_r <= len(work_df) and _normalize_scalar_token(work_df.iloc[shifted_r - 1][col_name]) == orig_tok:
                resolved_r = shifted_r
        if resolved_r is None:
            continue
        r_int = resolved_r
        if (r_int, col_name) in invalid_cell_keys:
            continue
        prior_hash = entry.get("rule_context_hash")
        cur_hash = _col_validation_context_hash(effective_validation_rules, col_name)
        if prior_hash and prior_hash != cur_hash:
            continue

        item_payload = {
            "title": (
                f"Verified legitimate extreme in '{col_name}' at row {r_int}"
                if act == "anomaly_verified"
                else f"Dismissed anomaly alert in '{col_name}' at row {r_int}"
            ),
            "column_name": col_name,
            "row_number": r_int,
            "observed_value": entry.get("original"),
            "review_status": "verified_legitimate" if act == "anomaly_verified" else "dismissed",
            "suggestion_id": entry.get("suggestion_id"),
            "finding_id": entry.get("finding_id"),
        }
        if act == "anomaly_verified":
            if (r_int, col_name) not in verified_cell_keys:
                verified_cell_keys[(r_int, col_name)] = item_payload
                verified_entries.append(item_payload)
        else:
            if (r_int, col_name) not in dismissed_cell_keys:
                dismissed_cell_keys[(r_int, col_name)] = item_payload
                dismissed_entries.append(item_payload)

    verified_sigs = {
        ("statistical_anomaly", v["column_name"], _normalize_scalar_token(v["observed_value"]))
        for v in verified_entries
    }
    dismissed_sigs = {
        ("statistical_anomaly", d["column_name"], _normalize_scalar_token(d["observed_value"]))
        for d in dismissed_entries
    }

    # Separate verified_legitimate (confirmed valid -> no unresolved finding and no validity penalty)
    # from dismissed alerts (suppressed from unresolved queue, yet NOT counted as confirmed valid values).
    raw_anom_findings = list(anomaly_report.get("findings") or [])
    raw_anom_items = list(anomaly_report.get("anomalies") or [])

    unresolved_anom_findings: List[Dict[str, Any]] = []
    scoring_anom_findings: List[Dict[str, Any]] = []
    scoring_anom_count = 0

    for f in raw_anom_findings:
        key = (int(f["row_number"]), str(f.get("column_name") or "")) if f.get("row_number") is not None else None
        if key and key in verified_cell_keys:
            continue
        if key and key in dismissed_cell_keys:
            scoring_anom_findings.append(f)
            scoring_anom_count += 1
            continue
        unresolved_anom_findings.append(f)
        scoring_anom_findings.append(f)
        scoring_anom_count += 1

    anomaly_report["findings"] = unresolved_anom_findings
    anomaly_report["anomalies"] = [
        a
        for a in raw_anom_items
        if (int(a["row_number"]), str(a.get("column_name") or "")) not in verified_cell_keys
        and (int(a["row_number"]), str(a.get("column_name") or "")) not in dismissed_cell_keys
    ]
    anomaly_report["anomaly_count"] = len(anomaly_report["anomalies"])

    text_findings, _, text_inconsistent = detect_text_formatting_issues(
        work_df, generate_suggestions=False
    )
    date_findings, _, date_inconsistent = detect_date_formatting_issues(
        work_df, generate_suggestions=False
    )

    cleaned_findings: List[Dict[str, Any]] = []
    cleaned_findings.extend(missing_report.get("findings", []))
    cleaned_findings.extend(duplicate_report.get("findings", []))
    cleaned_findings.extend(inv_report.get("findings", []))
    cleaned_findings.extend(unresolved_anom_findings)
    cleaned_findings.extend(text_findings)
    cleaned_findings.extend(date_findings)

    scoring_anom_report = {**anomaly_report, "anomaly_count": scoring_anom_count, "findings": scoring_anom_findings}
    scored = compute_quality_scores(
        df=work_df,
        missing_report=missing_report,
        duplicate_report=duplicate_report,
        anomaly_report=scoring_anom_report,
        consistency_metrics={
            "inconsistent_cells": text_inconsistent + date_inconsistent,
            "invalid_value_cells": invalid_cells,
        },
        all_findings=cleaned_findings,
    )

    orig_findings_list = [
        {
            "title": f.title,
            "issue_type": f.issue_type,
            "column_name": f.column_name,
            "observed_value": f.observed_value,
            "severity": f.severity,
            "affected_count": f.affected_count,
            "sig": _finding_signature(f.issue_type, f.column_name, f.observed_value),
        }
        for f in original_run.findings
    ]
    cleaned_sigs = {
        _finding_signature(f["issue_type"], f.get("column_name"), f.get("observed_value")): f
        for f in cleaned_findings
    }
    orig_sigs = {item["sig"]: item for item in orig_findings_list}

    issues_resolved = [
        {
            "title": item["title"],
            "issue_type": item["issue_type"],
            "column_name": item["column_name"],
            "severity": item["severity"],
        }
        for item in orig_findings_list
        if item["sig"] not in cleaned_sigs
        and item["sig"] not in verified_sigs
        and item["sig"] not in dismissed_sigs
    ]

    issues_remaining = []
    newly_discovered_issues = []

    for f in cleaned_findings:
        sig = _finding_signature(f["issue_type"], f.get("column_name"), f.get("observed_value"))
        entry = {
            "title": f["title"],
            "issue_type": f["issue_type"],
            "column_name": f.get("column_name"),
            "row_number": f.get("row_number"),
            "observed_value": f.get("observed_value"),
            "severity": f["severity"],
            "affected_count": f.get("affected_count", 1),
        }
        if f.get("issue_type") in {"numerical_anomaly", "statistical_anomaly"}:
            entry["details"] = dict(f.get("details") or {})
            if f.get("score_or_metric") is not None:
                entry["score_or_metric"] = float(f["score_or_metric"])
            if f.get("description"):
                entry["description"] = f["description"]
            if f.get("recommendation"):
                entry["recommendation"] = f["recommendation"]
            if f.get("affected_percentage") is not None:
                entry["affected_percentage"] = float(f["affected_percentage"])
            col_prof = (anomaly_report.get("column_profiles") or {}).get(str(f.get("column_name") or ""))
            if col_prof:
                entry["column_profile"] = dict(col_prof)
            if anomaly_report.get("analyzed_columns"):
                entry["analyzed_columns"] = list(anomaly_report["analyzed_columns"])
            if anomaly_report.get("model_config"):
                entry["model_config"] = dict(anomaly_report["model_config"])
        if sig in orig_sigs:
            issues_remaining.append(entry)
        else:
            newly_discovered_issues.append(entry)

    before_qs = original_run.quality_score
    before_score = (
        {
            "overall_score": before_qs.overall_score,
            "completeness_score": before_qs.completeness_score,
            "uniqueness_score": before_qs.uniqueness_score,
            "validity_score": before_qs.validity_score,
            "consistency_score": before_qs.consistency_score,
        }
        if before_qs
        else None
    )

    updated_score = scored["quality_score"]
    actual_applied_entries = [
        e
        for e in (original_run.corrected_cells_history or [])
        if e.get("action_type") not in ("anomaly_verified", "anomaly_dismissed")
    ]

    duplicate_validation = _summarize_cleaned_duplicates(
        duplicate_report=duplicate_report,
        original_findings=list(original_run.findings or []),
        corrected_history=list(original_run.corrected_cells_history or []),
    )

    return {
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset_version,
        "corrections_approved": corrections_approved_count,
        "corrections_applied": corrections_applied_count,
        "actual_mutations_count": len(actual_applied_entries),
        "before_score": before_score,
        "updated_score": {
            "overall_score": updated_score["overall_score"],
            "completeness_score": updated_score["completeness_score"],
            "uniqueness_score": updated_score["uniqueness_score"],
            "validity_score": updated_score["validity_score"],
            "consistency_score": updated_score["consistency_score"],
            "severity_breakdown": updated_score.get("severity_breakdown", {}),
            "formula_notes": updated_score.get("formula_notes", ""),
        },
        "issues_resolved_count": len(issues_resolved),
        "issues_remaining_count": len(issues_remaining),
        "confirmed_issues_remaining_count": len(issues_remaining),
        "verified_legitimate_count": len(verified_entries),
        "dismissed_alerts_count": len(dismissed_entries),
        "newly_discovered_count": len(newly_discovered_issues),
        "issues_resolved": issues_resolved,
        "issues_remaining": issues_remaining,
        "verified_legitimate": verified_entries,
        "dismissed_alerts": dismissed_entries,
        "newly_discovered_issues": newly_discovered_issues,
        "duplicate_validation": duplicate_validation,
        "auto_correction_cycle_triggered": False,
        "validation_summary": (
            f"Validated {dataset_version}: {len(issues_resolved)} issue(s) resolved, "
            f"{len(issues_remaining)} confirmed remaining, "
            f"{len(verified_entries)} verified legitimate, {len(dismissed_entries)} dismissed alert(s), "
            f"{len(newly_discovered_issues)} newly discovered observation(s). "
            f"Updated Quality Score: {updated_score['overall_score']}/100."
        ),
    }
