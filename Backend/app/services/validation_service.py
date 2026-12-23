from datetime import datetime, timezone
from typing import Any, Dict, List

import pandas as pd

from app.agents.anomaly_agent import run_anomaly_agent
from app.agents.data_correction_agent import (
    detect_date_formatting_issues,
    detect_negative_rule_violations,
    detect_text_formatting_issues,
)
from app.agents.duplicate_agent import run_duplicate_agent
from app.agents.invalid_value_agent import run_invalid_value_agent
from app.agents.missing_value_agent import run_missing_value_agent
from app.agents.quality_scorer import compute_quality_scores


def _finding_signature(issue_type: str, column_name: Any, observed_value: Any) -> tuple:
    """Create a stable comparison signature across original and cleaned datasets."""
    if issue_type in {"numerical_anomaly", "statistical_anomaly"}:
        return ("statistical_anomaly", column_name or "", str(observed_value or ""))
    return (issue_type, column_name or "", "")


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
    calculates updated quality scores, and reports resolved, remaining, and newly discovered issues.
    Never triggers another correction cycle or generates new CorrectionSuggestion rows.
    """
    work_df = df_clean.reset_index(drop=True)

    missing_report = run_missing_value_agent(work_df)
    duplicate_report = run_duplicate_agent(work_df)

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
    )
    resolved_anom_pairs = {
        (str(entry.get("column") or ""), str(entry.get("original") or ""))
        for entry in (original_run.corrected_cells_history or [])
        if entry.get("action_type") in ("anomaly_verified", "anomaly_dismissed")
    }
    if resolved_anom_pairs and anomaly_report.get("findings"):
        anomaly_report["findings"] = [
            f
            for f in anomaly_report["findings"]
            if (str(f.get("column_name") or ""), str(f.get("observed_value") or ""))
            not in resolved_anom_pairs
        ]
        anomaly_report["anomalies"] = [
            a
            for a in anomaly_report.get("anomalies", [])
            if (str(a.get("column_name") or ""), str(a.get("suspicious_value") or ""))
            not in resolved_anom_pairs
        ]
        anomaly_report["anomaly_count"] = len(anomaly_report["anomalies"])

    text_findings, _, text_inconsistent = detect_text_formatting_issues(
        work_df, generate_suggestions=False
    )
    date_findings, _, date_inconsistent = detect_date_formatting_issues(
        work_df, generate_suggestions=False
    )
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

    cleaned_findings: List[Dict[str, Any]] = []
    cleaned_findings.extend(missing_report.get("findings", []))
    cleaned_findings.extend(duplicate_report.get("findings", []))
    cleaned_findings.extend(inv_report.get("findings", []))
    cleaned_findings.extend(anomaly_report.get("findings", []))
    cleaned_findings.extend(text_findings)
    cleaned_findings.extend(date_findings)

    scored = compute_quality_scores(
        df=work_df,
        missing_report=missing_report,
        duplicate_report=duplicate_report,
        anomaly_report=anomaly_report,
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

    return {
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset_version,
        "corrections_approved": corrections_approved_count,
        "corrections_applied": corrections_applied_count,
        "before_score": before_score,
        "updated_score": {
            "overall_score": updated_score["overall_score"],
            "completeness_score": updated_score["completeness_score"],
            "uniqueness_score": updated_score["uniqueness_score"],
            "validity_score": updated_score["validity_score"],
            "consistency_score": updated_score["consistency_score"],
        },
        "issues_resolved_count": len(issues_resolved),
        "issues_remaining_count": len(issues_remaining),
        "newly_discovered_count": len(newly_discovered_issues),
        "issues_resolved": issues_resolved,
        "issues_remaining": issues_remaining,
        "newly_discovered_issues": newly_discovered_issues,
        "auto_correction_cycle_triggered": False,
        "validation_summary": (
            f"Validated {dataset_version}: {len(issues_resolved)} issue(s) resolved, "
            f"{len(issues_remaining)} remaining, {len(newly_discovered_issues)} newly discovered observation(s). "
            f"Updated Quality Score: {updated_score['overall_score']}/100."
        ),
    }
