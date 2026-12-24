import io
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.agents.anomaly_agent import run_anomaly_agent
from app.agents.column_classifier import classify_all_columns, compute_strategy_outcome
from app.agents.correction_evidence import (
    build_anomaly_evidence,
    build_intelligent_duplicate_evidence,
    build_intelligent_missing_evidence,
)
from app.agents.data_correction_agent import build_invalid_value_suggestions
from app.agents.duplicate_agent import (
    ACTION_LABELS,
    _inspect_group_conflicts_and_merge,
    _is_empty_val,
    run_duplicate_agent,
)
from app.agents.invalid_value_advisor import generate_invalid_value_edit_suggestions
from app.agents.invalid_value_agent import run_invalid_value_agent
from app.agents.rule_suggestion_engine import (
    compile_approved_validation_rules,
    generate_rule_suggestions,
    profile_dataset_columns,
)
from app.agents.supervisor_agent import run_analysis_workflow
from app.models.analysis import (
    AgentFinding,
    AnalysisRun,
    CleanedDatasetExport,
    CorrectionDecision,
    CorrectionSuggestion,
    DataQualityScore,
    DatasetValidationRule,
)
from app.models.dataset import Dataset
from app.models.user import User
from app.services.file_service import (
    delete_cleaned_file,
    resolve_safe_cleaned_path,
    resolve_safe_file_path,
    save_cleaned_file,
)
from app.services.validation_service import validate_cleaned_dataset
from app.utils.validators import DatasetValidationError, decode_csv_text


@dataclass
class _FindingSnapshot:
    agent_name: str
    column_name: Optional[str]
    observed_value: Optional[str]
    title: str
    issue_type: str
    severity: str
    affected_count: int


@dataclass
class _ScoreSnapshot:
    overall_score: float
    completeness_score: float
    uniqueness_score: float
    validity_score: float
    consistency_score: float


@dataclass
class _RunSnapshot:
    id: int
    source_export_id: Optional[int]
    corrected_cells_history: List[Dict[str, Any]]
    summary_report: Dict[str, Any]
    findings: List[_FindingSnapshot]
    quality_score: Optional[_ScoreSnapshot]


@dataclass
class _SuggestionSnapshot:
    id: int
    issue_category: str
    target_column: Optional[str]
    row_number: Optional[int]
    action_type: str
    original_value: Optional[str]
    proposed_value: Optional[str]
    evidence: Dict[str, Any]


ACTIONABLE_SUGGESTION_STATUSES = frozenset({"pending", "correction_proposed", "approved"})
RESOLVED_SUGGESTION_STATUSES = frozenset({"applied", "dismissed", "rejected", "verified", "resolved"})
SUGGESTION_CATEGORIES = (
    "duplicate",
    "missing_value",
    "confirmed_rule_violation",
    "formatting_inconsistency",
    "statistical_anomaly",
)


def is_actionable_suggestion_status(status_val: Optional[str]) -> bool:
    """Return True if a CorrectionSuggestion status still requires user decision or application."""
    normalized = (status_val or "").strip().lower()
    if not normalized or normalized in RESOLVED_SUGGESTION_STATUSES:
        return False
    return normalized in ACTIONABLE_SUGGESTION_STATUSES


def _empty_category_counts() -> Dict[str, int]:
    return {
        "total": 0,
        "actionable": 0,
        "pending": 0,
        "correction_proposed": 0,
        "approved": 0,
        "applied": 0,
        "rejected": 0,
        "dismissed": 0,
        "verified": 0,
    }


def compute_suggestion_counts(suggestions: Sequence[Any]) -> Dict[str, Dict[str, int]]:
    """
    Compute persisted total, actionable, and per-status counts overall ('all') and per category.
    Applied, dismissed, rejected, and verified/resolved suggestions are excluded from 'actionable'.
    """
    buckets: Dict[str, Dict[str, int]] = {"all": _empty_category_counts()}
    for cat in SUGGESTION_CATEGORIES:
        buckets[cat] = _empty_category_counts()

    for sugg in suggestions:
        cat = getattr(sugg, "issue_category", None)
        if cat is None and isinstance(sugg, dict):
            cat = sugg.get("issue_category")
        status_val = getattr(sugg, "status", None)
        if status_val is None and isinstance(sugg, dict):
            status_val = sugg.get("status")

        norm_status = str(status_val or "").strip().lower()
        is_actionable = is_actionable_suggestion_status(norm_status)

        targets = [buckets["all"]]
        if cat:
            if cat not in buckets:
                buckets[cat] = _empty_category_counts()
            targets.append(buckets[cat])

        for bucket in targets:
            bucket["total"] += 1
            if is_actionable:
                bucket["actionable"] += 1
            if norm_status in bucket:
                bucket[norm_status] += 1

    return buckets


def _make_session_factory(db: Session) -> Callable[[], Session]:
    """Create a sessionmaker bound to the active engine (works in prod & pytest overrides)."""
    bind = db.get_bind()
    if hasattr(bind, "engine") and not isinstance(bind, Engine):
        bind = bind.engine
    return sessionmaker(autocommit=False, autoflush=False, bind=bind)


def read_full_dataset_from_disk(file_path: Path, file_type: str) -> pd.DataFrame:
    """Read the full immutable uploaded or cleaned CSV/XLSX file into a Pandas DataFrame."""
    if not file_path.is_file():
        raise DatasetValidationError(
            "Dataset file could not be located on server.", status_code=404
        )

    if file_type == "csv":
        with file_path.open("rb") as f:
            raw_sample = f.read(65536)
        _, encoding = decode_csv_text(raw_sample)
        df = pd.read_csv(file_path, encoding=encoding, on_bad_lines="error")
    elif file_type in {"xlsx", "xls"}:
        engine = "xlrd" if file_type == "xls" else "openpyxl"
        df = pd.read_excel(file_path, engine=engine)
        trailing_unnamed = []
        for col in reversed(list(df.columns)):
            if str(col).startswith("Unnamed:") and df[col].isna().all():
                trailing_unnamed.append(col)
            else:
                break
        if trailing_unnamed:
            df = df.drop(columns=trailing_unnamed)
    else:
        raise DatasetValidationError("Unsupported dataset format.")

    return df


def execute_analysis_run(
    run_id: int,
    session_factory: Callable[[], Session],
    duplicate_columns: Optional[List[str]] = None,
    composite_key_columns: Optional[List[str]] = None,
    similarity_threshold: float = 0.85,
    anomaly_thresholds: Optional[Dict[str, Any]] = None,
    validation_rules: Optional[Dict[str, Any]] = None,
) -> None:
    """Execute the LangGraph Supervisor workflow and persist all Phase 2 results without holding DB connections."""
    try:
        # Phase 1: Short-lived session to fetch run metadata, rules, and mark run as running
        with session_factory() as db:
            run = db.query(AnalysisRun).filter(AnalysisRun.id == run_id).first()
            if run is None:
                return
            dataset = db.query(Dataset).filter(Dataset.id == run.dataset_id).first()
            if dataset is None:
                run.status = "failed"
                run.error_message = "Associated dataset not found."
                run.completed_at = datetime.now(timezone.utc)
                db.commit()
                return

            run.status = "running"
            run.current_stage = "loading_dataset"
            db.commit()

            dataset_id = dataset.id
            dataset_file_type = dataset.file_type
            target_filename = dataset.filename
            if run.source_export_id:
                export_rec = (
                    db.query(CleanedDatasetExport)
                    .filter(CleanedDatasetExport.id == run.source_export_id)
                    .first()
                )
                if export_rec is None:
                    run.status = "failed"
                    run.error_message = "Cleaned dataset export not found for re-analysis."
                    run.completed_at = datetime.now(timezone.utc)
                    db.commit()
                    return
                file_path = resolve_safe_cleaned_path(export_rec.stored_filename)
                target_filename = export_rec.filename
            else:
                file_path = resolve_safe_file_path(dataset.stored_filename)

            approved_db_rules = (
                db.query(DatasetValidationRule)
                .filter(
                    DatasetValidationRule.dataset_id == dataset_id,
                    DatasetValidationRule.status == "approved",
                )
                .all()
            )
            compiled_db_rules = compile_approved_validation_rules(approved_db_rules)
            effective_validation_rules = _merge_validation_rules(compiled_db_rules, validation_rules)

            parent_anomaly_keys: List[Dict[str, Any]] = []
            if run.parent_run_id:
                parent_findings = (
                    db.query(AgentFinding)
                    .filter(
                        AgentFinding.analysis_run_id == run.parent_run_id,
                        AgentFinding.agent_name == "anomaly",
                    )
                    .all()
                )
                parent_anomaly_keys = [
                    {
                        "column_name": f.column_name,
                        "observed_value": f.observed_value,
                    }
                    for f in parent_findings
                ]

            dataset_version = run.dataset_version
            run_mode = run.run_mode
            corrected_cells_history = list(run.corrected_cells_history or [])

        # Phase 2: Disk I/O and CPU-intensive LangGraph execution with NO open DB session
        df = read_full_dataset_from_disk(file_path, dataset_file_type)

        def progress_callback(stage: str, agent_states: Dict[str, Any]) -> None:
            try:
                with session_factory() as prog_db:
                    prog_db.query(AnalysisRun).filter(AnalysisRun.id == run_id).update(
                        {
                            AnalysisRun.current_stage: stage,
                            AnalysisRun.agent_states: agent_states,
                        },
                        synchronize_session=False,
                    )
                    prog_db.commit()
            except Exception:
                pass

        result = run_analysis_workflow(
            df=df,
            run_id=run_id,
            dataset_id=dataset_id,
            filename=target_filename,
            file_type=dataset_file_type,
            duplicate_columns=duplicate_columns,
            composite_key_columns=composite_key_columns,
            similarity_threshold=similarity_threshold,
            anomaly_thresholds=anomaly_thresholds,
            validation_rules=effective_validation_rules,
            dataset_version=dataset_version,
            run_mode=run_mode,
            corrected_cells_history=corrected_cells_history,
            parent_anomaly_keys=parent_anomaly_keys,
            progress_callback=progress_callback,
        )

        # Phase 3: Short-lived session to persist findings, scores, and suggestions
        with session_factory() as db:
            run = db.query(AnalysisRun).filter(AnalysisRun.id == run_id).first()
            if run is None:
                return

            for item in result.get("findings", []):
                db.add(
                    AgentFinding(
                        analysis_run_id=run.id,
                        agent_name=item["agent_name"],
                        issue_type=item["issue_type"],
                        severity=item["severity"],
                        column_name=item.get("column_name"),
                        row_number=item.get("row_number"),
                        affected_count=int(item.get("affected_count", 1)),
                        affected_percentage=item.get("affected_percentage"),
                        observed_value=item.get("observed_value"),
                        score_or_metric=item.get("score_or_metric"),
                        title=item["title"],
                        description=item["description"],
                        recommendation=item["recommendation"],
                        details=item.get("details", {}),
                    )
                )

            qs = result.get("quality_score", {})
            if qs:
                db.add(
                    DataQualityScore(
                        analysis_run_id=run.id,
                        overall_score=float(qs["overall_score"]),
                        completeness_score=float(qs["completeness_score"]),
                        uniqueness_score=float(qs["uniqueness_score"]),
                        validity_score=float(qs["validity_score"]),
                        consistency_score=float(qs["consistency_score"]),
                        severity_breakdown=qs.get("severity_breakdown", {}),
                        formula_notes=qs.get("formula_notes", ""),
                    )
                )

            prior_anom_resolutions_by_row: Dict[tuple, str] = {}
            prior_anom_resolutions_by_val: Dict[tuple, str] = {}
            for entry in corrected_cells_history:
                act = entry.get("action_type")
                if act in ("anomaly_verified", "anomaly_dismissed"):
                    res_status = "verified" if act == "anomaly_verified" else "dismissed"
                    col_k = str(entry.get("column") or "")
                    orig_k = str(entry.get("original") or "")
                    row_k = entry.get("row_number")
                    if row_k is not None:
                        prior_anom_resolutions_by_row[(int(row_k), col_k, orig_k)] = res_status
                    prior_anom_resolutions_by_val[(col_k, orig_k)] = res_status

            preserved_anom_keys = set()

            for sugg in result.get("correction_suggestions", []):
                s_status = "pending"
                s_action_type = sugg["action_type"]
                s_proposed = sugg.get("proposed_value")
                s_strategy = sugg["strategy"]
                s_explanation = sugg["explanation"]
                s_evidence = dict(sugg.get("evidence", {}))

                if sugg["issue_category"] == "statistical_anomaly":
                    col_k = str(sugg.get("target_column") or "")
                    orig_k = str(sugg.get("original_value") or "")
                    row_k = sugg.get("row_number")
                    matched_res = (
                        prior_anom_resolutions_by_row.get((int(row_k), col_k, orig_k))
                        if row_k is not None
                        else None
                    ) or prior_anom_resolutions_by_val.get((col_k, orig_k))
                    if matched_res in ("verified", "dismissed"):
                        s_status = matched_res
                        s_action_type = "manual_review"
                        s_proposed = (
                            "Verified legitimate (keep original)"
                            if matched_res == "verified"
                            else "Dismissed (false positive)"
                        )
                        s_strategy = (
                            "Previously verified legitimate extreme (preserved)"
                            if matched_res == "verified"
                            else "Previously dismissed alert (retained status)"
                        )
                        s_evidence["requires_manual_review"] = False
                        s_evidence["rule_applied"] = (
                            "Verified legitimate value retained across re-evaluation"
                            if matched_res == "verified"
                            else "Dismissed false positive retained across re-evaluation"
                        )
                        s_explanation = f"{s_explanation} [Retained prior decision: {matched_res}]"
                        preserved_anom_keys.add((row_k, col_k))

                db.add(
                    CorrectionSuggestion(
                        analysis_run_id=run.id,
                        dataset_id=dataset_id,
                        agent_source=sugg.get("agent_source", "data_correction"),
                        issue_category=sugg["issue_category"],
                        severity=sugg["severity"],
                        target_column=sugg.get("target_column"),
                        row_number=sugg.get("row_number"),
                        action_type=s_action_type,
                        original_value=sugg.get("original_value"),
                        proposed_value=s_proposed,
                        strategy=s_strategy,
                        explanation=s_explanation,
                        ai_generated=bool(sugg.get("ai_generated", False)),
                        explanation_source=sugg.get("explanation_source", "Python Rules"),
                        evidence=s_evidence,
                        status=s_status,
                    )
                )

            unified_report = result.get("unified_report", {})
            if preserved_anom_keys and isinstance(unified_report.get("newly_discovered_anomalies"), list):
                unified_report["newly_discovered_anomalies"] = [
                    a
                    for a in unified_report["newly_discovered_anomalies"]
                    if (a.get("row_number"), a.get("column_name")) not in preserved_anom_keys
                ]
            run.status = "completed"
            run.current_stage = "completed"
            run.agent_states = result.get("agent_states", run.agent_states)
            run.summary_report = unified_report
            run.total_issues = int(unified_report.get("total_issues", 0))
            run.affected_rows = int(unified_report.get("affected_rows", 0))
            run.completed_at = datetime.now(timezone.utc)
            db.commit()
    except Exception as exc:
        try:
            with session_factory() as err_db:
                try:
                    run = err_db.query(AnalysisRun).filter(AnalysisRun.id == run_id).first()
                    if run is not None:
                        run.status = "failed"
                        run.current_stage = "failed"
                        run.error_message = str(exc)
                        run.completed_at = datetime.now(timezone.utc)
                        err_db.commit()
                except Exception:
                    err_db.rollback()
        except Exception:
            pass


def _coerce_value_for_column(series: pd.Series, raw_value: Optional[str]) -> Any:
    if raw_value is None:
        return None
    if pd.api.types.is_integer_dtype(series):
        try:
            num = float(raw_value)
            if num.is_integer():
                return int(num)
            return num
        except ValueError:
            return raw_value
    if pd.api.types.is_float_dtype(series):
        try:
            return float(raw_value)
        except ValueError:
            return raw_value
    return raw_value


def _apply_suggestions_core(
    run: AnalysisRun,
    dataset: Dataset,
    target_suggestions: List[CorrectionSuggestion],
    current_user: User,
    db: Session,
    decision_label_on_apply: Optional[str] = None,
) -> tuple[CleanedDatasetExport, List[CorrectionSuggestion]]:
    """
    Shared 3-phase engine to apply approved CorrectionSuggestion records onto
    a separate cleaned dataset export without holding DB connections during Pandas work:
      1. Fetch required DB records into plain snapshots, then release/close `db`.
      2. Run Pandas transformations, Post-Correction Validation, and file export off-DB.
      3. Reopen a short-lived session to persist export, status updates, and audit logs.
    """
    # --- Phase 1: Fetch required DB state & release connection before CPU/Pandas work ---
    run_id = run.id
    dataset_id = dataset.id
    dataset_filename = dataset.filename
    dataset_stored_filename = dataset.stored_filename
    dataset_file_type = dataset.file_type
    user_id = current_user.id
    source_export_id = run.source_export_id
    history_entries: List[Dict[str, Any]] = list(run.corrected_cells_history or [])
    summary_report: Dict[str, Any] = dict(run.summary_report or {})

    if source_export_id:
        prior_export = (
            db.query(CleanedDatasetExport)
            .filter(CleanedDatasetExport.id == source_export_id)
            .first()
        )
        base_source_path = (
            resolve_safe_cleaned_path(prior_export.stored_filename)
            if prior_export
            else resolve_safe_file_path(dataset_stored_filename)
        )
    else:
        base_source_path = resolve_safe_file_path(dataset_stored_filename)

    latest_run_export = (
        db.query(CleanedDatasetExport)
        .filter(CleanedDatasetExport.analysis_run_id == run_id)
        .order_by(CleanedDatasetExport.id.desc())
        .first()
    )
    latest_export_stored = latest_run_export.stored_filename if latest_run_export else None
    latest_export_rows = latest_run_export.total_rows if latest_run_export else None

    existing_export_count = (
        db.query(CleanedDatasetExport)
        .filter(CleanedDatasetExport.dataset_id == dataset_id)
        .count()
    )

    approved_db_rules = (
        db.query(DatasetValidationRule)
        .filter(
            DatasetValidationRule.dataset_id == dataset_id,
            DatasetValidationRule.status == "approved",
        )
        .all()
    )
    compiled_db_rules = compile_approved_validation_rules(approved_db_rules)

    orig_findings_rows = (
        db.query(AgentFinding)
        .filter(AgentFinding.analysis_run_id == run_id)
        .order_by(AgentFinding.id.asc())
        .all()
    )
    orig_score_row = (
        db.query(DataQualityScore)
        .filter(DataQualityScore.analysis_run_id == run_id)
        .first()
    )

    run_snapshot = _RunSnapshot(
        id=run_id,
        source_export_id=source_export_id,
        corrected_cells_history=list(history_entries),
        summary_report=summary_report,
        findings=[
            _FindingSnapshot(
                agent_name=f.agent_name,
                column_name=f.column_name,
                observed_value=f.observed_value,
                title=f.title,
                issue_type=f.issue_type,
                severity=f.severity,
                affected_count=int(f.affected_count),
            )
            for f in orig_findings_rows
        ],
        quality_score=(
            _ScoreSnapshot(
                overall_score=float(orig_score_row.overall_score),
                completeness_score=float(orig_score_row.completeness_score),
                uniqueness_score=float(orig_score_row.uniqueness_score),
                validity_score=float(orig_score_row.validity_score),
                consistency_score=float(orig_score_row.consistency_score),
            )
            if orig_score_row is not None
            else None
        ),
    )

    sugg_snapshots = [
        _SuggestionSnapshot(
            id=s.id,
            issue_category=s.issue_category,
            target_column=s.target_column,
            row_number=s.row_number,
            action_type=s.action_type,
            original_value=s.original_value,
            proposed_value=s.proposed_value,
            evidence=dict(s.evidence or {}),
        )
        for s in target_suggestions
    ]
    target_ids = [s.id for s in sugg_snapshots]

    session_factory = _make_session_factory(db)
    # Release DB connection back to pool before expensive Pandas & validation work
    db.rollback()
    db.close()

    # --- Phase 2: Pure Pandas processing, validation & export (NO DB connection held) ---
    base_df = read_full_dataset_from_disk(base_source_path, dataset_file_type).reset_index(drop=True)

    if (
        latest_export_stored is not None
        and latest_export_rows == len(base_df)
        and resolve_safe_cleaned_path(latest_export_stored).is_file()
    ):
        df_clean = read_full_dataset_from_disk(
            resolve_safe_cleaned_path(latest_export_stored),
            dataset_file_type,
        ).copy().reset_index(drop=True)
    else:
        df_clean = base_df.copy()

    rows_to_drop = set()
    applied_count = 0

    for sugg in sugg_snapshots:
        ev = sugg.evidence or {}
        if sugg.action_type in ("manual_review", "preserve_missing", "keep_all", "mark_not_duplicate"):
            applied_count += 1
            history_entries.append(
                {
                    "suggestion_id": sugg.id,
                    "group_id": ev.get("group_id"),
                    "row_number": sugg.row_number,
                    "column": sugg.target_column,
                    "action_type": sugg.action_type,
                    "original": sugg.original_value,
                    "applied": sugg.original_value,
                }
            )
        elif sugg.action_type == "keep_one_remove_duplicates":
            group_rows = ev.get("row_numbers") or ([sugg.row_number] if sugg.row_number else [])
            primary_row = ev.get("primary_row") or (group_rows[0] if group_rows else None)
            dropped_in_group = []
            for r_num in group_rows:
                if r_num != primary_row:
                    idx = r_num - 1
                    if 0 <= idx < len(df_clean):
                        rows_to_drop.add(idx)
                        dropped_in_group.append(r_num)
            applied_count += 1
            history_entries.append(
                {
                    "suggestion_id": sugg.id,
                    "group_id": ev.get("group_id"),
                    "row_number": primary_row,
                    "column": None,
                    "action_type": "keep_one_remove_duplicates",
                    "original": sugg.original_value,
                    "applied": f"Kept Row {primary_row}; dropped {dropped_in_group}",
                }
            )
        elif sugg.action_type == "merge_records":
            conflicting = ev.get("conflicting_columns") or []
            if conflicting:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"Cannot auto-merge duplicate group '{ev.get('group_id')}' because conflicting "
                        f"non-empty values exist in: {', '.join(conflicting)}."
                    ),
                )
            group_rows = ev.get("row_numbers") or []
            primary_row = ev.get("primary_row") or (group_rows[0] if group_rows else None)
            merged_preview = ev.get("merged_preview") or {}
            if primary_row and 0 <= (primary_row - 1) < len(df_clean):
                p_idx = primary_row - 1
                for col, m_val in merged_preview.items():
                    if col in df_clean.columns and m_val is not None and _is_empty_val(df_clean.at[p_idx, col]):
                        coerced = _coerce_value_for_column(df_clean[col], str(m_val))
                        if pd.api.types.is_integer_dtype(df_clean[col]) and isinstance(coerced, float):
                            df_clean[col] = df_clean[col].astype(float)
                        elif isinstance(coerced, str) and pd.api.types.is_numeric_dtype(df_clean[col]):
                            df_clean[col] = df_clean[col].astype(object)
                        df_clean.at[p_idx, col] = coerced
                for r_num in group_rows:
                    if r_num != primary_row:
                        idx = r_num - 1
                        if 0 <= idx < len(df_clean):
                            rows_to_drop.add(idx)
            applied_count += 1
            history_entries.append(
                {
                    "suggestion_id": sugg.id,
                    "group_id": ev.get("group_id"),
                    "row_number": primary_row,
                    "column": None,
                    "action_type": "merge_records",
                    "original": sugg.original_value,
                    "applied": f"Merged into Row {primary_row}",
                }
            )
        elif sugg.action_type == "remove_record" and sugg.row_number:
            idx = sugg.row_number - 1
            if 0 <= idx < len(df_clean):
                rows_to_drop.add(idx)
                applied_count += 1
                history_entries.append(
                    {
                        "suggestion_id": sugg.id,
                        "row_number": sugg.row_number,
                        "column": sugg.target_column,
                        "action_type": "remove_record",
                        "original": sugg.original_value,
                        "applied": "[removed record]",
                    }
                )
        elif sugg.action_type == "set_missing" and sugg.target_column and sugg.target_column in df_clean.columns and sugg.row_number:
            idx = sugg.row_number - 1
            if 0 <= idx < len(df_clean):
                df_clean.at[idx, sugg.target_column] = pd.NA
                applied_count += 1
                history_entries.append(
                    {
                        "suggestion_id": sugg.id,
                        "row_number": sugg.row_number,
                        "column": sugg.target_column,
                        "action_type": "set_missing",
                        "original": sugg.original_value,
                        "applied": "[null]",
                    }
                )
        elif sugg.action_type == "drop_duplicate_row" and sugg.row_number:
            idx = sugg.row_number - 1
            if 0 <= idx < len(df_clean):
                rows_to_drop.add(idx)
                applied_count += 1
                history_entries.append(
                    {
                        "suggestion_id": sugg.id,
                        "row_number": sugg.row_number,
                        "column": None,
                        "action_type": "drop_duplicate_row",
                        "original": sugg.original_value,
                        "applied": "[dropped]",
                    }
                )
        elif sugg.target_column and sugg.target_column in df_clean.columns and sugg.row_number:
            idx = sugg.row_number - 1
            if 0 <= idx < len(df_clean):
                coerced = _coerce_value_for_column(df_clean[sugg.target_column], sugg.proposed_value)
                if pd.api.types.is_integer_dtype(df_clean[sugg.target_column]) and isinstance(coerced, float):
                    df_clean[sugg.target_column] = df_clean[sugg.target_column].astype(float)
                elif not pd.api.types.is_numeric_dtype(df_clean[sugg.target_column]) or isinstance(coerced, str):
                    if isinstance(coerced, str) and pd.api.types.is_numeric_dtype(df_clean[sugg.target_column]):
                        df_clean[sugg.target_column] = df_clean[sugg.target_column].astype(object)
                df_clean.at[idx, sugg.target_column] = coerced
                applied_count += 1
                history_entries.append(
                    {
                        "suggestion_id": sugg.id,
                        "issue_category": sugg.issue_category,
                        "row_number": sugg.row_number,
                        "column": sugg.target_column,
                        "action_type": sugg.action_type,
                        "original": sugg.original_value,
                        "applied": sugg.proposed_value,
                    }
                )

    if rows_to_drop:
        df_clean = df_clean.drop(index=sorted(rows_to_drop)).reset_index(drop=True)
        sorted_dropped = sorted(rows_to_drop)
        adjusted_history: List[Dict[str, Any]] = []
        for entry in history_entries:
            if entry.get("action_type") == "drop_duplicate_row":
                continue
            r_num = entry.get("row_number")
            if isinstance(r_num, int):
                orig_idx = r_num - 1
                if orig_idx in rows_to_drop:
                    continue
                shift = sum(1 for d_idx in sorted_dropped if d_idx < orig_idx)
                adjusted_history.append({**entry, "row_number": r_num - shift})
            else:
                adjusted_history.append(entry)
        history_entries = adjusted_history

    version_num = existing_export_count + 2
    dataset_version_label = f"v{version_num} (Cleaned)"
    effective_val_rules = _merge_validation_rules(
        summary_report.get("invalid_overview", {}).get("rule_config_used") or {},
        compiled_db_rules,
    )

    validation_report = validate_cleaned_dataset(
        df_clean=df_clean,
        original_run=run_snapshot,
        dataset_version=dataset_version_label,
        corrections_approved_count=len(sugg_snapshots),
        corrections_applied_count=applied_count,
        validation_rules_override=effective_val_rules,
    )

    if dataset_file_type == "csv":
        buf = io.StringIO()
        df_clean.to_csv(buf, index=False)
        cleaned_bytes = buf.getvalue().encode("utf-8")
        cleaned_ext = "csv"
    else:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df_clean.to_excel(writer, index=False)
        cleaned_bytes = buf.getvalue()
        cleaned_ext = "xlsx"

    stored_filename, _ = save_cleaned_file(cleaned_bytes, cleaned_ext)
    clean_display_name = f"cleaned_v{version_num}_{dataset_filename}"

    # --- Phase 3: Reopen a short-lived session for transactional DB persistence ---
    write_db = session_factory()
    try:
        db_run = write_db.query(AnalysisRun).filter(AnalysisRun.id == run_id).first()
        if db_run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Analysis run not found.",
            )

        fresh_suggs = (
            write_db.query(CorrectionSuggestion)
            .filter(
                CorrectionSuggestion.id.in_(target_ids),
                CorrectionSuggestion.analysis_run_id == run_id,
                CorrectionSuggestion.status == "approved",
            )
            .order_by(CorrectionSuggestion.id.asc())
            .all()
        )
        if len(fresh_suggs) != len(target_ids):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="One or more corrections were already applied or modified.",
            )

        export_record = CleanedDatasetExport(
            analysis_run_id=run_id,
            dataset_id=dataset_id,
            user_id=user_id,
            filename=clean_display_name[:255],
            stored_filename=stored_filename,
            file_type=dataset_file_type,
            file_size=len(cleaned_bytes),
            total_rows=int(df_clean.shape[0]),
            total_columns=int(df_clean.shape[1]),
            applied_corrections_count=applied_count,
            validation_report=validation_report,
        )
        write_db.add(export_record)

        db_run.corrected_cells_history = history_entries
        for sugg in fresh_suggs:
            sugg.status = "applied"
            if decision_label_on_apply:
                write_db.add(
                    CorrectionDecision(
                        suggestion_id=sugg.id,
                        analysis_run_id=run_id,
                        user_id=user_id,
                        decision=decision_label_on_apply,
                        notes=f"Applied to {clean_display_name[:120]}",
                    )
                )

        write_db.commit()
        write_db.refresh(export_record)
        for sugg in fresh_suggs:
            write_db.refresh(sugg)
            write_db.expunge(sugg)
        write_db.expunge(export_record)
        return export_record, fresh_suggs
    except Exception:
        write_db.rollback()
        delete_cleaned_file(stored_filename)
        raise
    finally:
        write_db.close()


def _apply_suggestions_to_cleaned_export(
    run: AnalysisRun,
    dataset: Dataset,
    target_suggestions: List[CorrectionSuggestion],
    current_user: User,
    db: Session,
    decision_label_on_apply: Optional[str] = None,
) -> CleanedDatasetExport:
    """
    Shared engine to apply a list of approved CorrectionSuggestion records onto
    a separate cleaned dataset export, record correction history, run post-correction
    validation, and leave the original uploaded file immutable.
    """
    export_record, _ = _apply_suggestions_core(
        run=run,
        dataset=dataset,
        target_suggestions=target_suggestions,
        current_user=current_user,
        db=db,
        decision_label_on_apply=decision_label_on_apply,
    )
    return export_record


def apply_approved_corrections(
    run: AnalysisRun,
    dataset: Dataset,
    current_user: User,
    db: Session,
) -> CleanedDatasetExport:
    """
    Apply ONLY user-approved corrections onto a separate cleaned copy of the dataset,
    then run deterministic Post-Correction Validation without triggering a new correction cycle.
    Original uploaded files remain completely immutable.
    """
    approved_suggestions = (
        db.query(CorrectionSuggestion)
        .filter(
            CorrectionSuggestion.analysis_run_id == run.id,
            CorrectionSuggestion.status == "approved",
        )
        .order_by(CorrectionSuggestion.id.asc())
        .all()
    )

    if not approved_suggestions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No approved correction suggestions available to apply. Approve at least one suggestion first.",
        )

    export_record, _ = _apply_suggestions_core(
        run=run,
        dataset=dataset,
        target_suggestions=approved_suggestions,
        current_user=current_user,
        db=db,
    )
    return export_record


def record_decision(
    suggestion: CorrectionSuggestion,
    current_user: User,
    decision: str,
    notes: Optional[str],
    db: Session,
) -> CorrectionSuggestion:
    """Persist explicit user approval/rejection decision for a suggestion."""
    if suggestion.status == "applied":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This suggestion has already been applied to a cleaned dataset export.",
        )

    suggestion.status = decision
    db.add(
        CorrectionDecision(
            suggestion_id=suggestion.id,
            analysis_run_id=suggestion.analysis_run_id,
            user_id=current_user.id,
            decision=decision,
            notes=notes,
        )
    )
    db.commit()
    db.refresh(suggestion)
    return suggestion


def _resolve_run_source_path(
    source_export_id: Optional[int],
    dataset_stored_filename: str,
    db: Session,
) -> Path:
    if source_export_id:
        prior_export = (
            db.query(CleanedDatasetExport)
            .filter(CleanedDatasetExport.id == source_export_id)
            .first()
        )
        if prior_export:
            return resolve_safe_cleaned_path(prior_export.stored_filename)
    return resolve_safe_file_path(dataset_stored_filename)


def change_missing_value_method(
    run: AnalysisRun,
    dataset: Dataset,
    column_name: str,
    method_key: str,
    db: Session,
) -> Dict[str, Any]:
    """
    Recompute missing-value correction suggestions and structured CorrectionEvidence
    for a column using an explicitly user-selected strategy (e.g. mean, median,
    group_median, group_mean, mode, group_mode, unknown, not_provided, ffill, bfill,
    source_recovery, preserve_missing).
    """
    run_id = run.id
    dataset_file_type = dataset.file_type
    corrected_history = list(run.corrected_cells_history or [])
    col_suggestions = (
        db.query(CorrectionSuggestion)
        .filter(
            CorrectionSuggestion.analysis_run_id == run_id,
            CorrectionSuggestion.issue_category == "missing_value",
            CorrectionSuggestion.target_column == column_name,
            CorrectionSuggestion.status != "applied",
        )
        .order_by(CorrectionSuggestion.id.asc())
        .all()
    )
    if not col_suggestions:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No modifiable missing-value suggestions found for column '{column_name}'.",
        )

    sugg_ids = [s.id for s in col_suggestions]
    source_path = _resolve_run_source_path(run.source_export_id, dataset.stored_filename, db)
    # Release DB connection during disk read and Pandas strategy calculation
    db.rollback()

    df = read_full_dataset_from_disk(source_path, dataset_file_type).reset_index(drop=True)
    if column_name not in df.columns:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Column '{column_name}' does not exist in dataset.",
        )

    col_classifications = classify_all_columns(df)
    col_class = col_classifications[column_name]
    # Validate supported methods for this column's semantic type
    default_outcome = compute_strategy_outcome(
        df=df,
        col_name=column_name,
        col_class=col_class,
        col_classifications=col_classifications,
    )
    valid_keys = {m["key"] for m in default_outcome.get("available_methods", [])}
    if method_key not in valid_keys:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Method '{method_key}' is not valid for {col_class['semantic_type']} column "
                f"'{column_name}'. Allowed: {sorted(valid_keys)}"
            ),
        )

    excluded_idx = {
        int(entry["row_number"]) - 1
        for entry in corrected_history
        if entry.get("action_type") == "impute_value"
        and entry.get("column") == column_name
        and entry.get("row_number")
    }
    outcome = compute_strategy_outcome(
        df=df,
        col_name=column_name,
        col_class=col_class,
        col_classifications=col_classifications,
        method_key=method_key,
        excluded_indices=excluded_idx if excluded_idx else None,
    )
    per_row_proposals = outcome.get("per_row_proposals") or {}

    col_suggestions = (
        db.query(CorrectionSuggestion)
        .filter(CorrectionSuggestion.id.in_(sugg_ids))
        .order_by(CorrectionSuggestion.id.asc())
        .all()
    )
    for sugg in col_suggestions:
        row_prop = per_row_proposals.get(
            sugg.row_number,
            {
                "proposed_value": outcome["proposed_value"],
                "action_type": outcome["action_type"],
            },
        )
        evidence = build_intelligent_missing_evidence(outcome=outcome, row_proposal=row_prop)
        sugg.action_type = row_prop["action_type"]
        sugg.proposed_value = row_prop["proposed_value"]
        sugg.strategy = outcome["strategy"]
        sugg.explanation = evidence.explanation
        sugg.ai_generated = False
        sugg.explanation_source = "Python Rules"
        sugg.evidence = evidence.model_dump()
        if sugg.status == "rejected":
            sugg.status = "pending"

    db.commit()
    for sugg in col_suggestions:
        db.refresh(sugg)

    return {
        "outcome": outcome,
        "suggestions": col_suggestions,
    }


def _resolve_run_dataframe(run: AnalysisRun, dataset: Dataset, db: Session) -> pd.DataFrame:
    if run.source_export_id:
        prior_export = (
            db.query(CleanedDatasetExport)
            .filter(CleanedDatasetExport.id == run.source_export_id)
            .first()
        )
        source_path = (
            resolve_safe_cleaned_path(prior_export.stored_filename)
            if prior_export
            else resolve_safe_file_path(dataset.stored_filename)
        )
    else:
        source_path = resolve_safe_file_path(dataset.stored_filename)
    return read_full_dataset_from_disk(source_path, dataset.file_type).reset_index(drop=True)


def set_duplicate_group_action(
    run: AnalysisRun,
    dataset: Dataset,
    group_id: str,
    action: str,
    primary_row: Optional[int],
    notes: Optional[str],
    current_user: User,
    db: Session,
) -> CorrectionSuggestion:
    """
    Update the resolution action for a detected duplicate group (keep_one_remove_duplicates,
    merge_records, keep_all, mark_not_duplicate, or manual_review) with strict conflict guards.
    """
    dup_suggestions = (
        db.query(CorrectionSuggestion)
        .filter(
            CorrectionSuggestion.analysis_run_id == run.id,
            CorrectionSuggestion.issue_category == "duplicate",
            CorrectionSuggestion.status != "applied",
        )
        .order_by(CorrectionSuggestion.id.asc())
        .all()
    )
    target = next(
        (s for s in dup_suggestions if (s.evidence or {}).get("group_id") == group_id),
        None,
    )
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Duplicate group '{group_id}' not found or already applied.",
        )

    ev = dict(target.evidence or {})
    row_numbers = list(ev.get("row_numbers") or [])
    chosen_primary = primary_row or ev.get("primary_row") or (row_numbers[0] if row_numbers else 1)
    if row_numbers and chosen_primary not in row_numbers:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Primary row {chosen_primary} is not a member of duplicate group {row_numbers}.",
        )

    df = _resolve_run_dataframe(run, dataset, db)
    col_classifications = classify_all_columns(df)
    matching_cols = set(ev.get("matching_columns") or [])
    analysis = _inspect_group_conflicts_and_merge(
        df=df,
        row_numbers=row_numbers,
        primary_row=chosen_primary,
        col_classifications=col_classifications,
        skip_conflict_cols=matching_cols if ev.get("duplicate_type") in ("key_based_duplicate", "composite_key_duplicate") else None,
    )
    conflicting = analysis["conflicting_columns"]
    if action == "merge_records" and conflicting:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Cannot merge duplicate group '{group_id}' because conflicting non-empty values exist in "
                f"column(s): {', '.join(conflicting)}. Choose 'Keep all', 'Review manually', or "
                f"'Keep canonical record'."
            ),
        )

    redundant = [r for r in row_numbers if r != chosen_primary]
    if action == "keep_one_remove_duplicates":
        proposed = f"Keep Row {chosen_primary}; remove Row(s) {', '.join(str(r) for r in redundant)}"
        next_status = "approved"
    elif action == "merge_records":
        proposed = f"Merge non-conflicting fields into Row {chosen_primary}; remove Row(s) {', '.join(str(r) for r in redundant)}"
        next_status = "approved"
    elif action == "keep_all":
        proposed = f"Keep all {len(row_numbers)} record(s) untouched"
        next_status = "approved"
    elif action == "mark_not_duplicate":
        proposed = "Marked as not duplicate (no changes)"
        next_status = "rejected"
    else:
        proposed = "Manual review required"
        next_status = "pending"

    ev.update(
        {
            "primary_row": chosen_primary,
            "redundant_rows": redundant,
            "conflicting_columns": conflicting,
            "conflict_details": analysis["conflict_details"],
            "merged_preview": analysis["merged_preview"],
            "can_safe_merge": analysis["can_safe_merge"],
            "records": analysis["records"],
            "recommended_action": action,
        }
    )
    ref_vals = dict(ev.get("reference_values") or {})
    ref_vals.update(
        {
            "primary_row": chosen_primary,
            "redundant_rows": redundant,
            "conflicting_columns": conflicting,
            "can_safe_merge": analysis["can_safe_merge"],
        }
    )
    ev["reference_values"] = ref_vals

    target.action_type = action
    target.proposed_value = proposed
    target.strategy = ACTION_LABELS.get(action, action)
    target.evidence = ev
    target.status = next_status

    db.add(
        CorrectionDecision(
            suggestion_id=target.id,
            analysis_run_id=run.id,
            user_id=current_user.id,
            decision="rejected" if next_status == "rejected" else "approved" if next_status == "approved" else "review",
            notes=notes or f"Selected duplicate action: {target.strategy}",
        )
    )
    db.commit()
    db.refresh(target)
    return target


def rescan_duplicates_for_run(
    run: AnalysisRun,
    dataset: Dataset,
    key_columns: Optional[List[str]],
    composite_key_columns: Optional[List[str]],
    similarity_threshold: float,
    db: Session,
) -> Dict[str, Any]:
    """
    Re-run the 4-layer Duplicate Detection Agent on the active dataset version using
    updated key columns, composite keys, and similarity threshold without touching
    non-duplicate findings or triggering auto-corrections.
    """
    run_id = run.id
    dataset_id = dataset.id
    file_type = dataset.file_type
    source_path = _resolve_run_source_path(run.source_export_id, dataset.stored_filename, db)
    existing_applied_dups = (
        db.query(CorrectionSuggestion)
        .filter(
            CorrectionSuggestion.analysis_run_id == run_id,
            CorrectionSuggestion.issue_category == "duplicate",
            CorrectionSuggestion.status == "applied",
        )
        .all()
    )
    applied_group_ids = {(s.evidence or {}).get("group_id") for s in existing_applied_dups}
    # Release DB connection before Pandas + RapidFuzz duplicate scanning
    db.rollback()

    df = read_full_dataset_from_disk(source_path, file_type).reset_index(drop=True)
    dup_report = run_duplicate_agent(
        df=df,
        duplicate_columns=key_columns,
        composite_columns=composite_key_columns,
        similarity_threshold=similarity_threshold,
    )

    db_run = db.query(AnalysisRun).filter(AnalysisRun.id == run_id).first()
    if db_run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis run not found.")

    # Replace existing duplicate findings & unapplied duplicate suggestions
    db.query(AgentFinding).filter(
        AgentFinding.analysis_run_id == run_id,
        AgentFinding.agent_name == "duplicate",
    ).delete(synchronize_session=False)

    db.query(CorrectionSuggestion).filter(
        CorrectionSuggestion.analysis_run_id == run_id,
        CorrectionSuggestion.issue_category == "duplicate",
        CorrectionSuggestion.status != "applied",
    ).delete(synchronize_session=False)

    for item in dup_report.get("findings", []):
        db.add(
            AgentFinding(
                analysis_run_id=run_id,
                agent_name=item["agent_name"],
                issue_type=item["issue_type"],
                severity=item["severity"],
                column_name=item.get("column_name"),
                row_number=item.get("row_number"),
                affected_count=int(item.get("affected_count", 1)),
                affected_percentage=item.get("affected_percentage"),
                observed_value=item.get("observed_value"),
                score_or_metric=item.get("score_or_metric"),
                title=item["title"],
                description=item["description"],
                recommendation=item["recommendation"],
                details=item.get("details", {}),
            )
        )

    created_suggs: List[CorrectionSuggestion] = []
    for grp in dup_report.get("duplicate_groups", [])[:40]:
        gid = grp.get("group_id")
        if gid in applied_group_ids:
            continue
        evidence = build_intelligent_duplicate_evidence(grp)
        rec_action = grp.get("recommended_action", "manual_review")
        primary_row = grp.get("primary_row")
        redundant = grp.get("redundant_rows", [])
        dup_type = grp.get("duplicate_type", "exact_duplicate")

        if rec_action == "keep_one_remove_duplicates":
            proposed = f"Keep Row {primary_row}; remove Row(s) {', '.join(str(r) for r in redundant)}"
        elif rec_action == "merge_records":
            proposed = f"Merge non-conflicting fields into Row {primary_row}; remove {', '.join(str(r) for r in redundant)}"
        else:
            conflicts_txt = ", ".join(grp.get("conflicting_columns", []))
            proposed = (
                f"Manual review ({conflicts_txt})" if conflicts_txt else "Manual human approval required"
            )

        matching_preview = ", ".join(
            f"{k}={v}" for k, v in (grp.get("matching_values") or {}).items()
        )
        target_col = (
            None
            if dup_type == "exact_duplicate"
            else ", ".join(grp.get("matching_columns", [])[:2])[:250] or None
        )
        sugg = CorrectionSuggestion(
            analysis_run_id=run_id,
            dataset_id=dataset_id,
            agent_source="duplicate",
            issue_category="duplicate",
            severity="High" if dup_type == "key_based_duplicate" and grp.get("conflicting_columns") else "Medium",
            target_column=target_col,
            row_number=redundant[0] if dup_type == "exact_duplicate" and redundant else primary_row,
            action_type=rec_action,
            original_value=matching_preview or f"Rows {', '.join(str(r) for r in grp.get('row_numbers', []))}",
            proposed_value=proposed,
            strategy=ACTION_LABELS.get(rec_action, "Review duplicate group"),
            explanation=evidence.explanation,
            ai_generated=False,
            explanation_source="Python Rules",
            evidence=evidence.model_dump(),
            status="pending",
        )
        db.add(sugg)
        created_suggs.append(sugg)

    summary_report = dict(db_run.summary_report or {})
    duplicate_overview = {
        "exact_duplicate_count": dup_report.get("exact_duplicate_count", 0),
        "exact_duplicate_percentage": dup_report.get("exact_duplicate_percentage", 0.0),
        "partial_duplicate_count": dup_report.get("partial_duplicate_count", 0),
        "key_duplicate_count": dup_report.get("key_duplicate_count", 0),
        "near_duplicate_count": dup_report.get("near_duplicate_count", 0),
        "composite_duplicate_count": dup_report.get("composite_duplicate_count", 0),
        "total_duplicate_groups": dup_report.get("total_duplicate_groups", 0),
        "checked_key_columns": dup_report.get("checked_key_columns", []),
        "auto_detected_key_columns": dup_report.get("auto_detected_key_columns", []),
        "checked_composite_columns": dup_report.get("checked_composite_columns", []),
        "similarity_threshold": dup_report.get("similarity_threshold", 0.85),
        "available_columns": [str(c) for c in df.columns],
    }
    summary_report["duplicate_overview"] = duplicate_overview
    db_run.summary_report = summary_report

    agent_states = dict(db_run.agent_states or {})
    agent_states["duplicate"] = {
        "status": "completed",
        "message": "Duplicate scan updated with user configuration.",
        "summary": dup_report.get("summary", ""),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    db_run.agent_states = agent_states

    db.commit()
    for s in created_suggs:
        db.refresh(s)

    return {
        "duplicate_overview": duplicate_overview,
        "suggestions": created_suggs,
    }


def rescan_anomalies_for_run(
    run: AnalysisRun,
    dataset: Dataset,
    thresholds: Dict[str, Any],
    contamination: Optional[str],
    db: Session,
) -> Dict[str, Any]:
    """
    Re-run the Adaptive Anomaly Detection Agent with updated user thresholds
    without modifying original uploads or replacing extreme values.
    """
    run_id = run.id
    dataset_id = dataset.id
    file_type = dataset.file_type
    run_mode = run.run_mode
    corrected_history = list(run.corrected_cells_history or [])
    source_path = _resolve_run_source_path(run.source_export_id, dataset.stored_filename, db)

    parent_anomaly_keys: List[Dict[str, Any]] = []
    if run.parent_run_id:
        p_findings = (
            db.query(AgentFinding)
            .filter(
                AgentFinding.analysis_run_id == run.parent_run_id,
                AgentFinding.agent_name == "anomaly",
            )
            .all()
        )
        parent_anomaly_keys = [
            {"column_name": f.column_name, "observed_value": f.observed_value}
            for f in p_findings
        ]

    preserved_anomaly_suggs = (
        db.query(CorrectionSuggestion)
        .filter(
            CorrectionSuggestion.analysis_run_id == run_id,
            CorrectionSuggestion.issue_category == "statistical_anomaly",
            CorrectionSuggestion.status.in_(
                ["verified", "dismissed", "correction_proposed", "approved", "applied"]
            ),
        )
        .order_by(CorrectionSuggestion.id.asc())
        .all()
    )
    preserved_keys = {(s.row_number, s.target_column) for s in preserved_anomaly_suggs}
    preserved_ids = [s.id for s in preserved_anomaly_suggs if s.status != "applied"]
    # Release DB connection before Isolation Forest anomaly computation
    db.rollback()

    df = read_full_dataset_from_disk(source_path, file_type).reset_index(drop=True)
    anomaly_report = run_anomaly_agent(
        df=df,
        contamination=contamination,
        parent_anomaly_keys=parent_anomaly_keys if run_mode == "explicit_reanalysis" else None,
        corrected_cells_history=corrected_history,
        thresholds=thresholds,
    )

    db_run = db.query(AnalysisRun).filter(AnalysisRun.id == run_id).first()
    if db_run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis run not found.")

    # Replace existing anomaly findings & only unreviewed/pending anomaly suggestions
    db.query(AgentFinding).filter(
        AgentFinding.analysis_run_id == run_id,
        AgentFinding.agent_name == "anomaly",
    ).delete(synchronize_session=False)

    db.query(CorrectionSuggestion).filter(
        CorrectionSuggestion.analysis_run_id == run_id,
        CorrectionSuggestion.issue_category == "statistical_anomaly",
        ~CorrectionSuggestion.status.in_(
            ["verified", "dismissed", "correction_proposed", "approved", "applied"]
        ),
    ).delete(synchronize_session=False)

    for item in anomaly_report.get("findings", []):
        db.add(
            AgentFinding(
                analysis_run_id=run_id,
                agent_name=item["agent_name"],
                issue_type=item["issue_type"],
                severity=item["severity"],
                column_name=item.get("column_name"),
                row_number=item.get("row_number"),
                affected_count=int(item.get("affected_count", 1)),
                affected_percentage=item.get("affected_percentage"),
                observed_value=item.get("observed_value"),
                score_or_metric=item.get("score_or_metric"),
                title=item["title"],
                description=item["description"],
                recommendation=item["recommendation"],
                details=item.get("details", {}),
            )
        )

    col_distributions = anomaly_report.get("column_distributions", {})
    analyzed_features = anomaly_report.get("analyzed_columns", [])
    model_config = anomaly_report.get("model_config", {})
    created_suggs: List[CorrectionSuggestion] = []

    for anom in anomaly_report.get("anomalies", [])[:30]:
        if (anom["row_number"], anom["column_name"]) in preserved_keys:
            continue
        col_name = anom["column_name"]
        col_stats = col_distributions.get(col_name, {})
        evidence = build_anomaly_evidence(
            col_name=col_name,
            row_number=anom["row_number"],
            original_val=anom["suspicious_value"],
            proposed_median=col_stats.get("median"),
            anomaly_score=anom["anomaly_score"],
            robust_z=anom.get("robust_z_score", 0.0),
            analyzed_features=analyzed_features,
            col_stats=col_stats,
            model_config=model_config,
            newly_discovered=bool(anom.get("newly_discovered", False)),
            selected_method=anom.get("selected_method", "Isolation Forest"),
            distribution_type=anom.get("distribution_type"),
            method_selection_reason=anom.get("method_selection_reason"),
            applicable_bounds=anom.get("applicable_bounds"),
            other_methods_flagged=anom.get("other_methods_flagged", []),
            low_statistical_confidence=bool(anom.get("low_statistical_confidence", False)),
        )
        sugg = CorrectionSuggestion(
            analysis_run_id=run_id,
            dataset_id=dataset_id,
            agent_source="anomaly",
            issue_category="statistical_anomaly",
            severity=anom["severity"],
            target_column=col_name,
            row_number=anom["row_number"],
            action_type="manual_review",
            original_value=str(anom["suspicious_value"]),
            proposed_value="Manual review required (no auto-replace)",
            strategy="Manual outlier verification (preserve legitimate extremes)",
            explanation=evidence.explanation,
            ai_generated=False,
            explanation_source="Python Rules",
            evidence=evidence.model_dump(),
            status="pending",
        )
        db.add(sugg)
        created_suggs.append(sugg)

    summary_report = dict(db_run.summary_report or {})
    anomaly_overview = {
        "analyzed_columns": analyzed_features,
        "excluded_columns": anomaly_report.get("excluded_columns", []),
        "column_profiles": anomaly_report.get("column_profiles", {}),
        "findings_by_method": anomaly_report.get("findings_by_method", {}),
        "anomaly_count": anomaly_report.get("anomaly_count", 0),
    }
    summary_report["anomaly_overview"] = anomaly_overview
    summary_report["anomaly_model_config"] = model_config
    summary_report["newly_discovered_anomalies"] = anomaly_report.get("newly_discovered_anomalies", [])
    db_run.summary_report = summary_report

    agent_states = dict(db_run.agent_states or {})
    agent_states["anomaly"] = {
        "status": "completed",
        "message": "Adaptive anomaly thresholds applied.",
        "summary": anomaly_report.get("summary", ""),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    db_run.agent_states = agent_states

    db.commit()
    for s in created_suggs:
        db.refresh(s)

    returned_preserved = (
        db.query(CorrectionSuggestion)
        .filter(CorrectionSuggestion.id.in_(preserved_ids))
        .order_by(CorrectionSuggestion.id.asc())
        .all()
        if preserved_ids
        else []
    )
    return {
        "anomaly_overview": anomaly_overview,
        "anomaly_model_config": model_config,
        "suggestions": returned_preserved + created_suggs,
    }


def _validate_anomaly_replacement_value(
    df: pd.DataFrame,
    col_name: str,
    row_number: Optional[int],
    replacement_value: Optional[str],
    validation_rules: Dict[str, Any],
) -> tuple[Any, str, Dict[str, Any]]:
    """
    Validate a human-proposed anomaly replacement strictly against the column's
    data type and all applicable validation rules before accepting the proposal.
    Never automatically replaces using mean or median.
    """
    if replacement_value is None or not str(replacement_value).strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please enter a non-empty replacement value.",
        )

    raw_str = str(replacement_value).strip()
    if raw_str.lower() in {"null", "nan", "none", "na", "n/a"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"'{raw_str}' is not a valid replacement value for numerical column '{col_name}'.",
        )

    if col_name not in df.columns:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Target column '{col_name}' does not exist in dataset.",
        )

    cleaned_num_str = raw_str.replace(",", "")
    try:
        parsed_num = float(cleaned_num_str)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Replacement value '{raw_str}' is not a valid number for column '{col_name}'.",
        ) from exc

    if not math.isfinite(parsed_num):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Replacement value '{raw_str}' must be a finite number.",
        )

    formatted_val = str(int(parsed_num)) if parsed_num.is_integer() else str(round(parsed_num, 6)).rstrip("0").rstrip(".")
    coerced = int(parsed_num) if parsed_num.is_integer() else parsed_num

    # Validate against applicable range, business, format, domain, cross-column & reference rules
    if row_number and 1 <= row_number <= len(df):
        df_check = df.copy().reset_index(drop=True)
        idx = row_number - 1
        if pd.api.types.is_integer_dtype(df_check[col_name]) and isinstance(coerced, float):
            df_check[col_name] = df_check[col_name].astype(float)
        df_check.at[idx, col_name] = coerced
        inv_res = run_invalid_value_agent(df_check, validation_rules=validation_rules)
        row_violations = [
            f
            for f in inv_res.get("invalid_findings", [])
            if f.get("row_number") == row_number
            and (
                f.get("column_name") == col_name
                or col_name in (f.get("evidence") or {}).get("columns", [])
            )
        ]
        if row_violations:
            first_v = row_violations[0]
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Proposed value '{formatted_val}' fails validation ({first_v.get('validation_rule', 'Rule check')}): "
                    f"{first_v.get('reason')}"
                ),
            )

    return coerced, formatted_val, {
        "validated_replacement": formatted_val,
        "dtype_checked": "numerical",
        "rules_checked": bool(
            validation_rules.get("ranges")
            or validation_rules.get("business_rules")
            or validation_rules.get("domain_rules")
            or validation_rules.get("format_rules")
            or validation_rules.get("cross_column_rules")
        ),
    }


def _upsert_anomaly_history_resolution(
    run: AnalysisRun,
    sugg: CorrectionSuggestion,
    action_type_label: str,
) -> None:
    history = [
        entry
        for entry in list(run.corrected_cells_history or [])
        if not (
            entry.get("action_type") in ("anomaly_verified", "anomaly_dismissed")
            and entry.get("column") == sugg.target_column
            and entry.get("row_number") == sugg.row_number
        )
    ]
    history.append(
        {
            "suggestion_id": sugg.id,
            "row_number": sugg.row_number,
            "column": sugg.target_column,
            "action_type": action_type_label,
            "original": sugg.original_value,
            "applied": sugg.original_value,
        }
    )
    run.corrected_cells_history = history


def _remove_anomaly_history_resolution(run: AnalysisRun, sugg: CorrectionSuggestion) -> None:
    run.corrected_cells_history = [
        entry
        for entry in list(run.corrected_cells_history or [])
        if not (
            entry.get("action_type") in ("anomaly_verified", "anomaly_dismissed")
            and entry.get("column") == sugg.target_column
            and entry.get("row_number") == sugg.row_number
        )
    ]


def set_anomaly_action(
    run: AnalysisRun,
    dataset: Dataset,
    suggestion_id: int,
    action: str,
    replacement_value: Optional[str],
    notes: Optional[str],
    current_user: User,
    db: Session,
    auto_commit: bool = True,
) -> tuple[CorrectionSuggestion, str]:
    """
    Separated human-in-the-loop anomaly lifecycle actions:
    - verify_keep -> verified (value unchanged, removed from pending)
    - dismiss -> dismissed (false positive, value unchanged)
    - propose_correction -> validated replacement -> correction_proposed
    - approve_correction -> explicit human approval -> approved
    """
    sugg = (
        db.query(CorrectionSuggestion)
        .filter(
            CorrectionSuggestion.id == suggestion_id,
            CorrectionSuggestion.analysis_run_id == run.id,
            CorrectionSuggestion.issue_category == "statistical_anomaly",
        )
        .first()
    )
    if sugg is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Anomaly finding not found for this analysis run.",
        )
    if sugg.status == "applied":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This anomaly correction has already been applied to a cleaned dataset export.",
        )

    evidence = dict(sugg.evidence or {})
    ref_vals = dict(evidence.get("reference_values") or {})

    if action == "verify_keep":
        sugg.status = "verified"
        sugg.action_type = "manual_review"
        sugg.proposed_value = "Verified legitimate (keep original)"
        sugg.strategy = "Verified legitimate value (original preserved)"
        evidence["requires_manual_review"] = False
        evidence["rule_applied"] = "Verified legitimate extreme by human review"
        sugg.evidence = evidence
        _upsert_anomaly_history_resolution(run, sugg, "anomaly_verified")
        msg = f"Verified '{sugg.target_column}' (Row {sugg.row_number}) = {sugg.original_value} as legitimate."

    elif action == "dismiss":
        sugg.status = "dismissed"
        sugg.action_type = "manual_review"
        sugg.proposed_value = "Dismissed (false positive)"
        sugg.strategy = "Dismissed false positive alert (original preserved)"
        evidence["requires_manual_review"] = False
        evidence["rule_applied"] = "Dismissed statistical alert as false positive"
        sugg.evidence = evidence
        _upsert_anomaly_history_resolution(run, sugg, "anomaly_dismissed")
        msg = f"Dismissed anomaly alert for '{sugg.target_column}' (Row {sugg.row_number})."

    elif action == "propose_correction":
        df = _resolve_run_dataframe(run, dataset, db)
        approved_db_rules = (
            db.query(DatasetValidationRule)
            .filter(
                DatasetValidationRule.dataset_id == dataset.id,
                DatasetValidationRule.status == "approved",
            )
            .all()
        )
        compiled_db = compile_approved_validation_rules(approved_db_rules)
        effective_rules = _merge_validation_rules(
            (run.summary_report or {}).get("invalid_overview", {}).get("rule_config_used") or {},
            compiled_db,
        )
        _, formatted_val, val_meta = _validate_anomaly_replacement_value(
            df=df,
            col_name=str(sugg.target_column),
            row_number=sugg.row_number,
            replacement_value=replacement_value,
            validation_rules=effective_rules,
        )
        sugg.status = "correction_proposed"
        sugg.action_type = "replace_value"
        sugg.proposed_value = formatted_val
        sugg.strategy = f"Human-proposed replacement ({sugg.original_value} -> {formatted_val}); awaiting approval"
        ref_vals["proposed_replacement"] = formatted_val
        evidence["reference_values"] = ref_vals
        evidence["rule_applied"] = "Human-entered replacement validated against column dtype & dataset rules"
        evidence["requires_manual_review"] = True
        evidence["explanation"] = (
            f"User proposed replacing {sugg.target_column}={sugg.original_value} with {formatted_val} "
            f"(validated against numerical column type and active validation rules). Explicit approval is required before applying."
        )
        sugg.explanation = evidence["explanation"]
        sugg.evidence = {**evidence, "proposal_validation": val_meta}
        _remove_anomaly_history_resolution(run, sugg)
        msg = f"Proposed replacement '{formatted_val}' for '{sugg.target_column}' (Row {sugg.row_number}). Approve to apply."

    elif action == "approve_correction":
        if sugg.status != "correction_proposed" or sugg.action_type != "replace_value" or not sugg.proposed_value:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Propose a validated replacement value first before approving an anomaly correction.",
            )
        sugg.status = "approved"
        sugg.strategy = f"Approved anomaly correction ({sugg.original_value} -> {sugg.proposed_value}); ready to apply"
        msg = f"Approved replacement '{sugg.proposed_value}' for '{sugg.target_column}' (Row {sugg.row_number})."

    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported anomaly action '{action}'.",
        )

    db.add(
        CorrectionDecision(
            suggestion_id=sugg.id,
            analysis_run_id=run.id,
            user_id=current_user.id,
            decision=sugg.status,
            notes=notes or msg,
        )
    )
    if auto_commit:
        db.commit()
        db.refresh(sugg)
    return sugg, msg


def bulk_set_anomaly_action(
    run: AnalysisRun,
    dataset: Dataset,
    suggestion_ids: List[int],
    action: str,
    notes: Optional[str],
    current_user: User,
    db: Session,
) -> Dict[str, Any]:
    """
    Bulk Verify & Keep Value ('verify_keep') or Dismiss Alert ('dismiss') across
    selected anomaly findings in a single run, reusing set_anomaly_action cleanly.
    Prevents duplicate or invalid state transitions and reports per-item results.
    """
    if action not in ("verify_keep", "dismiss"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Bulk action only supports 'verify_keep' or 'dismiss', not '{action}'.",
        )

    unique_ids = list(dict.fromkeys(suggestion_ids))
    existing_suggs = (
        db.query(CorrectionSuggestion)
        .filter(
            CorrectionSuggestion.analysis_run_id == run.id,
            CorrectionSuggestion.issue_category == "statistical_anomaly",
            CorrectionSuggestion.id.in_(unique_ids),
        )
        .all()
    )
    sugg_map = {s.id: s for s in existing_suggs}

    item_results: List[Dict[str, Any]] = []
    updated_suggs: List[CorrectionSuggestion] = []

    for sid in unique_ids:
        s = sugg_map.get(sid)
        if s is None:
            item_results.append(
                {
                    "suggestion_id": sid,
                    "success": False,
                    "status": None,
                    "message": "Skipped",
                    "error": f"Anomaly finding #{sid} does not belong to analysis run #{run.id}.",
                }
            )
            continue

        if s.status != "pending":
            reason_map = {
                "verified": "Already verified as legitimate.",
                "dismissed": "Already dismissed as false positive.",
                "applied": "Already applied to a cleaned dataset export.",
                "approved": "Approved replacement must be managed individually.",
                "correction_proposed": "Proposed replacement must be approved or edited individually.",
                "rejected": "Finding has already been rejected/dismissed.",
            }
            err_msg = reason_map.get(
                s.status,
                f"Finding status '{s.status}' is not eligible for bulk '{action}'.",
            )
            item_results.append(
                {
                    "suggestion_id": sid,
                    "success": False,
                    "status": s.status,
                    "message": "Ineligible state",
                    "error": err_msg,
                }
            )
            continue

        try:
            updated_sugg, msg = set_anomaly_action(
                run=run,
                dataset=dataset,
                suggestion_id=sid,
                action=action,
                replacement_value=None,
                notes=notes or f"Bulk action: {action}",
                current_user=current_user,
                db=db,
                auto_commit=False,
            )
            updated_suggs.append(updated_sugg)
            item_results.append(
                {
                    "suggestion_id": sid,
                    "success": True,
                    "status": updated_sugg.status,
                    "message": msg,
                    "error": None,
                }
            )
        except HTTPException as exc:
            item_results.append(
                {
                    "suggestion_id": sid,
                    "success": False,
                    "status": s.status,
                    "message": "Failed",
                    "error": str(exc.detail),
                }
            )

    if updated_suggs:
        db.commit()
        for us in updated_suggs:
            db.refresh(us)

    succeeded = sum(1 for r in item_results if r["success"])
    failed = len(item_results) - succeeded
    action_label = "verified (kept original)" if action == "verify_keep" else "dismissed"
    summary_msg = f"{succeeded} anomaly finding(s) {action_label}" + (
        f"; {failed} skipped/failed." if failed else "."
    )
    return {
        "message": summary_msg,
        "action": action,
        "succeeded_count": succeeded,
        "failed_count": failed,
        "results": item_results,
        "suggestions": updated_suggs,
    }


def apply_single_anomaly_correction(
    run: AnalysisRun,
    dataset: Dataset,
    suggestion_id: int,
    current_user: User,
    db: Session,
) -> tuple[CorrectionSuggestion, CleanedDatasetExport]:
    """
    Apply a single explicitly approved anomaly replacement onto a cleaned dataset export,
    leaving the original uploaded file immutable.
    """
    sugg = (
        db.query(CorrectionSuggestion)
        .filter(
            CorrectionSuggestion.id == suggestion_id,
            CorrectionSuggestion.analysis_run_id == run.id,
            CorrectionSuggestion.issue_category == "statistical_anomaly",
        )
        .first()
    )
    if sugg is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Anomaly finding not found for this analysis run.",
        )
    if sugg.status == "applied":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This anomaly correction has already been applied.",
        )
    if sugg.status != "approved" or sugg.action_type != "replace_value" or not sugg.proposed_value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only explicitly approved replacement proposals can be applied. Propose and approve a replacement first.",
        )

    export_record, updated_suggs = _apply_suggestions_core(
        run=run,
        dataset=dataset,
        target_suggestions=[sugg],
        current_user=current_user,
        db=db,
        decision_label_on_apply="applied",
    )
    return updated_suggs[0], export_record


def _get_effective_validation_rules(
    run: AnalysisRun,
    dataset: Dataset,
    db: Session,
) -> Dict[str, Any]:
    approved_db_rules = (
        db.query(DatasetValidationRule)
        .filter(
            DatasetValidationRule.dataset_id == dataset.id,
            DatasetValidationRule.status == "approved",
        )
        .all()
    )
    compiled_db = compile_approved_validation_rules(approved_db_rules)
    return _merge_validation_rules(
        (run.summary_report or {}).get("invalid_overview", {}).get("rule_config_used") or {},
        compiled_db,
    )


def get_invalid_value_edit_suggestions(
    run: AnalysisRun,
    dataset: Dataset,
    suggestion_id: int,
    db: Session,
) -> Dict[str, Any]:
    """Generate evidence-backed correction options when a user clicks Edit on an invalid value."""
    sugg = (
        db.query(CorrectionSuggestion)
        .filter(
            CorrectionSuggestion.id == suggestion_id,
            CorrectionSuggestion.analysis_run_id == run.id,
            CorrectionSuggestion.issue_category == "confirmed_rule_violation",
        )
        .first()
    )
    if sugg is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Invalid-value suggestion not found.",
        )

    sugg_snapshot = _SuggestionSnapshot(
        id=sugg.id,
        issue_category=sugg.issue_category,
        target_column=sugg.target_column,
        row_number=sugg.row_number,
        action_type=sugg.action_type,
        original_value=sugg.original_value,
        proposed_value=sugg.proposed_value,
        evidence=dict(sugg.evidence or {}),
    )
    dataset_filename = dataset.filename
    dataset_file_type = dataset.file_type
    source_path = _resolve_run_source_path(run.source_export_id, dataset.stored_filename, db)
    effective_rules = _get_effective_validation_rules(run, dataset, db)
    # Release DB connection before reading dataset and calling Gemini AI advisor
    db.rollback()

    df = read_full_dataset_from_disk(source_path, dataset_file_type).reset_index(drop=True)
    return generate_invalid_value_edit_suggestions(
        df=df,
        suggestion=sugg_snapshot,
        effective_rules=effective_rules,
        dataset_filename=dataset_filename,
    )


def _validate_invalid_replacement_value(
    df: pd.DataFrame,
    col_name: str,
    row_number: Optional[int],
    raw_replacement: str,
    validation_rules: Dict[str, Any],
) -> tuple[Any, str]:
    """
    Validate a proposed replacement value against the column's semantic/data type
    and all active range, format, domain, business, cross-column, and reference rules.
    """
    if col_name not in df.columns:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Target column '{col_name}' does not exist in dataset.",
        )

    val_str = raw_replacement.strip()
    classifications = classify_all_columns(df)
    sem_type = classifications.get(col_name, {}).get("semantic_type", "Categorical")
    coerced_val: Any = val_str

    if sem_type == "Numerical" or any(h in col_name.lower() for h in ("age", "salary", "qty", "quantity", "price", "amount", "discount", "pct")):
        cleaned_num_s = val_str.replace(",", "").lstrip("$€£₹")
        try:
            parsed_num = float(cleaned_num_s)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"'{val_str}' is not a valid finite number for column '{col_name}'.",
            ) from exc
        if not math.isfinite(parsed_num):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"'{val_str}' must be a finite numeric value.",
            )
        val_str = str(int(parsed_num)) if parsed_num.is_integer() else str(round(parsed_num, 6)).rstrip("0").rstrip(".")
        coerced_val = int(parsed_num) if parsed_num.is_integer() else parsed_num

    elif sem_type == "Date / DateTime" or "date" in col_name.lower():
        parsed_dt = pd.to_datetime(val_str, errors="coerce", format="mixed")
        if pd.isna(parsed_dt):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"'{val_str}' is not a valid parseable date for '{col_name}'. Use YYYY-MM-DD.",
            )

    if row_number and 1 <= row_number <= len(df):
        df_check = df.copy().reset_index(drop=True)
        idx = row_number - 1
        if pd.api.types.is_integer_dtype(df_check[col_name]) and isinstance(coerced_val, float):
            df_check[col_name] = df_check[col_name].astype(float)
        elif isinstance(coerced_val, str) and pd.api.types.is_numeric_dtype(df_check[col_name]):
            df_check[col_name] = df_check[col_name].astype(object)
        df_check.at[idx, col_name] = coerced_val

        inv_res = run_invalid_value_agent(df_check, validation_rules=validation_rules)
        row_violations = [
            f
            for f in inv_res.get("invalid_findings", [])
            if f.get("row_number") == row_number
            and (
                f.get("column_name") == col_name
                or col_name in (
                    (f.get("reference_stats") or {}).get("early_col"),
                    (f.get("reference_stats") or {}).get("late_col"),
                )
            )
        ]
        if row_violations:
            first_v = row_violations[0]
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Proposed value '{val_str}' fails {first_v.get('validation_rule', 'validation')}: "
                    f"{first_v.get('reason')}"
                ),
            )

    return coerced_val, val_str


def set_invalid_value_action(
    run: AnalysisRun,
    suggestion_id: int,
    action: str,
    custom_value: Optional[str],
    notes: Optional[str],
    current_user: User,
    db: Session,
    dataset: Optional[Dataset] = None,
    target_column_override: Optional[str] = None,
    suggestion_source: Optional[str] = None,
    trust_tier: Optional[str] = None,
    selected_reason: Optional[str] = None,
) -> CorrectionSuggestion:
    """
    Allow users to propose/approve validated replacement values, set to missing,
    remove record, flag manual review, or reject on any invalid-value suggestion.
    """
    sugg = (
        db.query(CorrectionSuggestion)
        .filter(
            CorrectionSuggestion.id == suggestion_id,
            CorrectionSuggestion.analysis_run_id == run.id,
            CorrectionSuggestion.issue_category == "confirmed_rule_violation",
        )
        .first()
    )
    if sugg is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Invalid-value suggestion not found.",
        )
    if sugg.status == "applied":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This correction has already been applied to a cleaned export.",
        )

    eff_dataset = dataset or db.query(Dataset).filter(Dataset.id == run.dataset_id).first()
    df = _resolve_run_dataframe(run, eff_dataset, db) if eff_dataset is not None else None
    evidence = dict(sugg.evidence or {})
    ref_vals = dict(evidence.get("reference_values") or {})

    # Optional cross-column target override (e.g. choosing joining_date vs termination_date)
    eff_col = sugg.target_column
    if target_column_override and df is not None and target_column_override in df.columns:
        eff_col = target_column_override
        if sugg.target_column != target_column_override:
            ref_vals.setdefault("cross_column_context", sugg.original_value)
            sugg.target_column = target_column_override
            if sugg.row_number and 1 <= sugg.row_number <= len(df):
                raw_cell = df.iloc[sugg.row_number - 1][target_column_override]
                sugg.original_value = "null" if pd.isna(raw_cell) else str(raw_cell)

    if action in ("replace_value", "propose_correction"):
        next_val = (custom_value or "").strip() or (
            sugg.proposed_value if sugg.action_type == "replace_value" else ""
        )
        if not next_val or "Manual review" in next_val or next_val == "[Set to Missing]":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide a replacement value when selecting or proposing a correction.",
            )

        if df is not None and eff_dataset is not None and eff_col:
            effective_rules = _get_effective_validation_rules(run, eff_dataset, db)
            _, next_val = _validate_invalid_replacement_value(
                df=df,
                col_name=eff_col,
                row_number=sugg.row_number,
                raw_replacement=next_val,
                validation_rules=effective_rules,
            )

        eff_tier = trust_tier or "manual"
        eff_src = suggestion_source or ("Manual Entry" if eff_tier == "manual" else "Dataset Evidence")
        ref_vals["selected_trust_tier"] = eff_tier
        ref_vals["selected_source_type"] = eff_src
        evidence["reference_values"] = ref_vals
        evidence["requires_manual_review"] = eff_tier != "verified"
        if selected_reason:
            evidence["explanation"] = selected_reason
            sugg.explanation = selected_reason

        sugg.action_type = "replace_value"
        sugg.proposed_value = next_val
        sugg.explanation_source = (
            "Gemini AI" if "LLM" in eff_src or "Gemini" in eff_src else "Python Rules"
        )
        sugg.evidence = evidence

        if action == "propose_correction":
            sugg.strategy = f"Proposed {eff_tier} correction ('{sugg.original_value}' -> '{next_val}'); awaiting approval"
            sugg.status = "correction_proposed"
        else:
            sugg.strategy = f"Replace invalid value with '{next_val}' ({eff_src})"
            sugg.status = "approved"

    elif action == "approve_correction":
        if sugg.status != "correction_proposed" or sugg.action_type != "replace_value" or not sugg.proposed_value:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Propose or select a validated replacement value first before approving.",
            )
        sugg.status = "approved"
        sugg.strategy = f"Approved invalid-value replacement '{sugg.proposed_value}'"

    elif action == "set_missing":
        sugg.action_type = "set_missing"
        sugg.proposed_value = "[Set to Missing]"
        sugg.strategy = f"Set unrecoverable invalid value in '{eff_col}' to missing (null)"
        sugg.status = "approved"
    elif action == "remove_record":
        sugg.action_type = "remove_record"
        sugg.proposed_value = "[Remove invalid record]"
        sugg.strategy = "Remove invalid record on cleaned export"
        sugg.status = "approved"
    elif action == "manual_review":
        sugg.action_type = "manual_review"
        sugg.proposed_value = "Manual review required"
        sugg.strategy = "Preserve original value for manual review"
        sugg.status = "pending"
    elif action == "reject":
        sugg.status = "rejected"

    db.add(
        CorrectionDecision(
            suggestion_id=sugg.id,
            analysis_run_id=run.id,
            user_id=current_user.id,
            decision=(
                "rejected"
                if sugg.status == "rejected"
                else "approved"
                if sugg.status == "approved"
                else sugg.status
            ),
            notes=notes or f"Selected invalid-value action: {action}",
        )
    )
    db.commit()
    db.refresh(sugg)
    return sugg


def rescan_invalid_values_for_run(
    run: AnalysisRun,
    dataset: Dataset,
    validation_rules: Dict[str, Any],
    db: Session,
) -> Dict[str, Any]:
    """
    Re-run the Invalid Value Agent + Data Correction suggestion builder using
    approved DatasetValidationRule rows merged with user-configured overrides.
    """
    run_id = run.id
    dataset_id = dataset.id
    file_type = dataset.file_type
    corrected_history = list(run.corrected_cells_history or [])
    source_path = _resolve_run_source_path(run.source_export_id, dataset.stored_filename, db)

    approved_db_rules = (
        db.query(DatasetValidationRule)
        .filter(
            DatasetValidationRule.dataset_id == dataset_id,
            DatasetValidationRule.status == "approved",
        )
        .all()
    )
    compiled_db = compile_approved_validation_rules(approved_db_rules)
    effective_rules = _merge_validation_rules(compiled_db, validation_rules)

    existing_applied = (
        db.query(CorrectionSuggestion)
        .filter(
            CorrectionSuggestion.analysis_run_id == run_id,
            CorrectionSuggestion.issue_category == "confirmed_rule_violation",
            CorrectionSuggestion.status == "applied",
        )
        .all()
    )
    applied_keys = {(s.row_number, s.target_column) for s in existing_applied}
    # Release DB connection before Pandas validation scan
    db.rollback()

    df = read_full_dataset_from_disk(source_path, file_type).reset_index(drop=True)
    corrected_cells = {
        (entry.get("row_number"), entry.get("column"))
        for entry in corrected_history
        if entry.get("row_number") is not None or entry.get("column") is not None
    }

    inv_report = run_invalid_value_agent(
        df=df,
        validation_rules=effective_rules,
        corrected_cells_history=corrected_history,
    )

    db_run = db.query(AnalysisRun).filter(AnalysisRun.id == run_id).first()
    if db_run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis run not found.")

    db.query(AgentFinding).filter(
        AgentFinding.analysis_run_id == run_id,
        AgentFinding.agent_name == "invalid_value",
    ).delete(synchronize_session=False)

    db.query(CorrectionSuggestion).filter(
        CorrectionSuggestion.analysis_run_id == run_id,
        CorrectionSuggestion.issue_category == "confirmed_rule_violation",
        CorrectionSuggestion.status != "applied",
    ).delete(synchronize_session=False)

    for item in inv_report.get("findings", []):
        db.add(
            AgentFinding(
                analysis_run_id=run_id,
                agent_name=item["agent_name"],
                issue_type=item["issue_type"],
                severity=item["severity"],
                column_name=item.get("column_name"),
                row_number=item.get("row_number"),
                affected_count=int(item.get("affected_count", 1)),
                affected_percentage=item.get("affected_percentage"),
                observed_value=item.get("observed_value"),
                score_or_metric=item.get("score_or_metric"),
                title=item["title"],
                description=item["description"],
                recommendation=item["recommendation"],
                details=item.get("details", {}),
            )
        )

    sugg_payloads = build_invalid_value_suggestions(inv_report, corrected_cells=corrected_cells)
    created_suggs: List[CorrectionSuggestion] = []
    for sp in sugg_payloads:
        if (sp.get("row_number"), sp.get("target_column")) in applied_keys:
            continue
        sugg = CorrectionSuggestion(
            analysis_run_id=run_id,
            dataset_id=dataset_id,
            agent_source=sp.get("agent_source", "data_correction"),
            issue_category=sp["issue_category"],
            severity=sp["severity"],
            target_column=sp.get("target_column"),
            row_number=sp.get("row_number"),
            action_type=sp["action_type"],
            original_value=sp.get("original_value"),
            proposed_value=sp.get("proposed_value"),
            strategy=sp["strategy"],
            explanation=sp["explanation"],
            ai_generated=False,
            explanation_source="Python Rules",
            evidence=sp.get("evidence", {}),
            status="pending",
        )
        db.add(sugg)
        created_suggs.append(sugg)

    summary_report = dict(db_run.summary_report or {})
    invalid_overview = {
        "total_invalid_values": inv_report.get("total_invalid_values", 0),
        "summary_by_category": inv_report.get("summary_by_category", {}),
        "rule_config_used": inv_report.get("rule_config_used", {}),
        "available_columns": [str(c) for c in df.columns],
    }
    summary_report["invalid_overview"] = invalid_overview
    db_run.summary_report = summary_report

    agent_states = dict(db_run.agent_states or {})
    agent_states["invalid_value"] = {
        "status": "completed",
        "message": "Invalid value validation rules applied.",
        "summary": inv_report.get("summary", ""),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    db_run.agent_states = agent_states

    db.commit()
    for s in created_suggs:
        db.refresh(s)

    return {
        "invalid_overview": invalid_overview,
        "suggestions": created_suggs,
    }


def _merge_validation_rules(
    base_rules: Optional[Dict[str, Any]],
    override_rules: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    base = dict(base_rules or {})
    ovr = dict(override_rules or {})
    merged: Dict[str, Any] = {
        "ranges": {**(base.get("ranges") or {}), **(ovr.get("ranges") or {})},
        "domain_rules": {**(base.get("domain_rules") or {}), **(ovr.get("domain_rules") or {})},
        "format_rules": {**(base.get("format_rules") or {}), **(ovr.get("format_rules") or {})},
        "reference_lists": {**(base.get("reference_lists") or {}), **(ovr.get("reference_lists") or {})},
        "business_rules": {**(base.get("business_rules") or {}), **(ovr.get("business_rules") or {})},
        "cross_column_rules": {**(base.get("cross_column_rules") or {}), **(ovr.get("cross_column_rules") or {})},
    }
    return merged


def get_dataset_columns_profile(dataset: Dataset) -> Dict[str, Any]:
    """Return dynamic column schemas and semantic classifications for a dataset."""
    file_path = resolve_safe_file_path(dataset.stored_filename)
    df = read_full_dataset_from_disk(file_path, dataset.file_type)
    return {
        "dataset_id": dataset.id,
        "filename": dataset.filename,
        "columns": profile_dataset_columns(df),
    }


def list_dataset_validation_rules(
    dataset: Dataset,
    current_user: User,
    db: Session,
) -> Dict[str, Any]:
    """Return dynamic columns, persisted rules, and compiled active rules for a dataset."""
    cols_info = get_dataset_columns_profile(dataset)
    rules = (
        db.query(DatasetValidationRule)
        .filter(
            DatasetValidationRule.dataset_id == dataset.id,
            DatasetValidationRule.user_id == current_user.id,
        )
        .order_by(DatasetValidationRule.id.asc())
        .all()
    )
    compiled = compile_approved_validation_rules(rules)
    return {
        "dataset_id": dataset.id,
        "filename": dataset.filename,
        "available_columns": cols_info["columns"],
        "rules": rules,
        "compiled_validation_rules": compiled,
        "ai_status": "ready",
        "message": None,
    }


def suggest_rules_for_dataset(
    dataset: Dataset,
    current_user: User,
    db: Session,
) -> Dict[str, Any]:
    """
    Generate AI/heuristic rule suggestions for the dataset without overwriting
    manually edited, approved, rejected, or disabled rules and without duplicating rows.
    """
    dataset_id = dataset.id
    dataset_filename = dataset.filename
    stored_filename = dataset.stored_filename
    file_type = dataset.file_type
    user_id = current_user.id
    # Release DB connection before reading dataset and calling Gemini AI
    db.rollback()

    file_path = resolve_safe_file_path(stored_filename)
    df = read_full_dataset_from_disk(file_path, file_type)
    cols_profile = profile_dataset_columns(df)
    candidates, ai_status = generate_rule_suggestions(df, dataset_filename)

    existing_rules = (
        db.query(DatasetValidationRule)
        .filter(
            DatasetValidationRule.dataset_id == dataset_id,
            DatasetValidationRule.user_id == user_id,
        )
        .all()
    )
    by_col_type = {(r.column_name, r.rule_type): r for r in existing_rules}

    added_count = 0
    preserved_count = 0
    for cand in candidates:
        key = (cand["column_name"], cand["rule_type"])
        existing = by_col_type.get(key)
        if existing is not None:
            # Never overwrite manually edited rules or user decisions (approved/rejected/disabled)
            if existing.is_edited or existing.status != "pending":
                preserved_count += 1
                continue
            existing.rule_name = cand["rule_name"]
            existing.rule_definition = cand["rule_definition"]
            existing.explanation = cand["explanation"]
            existing.evidence = cand["evidence"]
            existing.confidence = float(cand["confidence"])
            existing.suggestion_source = cand["suggestion_source"]
        else:
            new_rule = DatasetValidationRule(
                dataset_id=dataset_id,
                user_id=user_id,
                column_name=cand["column_name"],
                rule_type=cand["rule_type"],
                rule_name=cand["rule_name"],
                rule_definition=cand["rule_definition"],
                explanation=cand["explanation"],
                evidence=cand["evidence"],
                confidence=float(cand["confidence"]),
                suggestion_source=cand["suggestion_source"],
                status="pending",
                is_edited=False,
            )
            db.add(new_rule)
            by_col_type[key] = new_rule
            added_count += 1

    db.commit()
    all_rules = (
        db.query(DatasetValidationRule)
        .filter(
            DatasetValidationRule.dataset_id == dataset_id,
            DatasetValidationRule.user_id == user_id,
        )
        .order_by(DatasetValidationRule.id.asc())
        .all()
    )
    compiled = compile_approved_validation_rules(all_rules)
    return {
        "dataset_id": dataset_id,
        "filename": dataset_filename,
        "available_columns": cols_profile,
        "rules": all_rules,
        "compiled_validation_rules": compiled,
        "ai_status": ai_status,
        "message": (
            f"Generated {added_count} new rule suggestion(s)"
            + (f" ({preserved_count} existing/edited rule(s) preserved)" if preserved_count else "")
            + f" via {'Gemini AI' if ai_status == 'active' else 'deterministic Python heuristics'}."
        ),
    }


def create_custom_validation_rule(
    dataset: Dataset,
    column_name: str,
    rule_type: str,
    rule_name: Optional[str],
    rule_definition: Dict[str, Any],
    explanation: Optional[str],
    initial_status: str,
    current_user: User,
    db: Session,
) -> DatasetValidationRule:
    """Create a user-authored custom validation rule, preventing exact duplicate (column, rule_type)."""
    cols_info = get_dataset_columns_profile(dataset)
    valid_cols = {c["name"] for c in cols_info["columns"]}
    if column_name not in valid_cols:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Column '{column_name}' does not exist in dataset '{dataset.filename}'.",
        )

    existing = (
        db.query(DatasetValidationRule)
        .filter(
            DatasetValidationRule.dataset_id == dataset.id,
            DatasetValidationRule.user_id == current_user.id,
            DatasetValidationRule.column_name == column_name,
            DatasetValidationRule.rule_type == rule_type,
        )
        .first()
    )
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"A '{rule_type}' rule already exists for column '{column_name}'. "
                f"Edit or delete the existing rule instead of duplicating it."
            ),
        )

    rule = DatasetValidationRule(
        dataset_id=dataset.id,
        user_id=current_user.id,
        column_name=column_name,
        rule_type=rule_type,
        rule_name=(rule_name or f"Custom {rule_type.replace('_', ' ').title()} ({column_name})")[:255],
        rule_definition=rule_definition or {},
        explanation=(explanation or f"User-configured {rule_type} constraint on '{column_name}'."),
        evidence={"authored_by_user": True, "dataset_filename": dataset.filename},
        confidence=1.0,
        suggestion_source="User Custom",
        status=initial_status,
        is_edited=True,
    )
    db.add(rule)
    db.commit()
    db.refresh(rule)
    return rule


def update_dataset_validation_rule(
    dataset: Dataset,
    rule_id: int,
    status_val: Optional[str],
    rule_name: Optional[str],
    rule_definition: Optional[Dict[str, Any]],
    explanation: Optional[str],
    current_user: User,
    db: Session,
) -> DatasetValidationRule:
    """Update status (approve/reject/disable) and/or edit a rule's definition while marking is_edited."""
    rule = (
        db.query(DatasetValidationRule)
        .filter(
            DatasetValidationRule.id == rule_id,
            DatasetValidationRule.dataset_id == dataset.id,
            DatasetValidationRule.user_id == current_user.id,
        )
        .first()
    )
    if rule is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Validation rule not found.",
        )

    edited = False
    if rule_definition is not None:
        rule.rule_definition = rule_definition
        edited = True
    if rule_name is not None:
        rule.rule_name = rule_name[:255]
        edited = True
    if explanation is not None:
        rule.explanation = explanation
        edited = True
    if edited:
        rule.is_edited = True
    if status_val is not None:
        rule.status = status_val

    db.commit()
    db.refresh(rule)
    return rule


def delete_dataset_validation_rule(
    dataset: Dataset,
    rule_id: int,
    current_user: User,
    db: Session,
) -> int:
    rule = (
        db.query(DatasetValidationRule)
        .filter(
            DatasetValidationRule.id == rule_id,
            DatasetValidationRule.dataset_id == dataset.id,
            DatasetValidationRule.user_id == current_user.id,
        )
        .first()
    )
    if rule is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Validation rule not found.",
        )
    db.delete(rule)
    db.commit()
    return rule_id
