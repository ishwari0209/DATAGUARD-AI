from typing import List, Literal, Optional

from fastapi import APIRouter, BackgroundTasks, Body, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy import desc
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, selectinload, sessionmaker

from app.agents.supervisor_agent import initial_agent_states
from app.core.security import get_current_user
from app.database.connection import get_db
from app.models.analysis import (
    AgentFinding,
    AnalysisRun,
    CleanedDatasetExport,
    CorrectionSuggestion,
)
from app.models.dataset import Dataset
from app.models.user import User
from app.schemas.analysis import (
    AgentFindingRead,
    AnalysisResultsResponse,
    AnalysisRunRead,
    AnalysisStartResponse,
    AnalysisStatusResponse,
    AnalyzeDatasetRequest,
    AnomalyActionRequest,
    AnomalyActionResponse,
    AnomalyApplyResponse,
    AnomalyBulkActionRequest,
    AnomalyBulkActionResponse,
    AnomalyBulkItemResult,
    AnomalyRescanResponse,
    ApplyCorrectionsRequest,
    ApplyCorrectionsResponse,
    BulkCorrectionDecisionRequest,
    BulkDecisionResponse,
    ChangeMissingMethodRequest,
    ChangeMissingMethodResponse,
    CleanedExportRead,
    CorrectionDecisionRequest,
    CorrectionDecisionResponse,
    CorrectionSuggestionRead,
    DataQualityScoreRead,
    DuplicateGroupActionRequest,
    DuplicateGroupActionResponse,
    DuplicateRescanResponse,
    InvalidValueActionRequest,
    InvalidValueActionResponse,
    InvalidValueEditSuggestionsResponse,
    InvalidValuesRescanResponse,
    RescanAnomaliesRequest,
    RescanDuplicatesRequest,
    RescanInvalidValuesRequest,
)
from app.services.analysis_service import (
    apply_approved_corrections,
    apply_single_anomaly_correction,
    bulk_set_anomaly_action,
    change_missing_value_method,
    compute_suggestion_counts,
    ensure_anomaly_suggestions_for_run,
    execute_analysis_run,
    get_invalid_value_edit_suggestions,
    is_actionable_suggestion_status,
    record_decision,
    rescan_anomalies_for_run,
    rescan_duplicates_for_run,
    rescan_invalid_values_for_run,
    set_anomaly_action,
    set_duplicate_group_action,
    set_invalid_value_action,
)
from app.services.file_service import resolve_safe_cleaned_path

router = APIRouter(tags=["AI Analysis & Corrections"])


def _get_owned_dataset(dataset_id: int, current_user: User, db: Session) -> Dataset:
    dataset = (
        db.query(Dataset)
        .filter(Dataset.id == dataset_id, Dataset.user_id == current_user.id)
        .first()
    )
    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found.",
        )
    return dataset


def _get_owned_run(run_id: int, current_user: User, db: Session) -> AnalysisRun:
    run = (
        db.query(AnalysisRun)
        .filter(AnalysisRun.id == run_id, AnalysisRun.user_id == current_user.id)
        .first()
    )
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analysis run not found.",
        )
    return run


def _make_session_factory(db: Session):
    """Build a sessionmaker bound to the active request engine (works in prod & pytest overrides)."""
    bind = db.get_bind()
    if hasattr(bind, "engine") and not isinstance(bind, Engine):
        bind = bind.engine
    return sessionmaker(autocommit=False, autoflush=False, bind=bind)


@router.post(
    "/datasets/{dataset_id}/analyze",
    response_model=AnalysisStartResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_dataset_analysis(
    dataset_id: int,
    background_tasks: BackgroundTasks,
    payload: Optional[AnalyzeDatasetRequest] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AnalysisStartResponse:
    """Start the LangGraph multi-agent quality analysis workflow for a user-owned dataset."""
    dataset = _get_owned_dataset(dataset_id, current_user, db)

    run = AnalysisRun(
        dataset_id=dataset.id,
        user_id=current_user.id,
        status="pending",
        current_stage="initializing",
        dataset_version="v1 (Original)",
        run_mode="initial_analysis",
        agent_states=initial_agent_states(),
        summary_report={},
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    duplicate_cols = payload.duplicate_columns if payload else None
    composite_cols = payload.composite_key_columns if payload else None
    sim_threshold = payload.similarity_threshold if payload else 0.85
    anom_thresholds = payload.anomaly_thresholds if payload else None
    val_rules = payload.validation_rules if payload else None
    session_factory = _make_session_factory(db)
    background_tasks.add_task(
        execute_analysis_run,
        run.id,
        session_factory,
        duplicate_cols,
        composite_cols,
        sim_threshold,
        anom_thresholds,
        val_rules,
    )

    return AnalysisStartResponse(
        message="Multi-agent dataset analysis started.",
        run=AnalysisRunRead.model_validate(run),
    )


@router.get("/datasets/{dataset_id}/analyses", response_model=List[AnalysisRunRead])
def list_dataset_analyses(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[AnalysisRunRead]:
    """List analysis runs for a specific user-owned dataset."""
    _get_owned_dataset(dataset_id, current_user, db)
    runs = (
        db.query(AnalysisRun)
        .filter(
            AnalysisRun.dataset_id == dataset_id,
            AnalysisRun.user_id == current_user.id,
        )
        .order_by(desc(AnalysisRun.created_at), desc(AnalysisRun.id))
        .all()
    )
    return [AnalysisRunRead.model_validate(r) for r in runs]


@router.get("/analysis", response_model=List[dict])
def list_user_analyses(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[dict]:
    """List all analysis runs owned by the authenticated user with dataset & score summary."""
    runs = (
        db.query(AnalysisRun)
        .options(
            selectinload(AnalysisRun.dataset),
            selectinload(AnalysisRun.quality_score),
            selectinload(AnalysisRun.suggestions),
        )
        .filter(AnalysisRun.user_id == current_user.id)
        .order_by(desc(AnalysisRun.created_at), desc(AnalysisRun.id))
        .all()
    )
    items = []
    for run in runs:
        ds = run.dataset
        qs = run.quality_score
        pending_count = sum(
            1 for s in run.suggestions if s.status in ("pending", "correction_proposed")
        )
        approved_count = sum(1 for s in run.suggestions if s.status == "approved")
        applied_count = sum(1 for s in run.suggestions if s.status == "applied")
        actionable_count = sum(
            1 for s in run.suggestions if is_actionable_suggestion_status(s.status)
        )
        items.append(
            {
                "run_id": run.id,
                "dataset_id": run.dataset_id,
                "dataset_filename": ds.filename if ds else f"Dataset #{run.dataset_id}",
                "dataset_version": run.dataset_version,
                "run_mode": run.run_mode,
                "status": run.status,
                "current_stage": run.current_stage,
                "total_issues": run.total_issues,
                "affected_rows": run.affected_rows,
                "overall_score": qs.overall_score if qs else None,
                "completeness_score": qs.completeness_score if qs else None,
                "uniqueness_score": qs.uniqueness_score if qs else None,
                "validity_score": qs.validity_score if qs else None,
                "consistency_score": qs.consistency_score if qs else None,
                "pending_suggestions": pending_count,
                "approved_suggestions": approved_count,
                "applied_suggestions": applied_count,
                "actionable_suggestions": actionable_count,
                "created_at": run.created_at.isoformat(),
                "completed_at": run.completed_at.isoformat() if run.completed_at else None,
            }
        )
    return items


@router.get("/analysis/{run_id}/status", response_model=AnalysisStatusResponse)
def get_analysis_status(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AnalysisStatusResponse:
    """Poll real-time multi-agent stage and agent status for an analysis run."""
    run = _get_owned_run(run_id, current_user, db)
    return AnalysisStatusResponse(
        run_id=run.id,
        dataset_id=run.dataset_id,
        status=run.status,
        current_stage=run.current_stage,
        agent_states=run.agent_states or {},
        total_issues=run.total_issues,
        affected_rows=run.affected_rows,
        error_message=run.error_message,
        started_at=run.started_at,
        completed_at=run.completed_at,
    )


@router.get("/analysis/{run_id}/results", response_model=AnalysisResultsResponse)
def get_analysis_results(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AnalysisResultsResponse:
    """Return full combined analysis results, quality score, findings, and correction suggestions."""
    run = _get_owned_run(run_id, current_user, db)
    dataset = _get_owned_dataset(run.dataset_id, current_user, db)
    quality_score = run.quality_score

    ensure_anomaly_suggestions_for_run(run, db)
    findings = (
        db.query(AgentFinding)
        .filter(AgentFinding.analysis_run_id == run.id)
        .order_by(AgentFinding.id.asc())
        .all()
    )
    suggestions = (
        db.query(CorrectionSuggestion)
        .filter(CorrectionSuggestion.analysis_run_id == run.id)
        .order_by(CorrectionSuggestion.id.asc())
        .all()
    )
    exports = (
        db.query(CleanedDatasetExport)
        .filter(CleanedDatasetExport.analysis_run_id == run.id)
        .order_by(desc(CleanedDatasetExport.created_at))
        .all()
    )

    suggestion_counts = compute_suggestion_counts(suggestions)

    return AnalysisResultsResponse(
        run=AnalysisRunRead.model_validate(run),
        dataset_filename=dataset.filename,
        dataset_rows=dataset.total_rows,
        dataset_columns=dataset.total_columns,
        quality_score=(
            DataQualityScoreRead.model_validate(quality_score)
            if quality_score
            else None
        ),
        findings=[AgentFindingRead.model_validate(f) for f in findings],
        suggestions=[CorrectionSuggestionRead.model_validate(s) for s in suggestions],
        suggestion_counts=suggestion_counts,
        summary_report=run.summary_report or {},
        cleaned_exports=[CleanedExportRead.model_validate(e) for e in exports],
    )


@router.get("/analysis/{run_id}/findings", response_model=List[AgentFindingRead])
def get_agent_findings(
    run_id: int,
    agent_name: Optional[str] = Query(default=None),
    severity: Optional[Literal["Critical", "High", "Medium", "Low"]] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[AgentFindingRead]:
    """Fetch agent-specific findings for an analysis run."""
    run = _get_owned_run(run_id, current_user, db)
    ensure_anomaly_suggestions_for_run(run, db)
    query = db.query(AgentFinding).filter(AgentFinding.analysis_run_id == run.id)
    if agent_name:
        query = query.filter(AgentFinding.agent_name == agent_name)
    if severity:
        query = query.filter(AgentFinding.severity == severity)
    findings = query.order_by(AgentFinding.id.asc()).all()
    return [AgentFindingRead.model_validate(f) for f in findings]


@router.get("/analysis/{run_id}/suggestions", response_model=List[CorrectionSuggestionRead])
def get_correction_suggestions(
    run_id: int,
    status_filter: Optional[
        Literal[
            "pending",
            "verified",
            "verified_legitimate",
            "dismissed",
            "correction_proposed",
            "approved",
            "rejected",
            "applied",
        ]
    ] = Query(default=None, alias="status"),
    category: Optional[str] = Query(default=None),
    severity: Optional[Literal["Critical", "High", "Medium", "Low"]] = Query(default=None),
    column_name: Optional[str] = Query(default=None),
    agent_source: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[CorrectionSuggestionRead]:
    """Fetch correction suggestions for a user-owned analysis run with category, status, severity, column, and agent filters."""
    run = _get_owned_run(run_id, current_user, db)
    ensure_anomaly_suggestions_for_run(run, db)
    query = db.query(CorrectionSuggestion).filter(
        CorrectionSuggestion.analysis_run_id == run.id
    )
    if status_filter:
        if status_filter in ("verified", "verified_legitimate"):
            query = query.filter(CorrectionSuggestion.status.in_(["verified", "verified_legitimate"]))
        else:
            query = query.filter(CorrectionSuggestion.status == status_filter)
    if category:
        query = query.filter(CorrectionSuggestion.issue_category == category)
    if severity:
        query = query.filter(CorrectionSuggestion.severity == severity)
    if column_name:
        query = query.filter(CorrectionSuggestion.target_column == column_name)
    if agent_source:
        query = query.filter(CorrectionSuggestion.agent_source == agent_source)
    items = query.order_by(CorrectionSuggestion.id.asc()).all()
    return [CorrectionSuggestionRead.model_validate(s) for s in items]


@router.post("/suggestions/{suggestion_id}/decision", response_model=CorrectionDecisionResponse)
def decide_correction_suggestion(
    suggestion_id: int,
    payload: CorrectionDecisionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CorrectionDecisionResponse:
    """Approve or reject an individual correction suggestion."""
    suggestion = (
        db.query(CorrectionSuggestion)
        .join(AnalysisRun, CorrectionSuggestion.analysis_run_id == AnalysisRun.id)
        .filter(
            CorrectionSuggestion.id == suggestion_id,
            AnalysisRun.user_id == current_user.id,
        )
        .first()
    )
    if suggestion is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Correction suggestion not found.",
        )

    updated = record_decision(
        suggestion=suggestion,
        current_user=current_user,
        decision=payload.decision,
        notes=payload.notes,
        db=db,
    )
    return CorrectionDecisionResponse(
        message=f"Suggestion {payload.decision}.",
        suggestion=CorrectionSuggestionRead.model_validate(updated),
    )


@router.post("/analysis/{run_id}/suggestions/bulk-decision", response_model=BulkDecisionResponse)
def bulk_decide_suggestions(
    run_id: int,
    payload: BulkCorrectionDecisionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BulkDecisionResponse:
    """Approve or reject multiple suggestions in a single user-owned analysis run."""
    run = _get_owned_run(run_id, current_user, db)
    suggestions = (
        db.query(CorrectionSuggestion)
        .filter(
            CorrectionSuggestion.analysis_run_id == run.id,
            CorrectionSuggestion.id.in_(payload.suggestion_ids),
            CorrectionSuggestion.status != "applied",
        )
        .all()
    )
    updated_list = []
    for s in suggestions:
        updated_list.append(
            record_decision(
                suggestion=s,
                current_user=current_user,
                decision=payload.decision,
                notes=payload.notes,
                db=db,
            )
        )

    return BulkDecisionResponse(
        message=f"Updated {len(updated_list)} suggestion(s) as {payload.decision}.",
        updated_count=len(updated_list),
        suggestions=[CorrectionSuggestionRead.model_validate(s) for s in updated_list],
    )


@router.post(
    "/analysis/{run_id}/missing-values/change-method",
    response_model=ChangeMissingMethodResponse,
)
def update_missing_value_method(
    run_id: int,
    payload: ChangeMissingMethodRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ChangeMissingMethodResponse:
    """
    Allow users to switch the remediation strategy for a column's missing-value
    suggestions before approving and applying corrections.
    """
    run = _get_owned_run(run_id, current_user, db)
    dataset = _get_owned_dataset(run.dataset_id, current_user, db)
    quality_score = run.quality_score
    result = change_missing_value_method(
        run=run,
        dataset=dataset,
        column_name=payload.column_name,
        method_key=payload.method_key,
        db=db,
    )
    outcome = result["outcome"]
    updated = result["suggestions"]
    return ChangeMissingMethodResponse(
        message=f"Updated '{payload.column_name}' missing-value strategy to {outcome['strategy']}.",
        column_name=payload.column_name,
        method_key=outcome["method_key"],
        strategy=outcome["strategy"],
        updated_count=len(updated),
        suggestions=[CorrectionSuggestionRead.model_validate(s) for s in updated],
    )


@router.post("/analysis/{run_id}/duplicates/rescan", response_model=DuplicateRescanResponse)
def rescan_run_duplicates(
    run_id: int,
    payload: RescanDuplicatesRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DuplicateRescanResponse:
    """Re-run key-based, composite-key, and RapidFuzz duplicate detection with custom configuration."""
    run = _get_owned_run(run_id, current_user, db)
    dataset = _get_owned_dataset(run.dataset_id, current_user, db)
    quality_score = run.quality_score
    result = rescan_duplicates_for_run(
        run=run,
        dataset=dataset,
        key_columns=payload.key_columns,
        composite_key_columns=payload.composite_key_columns,
        similarity_threshold=payload.similarity_threshold,
        db=db,
    )
    return DuplicateRescanResponse(
        message=f"Duplicate scan updated ({result['duplicate_overview'].get('total_duplicate_groups', 0)} group(s) detected).",
        duplicate_overview=result["duplicate_overview"],
        suggestions=[CorrectionSuggestionRead.model_validate(s) for s in result["suggestions"]],
    )


@router.post("/analysis/{run_id}/anomalies/rescan", response_model=AnomalyRescanResponse)
def rescan_run_anomalies(
    run_id: int,
    payload: RescanAnomaliesRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AnomalyRescanResponse:
    """Re-run Adaptive Anomaly Detection with user-configured statistical thresholds."""
    run = _get_owned_run(run_id, current_user, db)
    dataset = _get_owned_dataset(run.dataset_id, current_user, db)
    quality_score = run.quality_score
    thresholds = {
        "symmetric_skew_max": payload.symmetric_skew_max,
        "strong_skew_min": payload.strong_skew_min,
        "heavy_tail_kurtosis_min": payload.heavy_tail_kurtosis_min,
        "z_score_threshold": payload.z_score_threshold,
        "modified_z_threshold": payload.modified_z_threshold,
        "iqr_multiplier": payload.iqr_multiplier,
    }
    result = rescan_anomalies_for_run(
        run=run,
        dataset=dataset,
        thresholds=thresholds,
        contamination=payload.contamination,
        db=db,
    )
    return AnomalyRescanResponse(
        message=f"Adaptive anomaly scan updated ({result['anomaly_overview'].get('anomaly_count', 0)} outlier(s) flagged).",
        anomaly_overview=result["anomaly_overview"],
        anomaly_model_config=result["anomaly_model_config"],
        suggestions=[CorrectionSuggestionRead.model_validate(s) for s in result["suggestions"]],
    )


@router.post(
    "/analysis/{run_id}/anomalies/{suggestion_id}/action",
    response_model=AnomalyActionResponse,
)
def choose_anomaly_action(
    run_id: int,
    suggestion_id: int,
    payload: AnomalyActionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AnomalyActionResponse:
    """
    Perform a separated anomaly review action:
    - verify_keep -> verified (value unchanged)
    - dismiss -> dismissed (false positive, value unchanged)
    - propose_correction -> validates human replacement against column dtype & rules -> correction_proposed
    - approve_correction -> explicit approval -> approved
    """
    run = _get_owned_run(run_id, current_user, db)
    dataset = _get_owned_dataset(run.dataset_id, current_user, db)
    quality_score = run.quality_score
    updated, msg = set_anomaly_action(
        run=run,
        dataset=dataset,
        suggestion_id=suggestion_id,
        action=payload.action,
        replacement_value=payload.replacement_value,
        notes=payload.notes,
        current_user=current_user,
        db=db,
    )
    return AnomalyActionResponse(
        message=msg,
        suggestion=CorrectionSuggestionRead.model_validate(updated),
    )


@router.post(
    "/analysis/{run_id}/anomalies/{suggestion_id}/apply",
    response_model=AnomalyApplyResponse,
)
def apply_anomaly_correction_endpoint(
    run_id: int,
    suggestion_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AnomalyApplyResponse:
    """Apply an explicitly approved anomaly replacement correction to a cleaned dataset export."""
    run = _get_owned_run(run_id, current_user, db)
    dataset = _get_owned_dataset(run.dataset_id, current_user, db)
    quality_score = run.quality_score
    updated_sugg, export_record = apply_single_anomaly_correction(
        run=run,
        dataset=dataset,
        suggestion_id=suggestion_id,
        current_user=current_user,
        db=db,
    )
    return AnomalyApplyResponse(
        message=f"Applied approved anomaly correction to '{export_record.filename}'.",
        suggestion=CorrectionSuggestionRead.model_validate(updated_sugg),
        cleaned_export=CleanedExportRead.model_validate(export_record),
    )


@router.post(
    "/analysis/{run_id}/anomalies/bulk-action",
    response_model=AnomalyBulkActionResponse,
)
def bulk_anomaly_action_endpoint(
    run_id: int,
    payload: AnomalyBulkActionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AnomalyBulkActionResponse:
    """
    Bulk Verify & Keep Value ('verify_keep') or Dismiss Alert ('dismiss') for selected
    pending anomaly findings in an analysis run without deleting rows or modifying original files.
    """
    run = _get_owned_run(run_id, current_user, db)
    dataset = _get_owned_dataset(run.dataset_id, current_user, db)
    quality_score = run.quality_score
    result = bulk_set_anomaly_action(
        run=run,
        dataset=dataset,
        suggestion_ids=payload.suggestion_ids,
        action=payload.action,
        notes=payload.notes,
        current_user=current_user,
        db=db,
    )
    return AnomalyBulkActionResponse(
        message=result["message"],
        action=result["action"],
        succeeded_count=result["succeeded_count"],
        failed_count=result["failed_count"],
        results=[AnomalyBulkItemResult(**r) for r in result["results"]],
        suggestions=[CorrectionSuggestionRead.model_validate(s) for s in result["suggestions"]],
    )


@router.post("/analysis/{run_id}/invalid-values/rescan", response_model=InvalidValuesRescanResponse)
def rescan_run_invalid_values(
    run_id: int,
    payload: RescanInvalidValuesRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InvalidValuesRescanResponse:
    """Re-run Invalid Value Agent with configurable range, format, domain, cross-column, and reference rules."""
    run = _get_owned_run(run_id, current_user, db)
    dataset = _get_owned_dataset(run.dataset_id, current_user, db)
    quality_score = run.quality_score
    result = rescan_invalid_values_for_run(
        run=run,
        dataset=dataset,
        validation_rules=payload.validation_rules,
        db=db,
    )
    return InvalidValuesRescanResponse(
        message=f"Validation scan updated ({result['invalid_overview'].get('total_invalid_values', 0)} invalid value(s) detected).",
        invalid_overview=result["invalid_overview"],
        suggestions=[CorrectionSuggestionRead.model_validate(s) for s in result["suggestions"]],
    )


@router.get(
    "/analysis/{run_id}/invalid-values/{suggestion_id}/edit-suggestions",
    response_model=InvalidValueEditSuggestionsResponse,
)
def fetch_invalid_value_edit_suggestions(
    run_id: int,
    suggestion_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InvalidValueEditSuggestionsResponse:
    """Analyze row context, linked records, and reference rules to suggest verified/evidence-backed values."""
    run = _get_owned_run(run_id, current_user, db)
    dataset = _get_owned_dataset(run.dataset_id, current_user, db)
    quality_score = run.quality_score
    payload = get_invalid_value_edit_suggestions(
        run=run,
        dataset=dataset,
        suggestion_id=suggestion_id,
        db=db,
    )
    return InvalidValueEditSuggestionsResponse(**payload)


@router.post(
    "/analysis/{run_id}/invalid-values/{suggestion_id}/action",
    response_model=InvalidValueActionResponse,
)
def choose_invalid_value_action(
    run_id: int,
    suggestion_id: int,
    payload: InvalidValueActionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InvalidValueActionResponse:
    """Propose/validate/approve replacement value, set to missing, remove record, flag manual review, or reject."""
    run = _get_owned_run(run_id, current_user, db)
    dataset = _get_owned_dataset(run.dataset_id, current_user, db)
    quality_score = run.quality_score
    updated = set_invalid_value_action(
        run=run,
        suggestion_id=suggestion_id,
        action=payload.action,
        custom_value=payload.custom_value,
        notes=payload.notes,
        current_user=current_user,
        db=db,
        dataset=dataset,
        target_column_override=payload.target_column_override,
        suggestion_source=payload.suggestion_source,
        trust_tier=payload.trust_tier,
        selected_reason=payload.selected_reason,
    )
    return InvalidValueActionResponse(
        message=f"Updated invalid-value correction to '{updated.strategy}'.",
        suggestion=CorrectionSuggestionRead.model_validate(updated),
    )


@router.post(
    "/analysis/{run_id}/duplicates/{group_id}/action",
    response_model=DuplicateGroupActionResponse,
)
def choose_duplicate_group_action(
    run_id: int,
    group_id: str,
    payload: DuplicateGroupActionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DuplicateGroupActionResponse:
    """Select Keep One, Merge Complementary, Keep All, Mark Not Duplicate, or Manual Review for a duplicate group."""
    run = _get_owned_run(run_id, current_user, db)
    dataset = _get_owned_dataset(run.dataset_id, current_user, db)
    quality_score = run.quality_score
    updated = set_duplicate_group_action(
        run=run,
        dataset=dataset,
        group_id=group_id,
        action=payload.action,
        primary_row=payload.primary_row,
        notes=payload.notes,
        current_user=current_user,
        db=db,
    )
    return DuplicateGroupActionResponse(
        message=f"Updated duplicate group '{group_id}' action to {updated.strategy}.",
        group_id=group_id,
        action=updated.action_type,
        suggestion=CorrectionSuggestionRead.model_validate(updated),
    )


@router.post("/analysis/{run_id}/apply-corrections", response_model=ApplyCorrectionsResponse)
def apply_corrections_to_cleaned_dataset(
    run_id: int,
    payload: Optional[ApplyCorrectionsRequest] = Body(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ApplyCorrectionsResponse:
    """
    Apply user-approved corrections onto a separate cleaned dataset export.
    When `include_anomaly_reviews=True`, also updates the active cleaned export and
    Post-Correction Validation Report with verified/dismissed anomaly review decisions
    without counting verification or dismissal as applied corrections.
    Original uploaded files remain immutable.
    """
    run = _get_owned_run(run_id, current_user, db)
    dataset = _get_owned_dataset(run.dataset_id, current_user, db)
    quality_score = run.quality_score
    include_reviews = bool(payload.include_anomaly_reviews) if payload else False
    export_record = apply_approved_corrections(
        run=run,
        dataset=dataset,
        current_user=current_user,
        db=db,
        include_anomaly_reviews=include_reviews,
    )
    batch_applied = int((export_record.validation_report or {}).get("last_batch_applied_count", export_record.applied_corrections_count))
    if batch_applied == 0 and include_reviews:
        msg = (
            f"Updated '{export_record.filename}' and Post-Correction Validation Report "
            f"with anomaly review decisions."
        )
    else:
        msg = f"Applied {export_record.applied_corrections_count} approved correction(s) to '{export_record.filename}'."
    return ApplyCorrectionsResponse(
        message=msg,
        cleaned_export=CleanedExportRead.model_validate(export_record),
    )


@router.post(
    "/analysis/{run_id}/reanalyze-cleaned",
    response_model=AnalysisStartResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def reanalyze_cleaned_dataset(
    run_id: int,
    background_tasks: BackgroundTasks,
    export_id: Optional[int] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AnalysisStartResponse:
    """
    Explicitly re-analyze a generated cleaned dataset export on user request.
    Carries forward correction history to prevent cascading suggestions.
    """
    parent_run = _get_owned_run(run_id, current_user, db)
    dataset = _get_owned_dataset(parent_run.dataset_id, current_user, db)

    query = db.query(CleanedDatasetExport).filter(
        CleanedDatasetExport.analysis_run_id == parent_run.id,
        CleanedDatasetExport.user_id == current_user.id,
    )
    if export_id is not None:
        query = query.filter(CleanedDatasetExport.id == export_id)
    export_rec = query.order_by(desc(CleanedDatasetExport.created_at)).first()

    if export_rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No cleaned dataset export found to re-analyze.",
        )

    version_label = (export_rec.validation_report or {}).get(
        "dataset_version", f"Cleaned ({export_rec.filename})"
    )

    carried_history = list(parent_run.corrected_cells_history or [])
    existing_anom_hist = {
        (e.get("row_number"), e.get("column"), e.get("action_type"))
        for e in carried_history
        if e.get("action_type") in ("anomaly_verified", "anomaly_dismissed")
    }
    resolved_anomalies = (
        db.query(CorrectionSuggestion)
        .filter(
            CorrectionSuggestion.analysis_run_id == parent_run.id,
            CorrectionSuggestion.issue_category == "statistical_anomaly",
            CorrectionSuggestion.status.in_(["verified", "verified_legitimate", "dismissed"]),
        )
        .all()
    )
    for anom_s in resolved_anomalies:
        is_ver = anom_s.status in ("verified", "verified_legitimate")
        act_label = "anomaly_verified" if is_ver else "anomaly_dismissed"
        key = (anom_s.row_number, anom_s.target_column, act_label)
        if key not in existing_anom_hist:
            ev = dict(anom_s.evidence or {})
            v_meta = dict(ev.get("verification_metadata") or {})
            carried_history.append(
                {
                    "suggestion_id": anom_s.id,
                    "finding_id": v_meta.get("finding_id"),
                    "dataset_id": dataset.id,
                    "analysis_run_id": parent_run.id,
                    "row_number": anom_s.row_number,
                    "column": anom_s.target_column,
                    "action_type": act_label,
                    "review_status": "verified_legitimate" if is_ver else "dismissed",
                    "original": anom_s.original_value,
                    "applied": anom_s.original_value,
                    "rule_context_hash": v_meta.get("rule_context_hash"),
                }
            )
            existing_anom_hist.add(key)

    new_run = AnalysisRun(
        dataset_id=dataset.id,
        user_id=current_user.id,
        status="pending",
        current_stage="initializing",
        dataset_version=version_label,
        run_mode="explicit_reanalysis",
        source_export_id=export_rec.id,
        parent_run_id=parent_run.id,
        corrected_cells_history=carried_history,
        agent_states=initial_agent_states(),
        summary_report={},
    )
    db.add(new_run)
    db.commit()
    db.refresh(new_run)

    session_factory = _make_session_factory(db)
    background_tasks.add_task(
        execute_analysis_run,
        new_run.id,
        session_factory,
        None,
    )

    return AnalysisStartResponse(
        message=f"Explicit re-analysis started on {version_label}.",
        run=AnalysisRunRead.model_validate(new_run),
    )


@router.get("/analysis/{run_id}/cleaned/download")
def download_cleaned_dataset(
    run_id: int,
    export_id: Optional[int] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Download the separate cleaned CSV/XLSX file generated from approved corrections."""
    run = _get_owned_run(run_id, current_user, db)
    query = db.query(CleanedDatasetExport).filter(
        CleanedDatasetExport.analysis_run_id == run.id,
        CleanedDatasetExport.user_id == current_user.id,
    )
    if export_id is not None:
        query = query.filter(CleanedDatasetExport.id == export_id)
    export_record = query.order_by(desc(CleanedDatasetExport.created_at)).first()

    if export_record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No cleaned dataset export found for this analysis run.",
        )

    file_path = resolve_safe_cleaned_path(export_record.stored_filename)
    if not file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Cleaned dataset file is no longer present on server.",
        )

    media_type = (
        "text/csv"
        if export_record.file_type == "csv"
        else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    export_filename = export_record.filename
    db.rollback()
    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        filename=export_filename,
    )
