"""Authenticated API routes for Conversational Data Quality Management Pipeline."""

from __future__ import annotations

import math
from typing import Optional

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from sqlalchemy import desc, or_
from sqlalchemy.orm import Session

from app.agents.conversational.conversational_supervisor import (
    CONVERSATION_NEW_AGENTS,
    CONVERSATION_REUSED_TEXT_AGENTS,
    initial_conversation_agent_states,
)
from app.core.security import get_current_user
from app.database.connection import get_db
from app.models.conversation_dataset import (
    ConversationAnalysisRun,
    ConversationCleanedExport,
    ConversationCorrectionDecision,
    ConversationCorrectionSuggestion,
    ConversationDataset,
    ConversationQualityIssue,
)
from app.models.user import User
from app.schemas.conversation_dataset import (
    ConversationAnalysisConfigRequest,
    ConversationAnalysisResultsResponse,
    ConversationAnalysisRunResponse,
    ConversationApplyCorrectionsResponse,
    ConversationBulkDecisionRequest,
    ConversationBulkDecisionResponse,
    ConversationCleanedExportResponse,
    ConversationColumnConfigRequest,
    ConversationCorrectionDecisionLogRead,
    ConversationCorrectionDecisionRequest,
    ConversationCorrectionDecisionResponse,
    ConversationCorrectionHistoryResponse,
    ConversationCorrectionSuggestionResponse,
    ConversationDatasetListResponse,
    ConversationDatasetPreviewResponse,
    ConversationDatasetResponse,
    ConversationQualityIssueResponse,
    ConversationRecordPreview,
    ConversationStatsResponse,
    ConversationUndoRequest,
    ConversationUndoResponse,
)
from app.services.conversation_analysis_service import (
    CONVERSATION_MEDIA_TYPES,
    apply_approved_conversation_corrections,
    bulk_decide_conversation_suggestions,
    compute_conversation_suggestion_counts,
    decide_conversation_suggestion,
    execute_conversation_analysis_run,
    make_conversation_session_factory,
    undo_conversation_corrections,
)
from app.services.conversation_preprocessing import (
    PreprocessedConversationDataset,
    preprocess_conversation_bytes,
    preprocess_conversation_file,
    validate_conversation_upload,
)
from app.services.file_service import (
    delete_cleaned_file,
    delete_conversation_file,
    resolve_safe_cleaned_path,
    resolve_safe_conversation_path,
    save_conversation_file,
)
from app.utils.validators import DatasetValidationError, sanitize_display_filename

router = APIRouter(tags=["Conversational Datasets & Analysis"])


def _get_owned_conv_dataset(
    db: Session, dataset_id: int, current_user: User
) -> ConversationDataset:
    ds = (
        db.query(ConversationDataset)
        .filter(
            ConversationDataset.id == dataset_id,
            ConversationDataset.user_id == current_user.id,
        )
        .first()
    )
    if not ds:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversational dataset not found.")
    return ds


def _get_owned_conv_run(
    db: Session, run_id: int, current_user: User
) -> ConversationAnalysisRun:
    run = (
        db.query(ConversationAnalysisRun)
        .filter(
            ConversationAnalysisRun.id == run_id,
            ConversationAnalysisRun.user_id == current_user.id,
        )
        .first()
    )
    if not run:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversational analysis run not found.")
    return run


def _to_dataset_response(db: Session, ds: ConversationDataset) -> ConversationDatasetResponse:
    latest_run = (
        db.query(ConversationAnalysisRun.id, ConversationAnalysisRun.status)
        .filter(ConversationAnalysisRun.conversation_dataset_id == ds.id)
        .order_by(ConversationAnalysisRun.created_at.desc(), ConversationAnalysisRun.id.desc())
        .first()
    )
    payload = ConversationDatasetResponse.model_validate(ds)
    if latest_run:
        payload.latest_run_id = latest_run[0]
        payload.latest_run_status = latest_run[1]
    return payload


def _build_record_previews(
    preprocessed: PreprocessedConversationDataset, limit: int
) -> list[ConversationRecordPreview]:
    return [
        ConversationRecordPreview(
            record_id=rec.record_id,
            row_number=rec.row_number,
            conversation_id=rec.conversation_id,
            turn_number=rec.turn_number,
            speaker_role=rec.speaker_role,
            message=rec.message,
            timestamp=rec.timestamp,
            is_empty_message=rec.is_empty_message,
            is_malformed=rec.is_malformed,
            raw_record=rec.raw_record,
        )
        for rec in preprocessed.records[:limit]
    ]


@router.post(
    "/conversation-datasets/upload",
    response_model=ConversationDatasetResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_conversation_dataset(
    file: UploadFile = File(...),
    selected_conversation_column: Optional[str] = Form(default=None),
    selected_turn_column: Optional[str] = Form(default=None),
    selected_speaker_column: Optional[str] = Form(default=None),
    selected_message_column: Optional[str] = Form(default=None),
    selected_timestamp_column: Optional[str] = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    content = await file.read()
    display_name = sanitize_display_filename(file.filename)
    try:
        ext = validate_conversation_upload(display_name, file.content_type, content)
        preprocessed = preprocess_conversation_bytes(
            raw_bytes=content,
            file_type=ext,
            selected_conversation_column=selected_conversation_column,
            selected_turn_column=selected_turn_column,
            selected_speaker_column=selected_speaker_column,
            selected_message_column=selected_message_column,
            selected_timestamp_column=selected_timestamp_column,
        )
    except DatasetValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    stored_filename, _ = save_conversation_file(content, ext)
    mime_type = str(file.content_type or CONVERSATION_MEDIA_TYPES.get(ext, "text/plain"))[:128]
    ds = ConversationDataset(
        user_id=current_user.id,
        filename=display_name,
        stored_filename=stored_filename,
        file_type=ext,
        mime_type=mime_type,
        file_size=len(content),
        detected_encoding=preprocessed.detected_encoding[:64],
        has_bom=preprocessed.has_bom,
        encoding_issues=preprocessed.encoding_issues,
        available_columns=preprocessed.available_columns,
        selected_conversation_column=preprocessed.selected_conversation_column,
        selected_turn_column=preprocessed.selected_turn_column,
        selected_speaker_column=preprocessed.selected_speaker_column,
        selected_message_column=preprocessed.selected_message_column,
        selected_timestamp_column=preprocessed.selected_timestamp_column,
        total_records=len(preprocessed.records),
        total_conversations=preprocessed.conversation_stats.get("total_conversations", 0),
        empty_messages=preprocessed.conversation_stats.get("empty_messages", 0),
        malformed_records=len(preprocessed.malformed_records),
        conversation_stats=preprocessed.conversation_stats,
    )
    try:
        db.add(ds)
        db.commit()
        db.refresh(ds)
    except Exception as exc:
        db.rollback()
        delete_conversation_file(stored_filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist conversational dataset.",
        ) from exc
    return _to_dataset_response(db, ds)


@router.get("/conversation-datasets", response_model=ConversationDatasetListResponse)
def list_conversation_datasets(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(ConversationDataset)
        .filter(ConversationDataset.user_id == current_user.id)
        .order_by(ConversationDataset.created_at.desc(), ConversationDataset.id.desc())
        .all()
    )
    return ConversationDatasetListResponse(
        datasets=[_to_dataset_response(db, d) for d in rows],
        total=len(rows),
    )


@router.get("/conversation-datasets/{dataset_id}", response_model=ConversationDatasetResponse)
def get_conversation_dataset(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = _get_owned_conv_dataset(db, dataset_id, current_user)
    return _to_dataset_response(db, ds)


@router.get("/conversation-datasets/{dataset_id}/preview", response_model=ConversationDatasetPreviewResponse)
def preview_conversation_dataset(
    dataset_id: int,
    limit: int = Query(default=25, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = _get_owned_conv_dataset(db, dataset_id, current_user)
    file_path = resolve_safe_conversation_path(ds.stored_filename)
    preprocessed = preprocess_conversation_file(
        file_path=file_path,
        file_type=ds.file_type,
        selected_conversation_column=ds.selected_conversation_column,
        selected_turn_column=ds.selected_turn_column,
        selected_speaker_column=ds.selected_speaker_column,
        selected_message_column=ds.selected_message_column,
        selected_timestamp_column=ds.selected_timestamp_column,
    )
    return ConversationDatasetPreviewResponse(
        dataset=_to_dataset_response(db, ds),
        stats=ConversationStatsResponse(**preprocessed.conversation_stats),
        sample_records=_build_record_previews(preprocessed, limit),
        malformed_samples=preprocessed.malformed_records[:20],
    )


@router.patch("/conversation-datasets/{dataset_id}/columns", response_model=ConversationDatasetResponse)
def configure_conversation_columns(
    dataset_id: int,
    payload: ConversationColumnConfigRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = _get_owned_conv_dataset(db, dataset_id, current_user)
    file_path = resolve_safe_conversation_path(ds.stored_filename)
    try:
        preprocessed = preprocess_conversation_file(
            file_path=file_path,
            file_type=ds.file_type,
            selected_conversation_column=(
                payload.selected_conversation_column
                if payload.selected_conversation_column is not None
                else ds.selected_conversation_column
            ),
            selected_turn_column=(
                payload.selected_turn_column
                if payload.selected_turn_column is not None
                else ds.selected_turn_column
            ),
            selected_speaker_column=(
                payload.selected_speaker_column
                if payload.selected_speaker_column is not None
                else ds.selected_speaker_column
            ),
            selected_message_column=(
                payload.selected_message_column
                if payload.selected_message_column is not None
                else ds.selected_message_column
            ),
            selected_timestamp_column=(
                payload.selected_timestamp_column
                if payload.selected_timestamp_column is not None
                else ds.selected_timestamp_column
            ),
        )
    except DatasetValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    ds.selected_conversation_column = preprocessed.selected_conversation_column
    ds.selected_turn_column = preprocessed.selected_turn_column
    ds.selected_speaker_column = preprocessed.selected_speaker_column
    ds.selected_message_column = preprocessed.selected_message_column
    ds.selected_timestamp_column = preprocessed.selected_timestamp_column
    ds.total_records = len(preprocessed.records)
    ds.total_conversations = preprocessed.conversation_stats.get("total_conversations", 0)
    ds.empty_messages = preprocessed.conversation_stats.get("empty_messages", 0)
    ds.conversation_stats = preprocessed.conversation_stats
    db.commit()
    db.refresh(ds)
    return _to_dataset_response(db, ds)


@router.delete("/conversation-datasets/{dataset_id}")
def delete_conversation_dataset_endpoint(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = _get_owned_conv_dataset(db, dataset_id, current_user)
    stored_filename = ds.stored_filename
    export_files = [
        exp.stored_filename
        for run in ds.analysis_runs
        for exp in run.cleaned_exports
    ]
    db.delete(ds)
    db.commit()
    delete_conversation_file(stored_filename)
    for sf_name in export_files:
        delete_cleaned_file(sf_name)
    return {"message": f"Conversational dataset '{ds.filename}' deleted.", "dataset_id": dataset_id}


@router.post(
    "/conversation-datasets/{dataset_id}/analyze",
    response_model=ConversationAnalysisRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_conversation_analysis(
    dataset_id: int,
    background_tasks: BackgroundTasks,
    config: Optional[ConversationAnalysisConfigRequest] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = _get_owned_conv_dataset(db, dataset_id, current_user)
    cfg = config.model_dump() if config else {}

    conv_col = cfg.get("conversation_column") if cfg.get("conversation_column") is not None else ds.selected_conversation_column
    turn_col = cfg.get("turn_column") if cfg.get("turn_column") is not None else ds.selected_turn_column
    speaker_col = cfg.get("speaker_column") if cfg.get("speaker_column") is not None else ds.selected_speaker_column
    msg_col = cfg.get("message_column") or ds.selected_message_column or "message"
    ts_col = cfg.get("timestamp_column") if cfg.get("timestamp_column") is not None else ds.selected_timestamp_column

    run = ConversationAnalysisRun(
        conversation_dataset_id=ds.id,
        user_id=current_user.id,
        conversation_column=conv_col,
        turn_column=turn_col,
        speaker_column=speaker_col,
        message_column=msg_col,
        timestamp_column=ts_col,
        config=cfg,
        status="pending",
        current_stage="queued",
        agent_states=initial_conversation_agent_states(total_records=ds.total_records),
        total_records=ds.total_records,
        total_conversations=ds.total_conversations,
        total_issues=0,
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    session_factory = make_conversation_session_factory(db)
    background_tasks.add_task(execute_conversation_analysis_run, run.id, session_factory)
    return ConversationAnalysisRunResponse.model_validate(run)


@router.post(
    "/conversation-analysis/{run_id}/retry",
    response_model=ConversationAnalysisRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def retry_conversation_analysis(
    run_id: int,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Retry a failed conversational analysis run cleanly using the same dataset & config."""
    prev_run = _get_owned_conv_run(db, run_id, current_user)
    ds = _get_owned_conv_dataset(db, prev_run.conversation_dataset_id, current_user)

    new_run = ConversationAnalysisRun(
        conversation_dataset_id=ds.id,
        user_id=current_user.id,
        conversation_column=prev_run.conversation_column,
        turn_column=prev_run.turn_column,
        speaker_column=prev_run.speaker_column,
        message_column=prev_run.message_column,
        timestamp_column=prev_run.timestamp_column,
        config=dict(prev_run.config or {}),
        status="pending",
        current_stage="queued",
        agent_states=initial_conversation_agent_states(total_records=ds.total_records),
        total_records=ds.total_records,
        total_conversations=ds.total_conversations,
        total_issues=0,
    )
    db.add(new_run)
    db.commit()
    db.refresh(new_run)

    session_factory = make_conversation_session_factory(db)
    background_tasks.add_task(execute_conversation_analysis_run, new_run.id, session_factory)
    return ConversationAnalysisRunResponse.model_validate(new_run)


@router.get("/conversation-analysis/{run_id}/status", response_model=ConversationAnalysisRunResponse)
def get_conversation_analysis_status(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_conv_run(db, run_id, current_user)
    return ConversationAnalysisRunResponse.model_validate(run)


@router.get("/conversation-analysis/{run_id}/results", response_model=ConversationAnalysisResultsResponse)
def get_conversation_analysis_results(
    run_id: int,
    category: Optional[str] = Query(default=None),
    issue_type: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
    correction_status: Optional[str] = Query(default=None),
    conversation_id: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=15, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_conv_run(db, run_id, current_user)
    ds = _get_owned_conv_dataset(db, run.conversation_dataset_id, current_user)

    q = db.query(ConversationQualityIssue).filter(
        ConversationQualityIssue.conversation_analysis_run_id == run.id
    )
    if category and category != "all":
        q = q.filter(ConversationQualityIssue.issue_category == category)
    if issue_type:
        q = q.filter(ConversationQualityIssue.issue_type == issue_type)
    if severity:
        q = q.filter(ConversationQualityIssue.severity == severity.lower())
    if conversation_id:
        q = q.filter(ConversationQualityIssue.conversation_id == conversation_id)
    if search and search.strip():
        pat = f"%{search.strip()}%"
        q = q.filter(
            or_(
                ConversationQualityIssue.conversation_id.ilike(pat),
                ConversationQualityIssue.record_id.ilike(pat),
                ConversationQualityIssue.original_value.ilike(pat),
                ConversationQualityIssue.explanation.ilike(pat),
                ConversationQualityIssue.issue_type.ilike(pat),
            )
        )

    all_suggs = (
        db.query(ConversationCorrectionSuggestion)
        .filter(ConversationCorrectionSuggestion.conversation_analysis_run_id == run.id)
        .order_by(ConversationCorrectionSuggestion.id.asc())
        .all()
    )
    sugg_by_issue = {s.issue_id: s for s in all_suggs if s.issue_id is not None}

    if correction_status and correction_status != "all":
        filtered_ids = [
            iid
            for iid, s in sugg_by_issue.items()
            if (s.status or "").lower() == correction_status.lower()
        ]
        if filtered_ids:
            q = q.filter(ConversationQualityIssue.id.in_(filtered_ids))
        else:
            q = q.filter(ConversationQualityIssue.id == -1)

    total_filtered = q.count()
    total_pages = max(1, math.ceil(total_filtered / page_size)) if total_filtered else 1
    safe_page = min(page, total_pages)
    issues = (
        q.order_by(ConversationQualityIssue.row_number.asc(), ConversationQualityIssue.id.asc())
        .offset((safe_page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    page_issue_ids = {iss.id for iss in issues}
    page_suggs = [s for s in all_suggs if s.issue_id in page_issue_ids]

    exports = (
        db.query(ConversationCleanedExport)
        .filter(
            ConversationCleanedExport.conversation_analysis_run_id == run.id,
            ConversationCleanedExport.is_reverted == False,  # noqa: E712
        )
        .order_by(desc(ConversationCleanedExport.created_at), desc(ConversationCleanedExport.id))
        .all()
    )

    summary = dict(run.summary_report or {})
    cat_counts = dict(summary.get("category_counts") or {})
    sev_counts = dict(summary.get("severity_counts") or {})
    overview = {
        "total_records": run.total_records,
        "total_conversations": run.total_conversations,
        "total_issues": run.total_issues,
        "affected_conversations": summary.get("affected_conversations", 0),
        "affected_rows": summary.get("affected_rows", 0),
        "conversation_structure_count": cat_counts.get("conversation_structure", 0),
        "conversation_consistency_count": cat_counts.get("conversation_consistency", 0),
        "missing_text_count": cat_counts.get("missing_text", 0),
        "duplicate_text_count": cat_counts.get("duplicate_text", 0),
        "text_noise_count": cat_counts.get("text_noise", 0),
        "spelling_grammar_count": cat_counts.get("spelling_grammar", 0),
        "severity_counts": sev_counts,
        "conversation_stats": summary.get("conversation_stats") or ds.conversation_stats,
    }

    return ConversationAnalysisResultsResponse(
        run=ConversationAnalysisRunResponse.model_validate(run),
        dataset=_to_dataset_response(db, ds),
        overview=overview,
        issues=[ConversationQualityIssueResponse.model_validate(i) for i in issues],
        total_filtered_issues=total_filtered,
        page=safe_page,
        page_size=page_size,
        total_pages=total_pages,
        suggestions=[ConversationCorrectionSuggestionResponse.model_validate(s) for s in page_suggs],
        suggestion_counts=compute_conversation_suggestion_counts(all_suggs),
        cleaned_exports=[ConversationCleanedExportResponse.model_validate(e) for e in exports],
        quality_evaluation=summary.get("quality_evaluation"),
        reused_text_agents=list(CONVERSATION_REUSED_TEXT_AGENTS),
        new_conversation_agents=list(CONVERSATION_NEW_AGENTS),
    )


@router.post(
    "/conversation-suggestions/{suggestion_id}/decision",
    response_model=ConversationCorrectionDecisionResponse,
)
def decide_conversation_suggestion_endpoint(
    suggestion_id: int,
    payload: ConversationCorrectionDecisionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    sugg = (
        db.query(ConversationCorrectionSuggestion)
        .join(
            ConversationAnalysisRun,
            ConversationCorrectionSuggestion.conversation_analysis_run_id == ConversationAnalysisRun.id,
        )
        .filter(
            ConversationCorrectionSuggestion.id == suggestion_id,
            ConversationAnalysisRun.user_id == current_user.id,
        )
        .first()
    )
    if not sugg:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversational suggestion not found.")

    updated = decide_conversation_suggestion(
        suggestion=sugg,
        current_user=current_user,
        decision=payload.decision,
        edited_value=payload.edited_value,
        selected_action=payload.selected_action,
        confirm_destructive=payload.confirm_destructive,
        notes=payload.notes,
        db=db,
        retained_record_id=payload.retained_record_id,
        retained_row_number=payload.retained_row_number,
    )
    return ConversationCorrectionDecisionResponse(
        message=f"Suggestion {updated.status} ({updated.recommended_action}).",
        suggestion=ConversationCorrectionSuggestionResponse.model_validate(updated),
    )


@router.post(
    "/conversation-analysis/{run_id}/suggestions/bulk-decision",
    response_model=ConversationBulkDecisionResponse,
)
def bulk_decide_conversation_suggestions_endpoint(
    run_id: int,
    payload: ConversationBulkDecisionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_conv_run(db, run_id, current_user)
    res = bulk_decide_conversation_suggestions(
        run=run,
        suggestion_ids=payload.suggestion_ids,
        decision=payload.decision,
        notes=payload.notes,
        current_user=current_user,
        db=db,
    )
    return ConversationBulkDecisionResponse(
        message=res["message"],
        updated_count=res["updated_count"],
        skipped_manual_review_ids=res["skipped_manual_review_ids"],
        suggestions=[ConversationCorrectionSuggestionResponse.model_validate(s) for s in res["suggestions"]],
    )


@router.post(
    "/conversation-analysis/{run_id}/apply-corrections",
    response_model=ConversationApplyCorrectionsResponse,
)
def apply_conversation_corrections_endpoint(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    session_factory = make_conversation_session_factory(db)
    res = apply_approved_conversation_corrections(
        run_id=run_id,
        user_id=current_user.id,
        session_factory=session_factory,
        db=db,
    )
    return ConversationApplyCorrectionsResponse(
        message=res["message"],
        applied_count=res["applied_count"],
        cleaned_export=ConversationCleanedExportResponse.model_validate(res["cleaned_export"]),
        suggestions=[ConversationCorrectionSuggestionResponse.model_validate(s) for s in res["suggestions"]],
        quality_evaluation=res["quality_evaluation"],
    )


@router.post("/conversation-analysis/{run_id}/undo", response_model=ConversationUndoResponse)
def undo_conversation_corrections_endpoint(
    run_id: int,
    payload: Optional[ConversationUndoRequest] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    req = payload or ConversationUndoRequest()
    res = undo_conversation_corrections(
        run_id=run_id,
        user_id=current_user.id,
        export_id=req.export_id,
        suggestion_id=req.suggestion_id,
        target_status=req.target_status,
        notes=req.notes,
        db=db,
    )
    return ConversationUndoResponse(
        message=res["message"],
        reverted_count=res["reverted_count"],
        reverted_suggestion_ids=res["reverted_suggestion_ids"],
        active_export=(
            ConversationCleanedExportResponse.model_validate(res["active_export"])
            if res["active_export"]
            else None
        ),
        suggestions=[ConversationCorrectionSuggestionResponse.model_validate(s) for s in res["suggestions"]],
        quality_evaluation=res["quality_evaluation"],
    )


@router.get("/conversation-analysis/{run_id}/history", response_model=ConversationCorrectionHistoryResponse)
def get_conversation_correction_history(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_conv_run(db, run_id, current_user)
    logs = (
        db.query(ConversationCorrectionDecision)
        .filter(ConversationCorrectionDecision.conversation_analysis_run_id == run_id)
        .order_by(desc(ConversationCorrectionDecision.decided_at), desc(ConversationCorrectionDecision.id))
        .limit(200)
        .all()
    )
    exports = (
        db.query(ConversationCleanedExport)
        .filter(ConversationCleanedExport.conversation_analysis_run_id == run_id)
        .order_by(desc(ConversationCleanedExport.created_at), desc(ConversationCleanedExport.id))
        .all()
    )
    return ConversationCorrectionHistoryResponse(
        run_id=run_id,
        history_batches=list((run.summary_report or {}).get("correction_history") or []),
        decision_logs=[ConversationCorrectionDecisionLogRead.model_validate(l) for l in logs],
        cleaned_exports=[ConversationCleanedExportResponse.model_validate(e) for e in exports],
    )


@router.get("/conversation-analysis/{run_id}/cleaned/download")
def download_cleaned_conversation_dataset(
    run_id: int,
    export_id: Optional[int] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_conv_run(db, run_id, current_user)
    q = db.query(ConversationCleanedExport).filter(
        ConversationCleanedExport.conversation_analysis_run_id == run_id,
        ConversationCleanedExport.is_reverted == False,  # noqa: E712
    )
    if export_id is not None:
        q = q.filter(ConversationCleanedExport.id == export_id)
    exp = q.order_by(desc(ConversationCleanedExport.created_at), desc(ConversationCleanedExport.id)).first()
    if not exp:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active cleaned conversational export available. Apply approved corrections first.",
        )
    file_path = resolve_safe_cleaned_path(exp.stored_filename)
    if not file_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Cleaned export file missing on disk.")
    return FileResponse(
        path=file_path,
        filename=exp.filename,
        media_type=CONVERSATION_MEDIA_TYPES.get(exp.file_type, "application/octet-stream"),
    )
