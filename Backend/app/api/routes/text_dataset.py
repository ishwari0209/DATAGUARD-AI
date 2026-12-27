"""Authenticated API routes for Phase 1 Text Dataset Upload, Preprocessing & Detection."""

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
from sqlalchemy import desc, func, or_
from sqlalchemy.orm import Session

from app.agents.quality_scorer import compute_text_quality_scores
from app.core.config import get_settings
from app.core.security import get_current_user
from app.database.connection import get_db
from app.models.text_dataset import (
    TextAnalysisRun,
    TextCleanedExport,
    TextCorrectionDecision,
    TextCorrectionSuggestion,
    TextDataset,
    TextQualityIssue,
)
from app.models.user import User
from app.schemas.text_dataset import (
    TextAnalysisConfigRequest,
    TextAnalysisResultsResponse,
    TextAnalysisRunResponse,
    TextApplyCorrectionsResponse,
    TextBulkDecisionRequest,
    TextBulkDecisionResponse,
    TextCleanedExportResponse,
    TextColumnConfigRequest,
    TextCorrectionDecisionLogRead,
    TextCorrectionDecisionRequest,
    TextCorrectionDecisionResponse,
    TextCorrectionHistoryResponse,
    TextCorrectionSuggestionResponse,
    TextDatasetDeleteResponse,
    TextDatasetListResponse,
    TextDatasetPreviewResponse,
    TextDatasetResponse,
    TextPreprocessResponse,
    TextQualityIssueResponse,
    TextRecordPreview,
    TextStatsResponse,
    TextUndoRequest,
    TextUndoResponse,
)
from app.services.file_service import (
    delete_cleaned_file,
    delete_text_file,
    resolve_safe_cleaned_path,
    resolve_safe_text_path,
    save_text_file,
)
from app.services.text_analysis_service import (
    TEXT_CORRECTION_MEDIA_TYPES,
    apply_approved_text_corrections,
    bulk_decide_text_suggestions,
    compute_text_suggestion_counts,
    decide_text_suggestion,
    execute_text_analysis_run,
    make_text_session_factory,
    undo_text_corrections,
)
from app.services.text_preprocessing import (
    PreprocessedTextDataset,
    preprocess_text_bytes,
    preprocess_text_file,
    validate_text_upload,
)
from app.utils.validators import DatasetValidationError, sanitize_display_filename

router = APIRouter(tags=["Text Datasets & Analysis"])


def _get_owned_text_dataset(
    db: Session, dataset_id: int, current_user: User
) -> TextDataset:
    dataset = (
        db.query(TextDataset)
        .filter(TextDataset.id == dataset_id, TextDataset.user_id == current_user.id)
        .first()
    )
    if not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Text dataset not found.",
        )
    return dataset


def _get_owned_text_run(
    db: Session, run_id: int, current_user: User
) -> TextAnalysisRun:
    run = (
        db.query(TextAnalysisRun)
        .filter(TextAnalysisRun.id == run_id, TextAnalysisRun.user_id == current_user.id)
        .first()
    )
    if not run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Text analysis run not found.",
        )
    return run


def _to_dataset_response(
    db: Session, dataset: TextDataset
) -> TextDatasetResponse:
    latest_run = (
        db.query(TextAnalysisRun.id, TextAnalysisRun.status)
        .filter(TextAnalysisRun.text_dataset_id == dataset.id)
        .order_by(TextAnalysisRun.created_at.desc(), TextAnalysisRun.id.desc())
        .first()
    )
    payload = TextDatasetResponse.model_validate(dataset)
    if latest_run:
        payload.latest_run_id = latest_run[0]
        payload.latest_run_status = latest_run[1]
    return payload


def _build_record_previews(
    preprocessed: PreprocessedTextDataset, limit: int
) -> list[TextRecordPreview]:
    items: list[TextRecordPreview] = []
    for rec in preprocessed.records[:limit]:
        text_val = rec.original_text
        char_count = len(text_val) if text_val is not None else 0
        word_count = len(text_val.split()) if (text_val and text_val.strip()) else 0
        items.append(
            TextRecordPreview(
                record_id=rec.record_id,
                row_number=rec.row_number,
                field_name=rec.field_name,
                original_text=text_val,
                label=rec.label,
                char_count=char_count,
                word_count=word_count,
                is_empty=rec.is_empty,
                is_missing=rec.is_missing_field,
                is_malformed=rec.is_malformed,
                raw_record=rec.raw_record,
            )
        )
    return items


@router.post(
    "/text-datasets/upload",
    response_model=TextDatasetResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_text_dataset(
    file: UploadFile = File(...),
    selected_text_column: Optional[str] = Form(default=None),
    selected_label_column: Optional[str] = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Upload TXT, CSV, JSON, or JSONL text dataset, validate & preprocess, and persist metadata."""
    raw_name = file.filename or "untitled.txt"
    clean_name = sanitize_display_filename(raw_name)
    content = await file.read()

    try:
        file_type = validate_text_upload(
            filename=clean_name,
            content_type=file.content_type,
            content=content,
        )
        preprocessed = preprocess_text_bytes(
            raw_bytes=content,
            file_type=file_type,
            selected_text_column=selected_text_column.strip() if selected_text_column else None,
            selected_label_column=selected_label_column.strip() if selected_label_column else None,
        )
    except DatasetValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    stored_filename, _ = save_text_file(content, file_type)
    mime_type = (file.content_type or "text/plain").split(";")[0].strip() or "text/plain"

    try:
        dataset = TextDataset(
            user_id=current_user.id,
            filename=clean_name,
            stored_filename=stored_filename,
            file_type=file_type,
            mime_type=mime_type[:128],
            file_size=len(content),
            detected_encoding=preprocessed.detected_encoding[:64],
            has_bom=preprocessed.has_bom,
            encoding_issues=preprocessed.encoding_issues,
            available_columns=preprocessed.available_columns,
            selected_text_column=preprocessed.selected_text_column,
            selected_label_column=preprocessed.selected_label_column,
            total_records=len(preprocessed.records),
            empty_records=preprocessed.text_stats.get("empty_records", 0),
            malformed_records=len(preprocessed.malformed_records),
            text_stats=preprocessed.text_stats,
        )
        db.add(dataset)
        db.commit()
        db.refresh(dataset)
        return _to_dataset_response(db, dataset)
    except Exception:
        delete_text_file(stored_filename)
        raise


@router.get("/text-datasets", response_model=TextDatasetListResponse)
def list_text_datasets(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    datasets = (
        db.query(TextDataset)
        .filter(TextDataset.user_id == current_user.id)
        .order_by(TextDataset.created_at.desc(), TextDataset.id.desc())
        .all()
    )
    return TextDatasetListResponse(
        datasets=[_to_dataset_response(db, ds) for ds in datasets],
        total=len(datasets),
    )


@router.get(
    "/text-datasets/{dataset_id}/preview",
    response_model=TextDatasetPreviewResponse,
)
def preview_text_dataset(
    dataset_id: int,
    limit: int = Query(default=20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dataset = _get_owned_text_dataset(db, dataset_id, current_user)
    dataset_resp = _to_dataset_response(db, dataset)
    stored_filename = dataset.stored_filename
    file_type = dataset.file_type
    text_col = dataset.selected_text_column
    label_col = dataset.selected_label_column
    db.rollback()

    file_path = resolve_safe_text_path(stored_filename)
    if not file_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored text dataset file not found on disk.",
        )

    preprocessed = preprocess_text_file(
        file_path=file_path,
        file_type=file_type,
        selected_text_column=text_col,
        selected_label_column=label_col,
    )
    samples = _build_record_previews(preprocessed, limit=min(limit, get_settings().PREVIEW_MAX_ROWS * 5))
    return TextDatasetPreviewResponse(
        dataset=dataset_resp,
        stats=TextStatsResponse(**preprocessed.text_stats),
        sample_records=samples,
        malformed_samples=preprocessed.malformed_records[:20],
    )


@router.post(
    "/text-datasets/{dataset_id}/preprocess",
    response_model=TextPreprocessResponse,
)
def preprocess_existing_text_dataset(
    dataset_id: int,
    payload: Optional[TextColumnConfigRequest] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dataset = _get_owned_text_dataset(db, dataset_id, current_user)
    text_col = (
        payload.selected_text_column
        if payload and payload.selected_text_column is not None
        else dataset.selected_text_column
    )
    label_col = (
        payload.selected_label_column
        if payload and payload.selected_label_column is not None
        else dataset.selected_label_column
    )
    stored_filename = dataset.stored_filename
    file_type = dataset.file_type

    file_path = resolve_safe_text_path(stored_filename)
    if not file_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored text dataset file not found on disk.",
        )

    preprocessed = preprocess_text_file(
        file_path=file_path,
        file_type=file_type,
        selected_text_column=text_col,
        selected_label_column=label_col,
    )

    dataset.detected_encoding = preprocessed.detected_encoding[:64]
    dataset.has_bom = preprocessed.has_bom
    dataset.encoding_issues = preprocessed.encoding_issues
    dataset.available_columns = preprocessed.available_columns
    dataset.selected_text_column = preprocessed.selected_text_column
    dataset.selected_label_column = preprocessed.selected_label_column
    dataset.total_records = len(preprocessed.records)
    dataset.empty_records = preprocessed.text_stats.get("empty_records", 0)
    dataset.malformed_records = len(preprocessed.malformed_records)
    dataset.text_stats = preprocessed.text_stats
    db.commit()
    db.refresh(dataset)

    return TextPreprocessResponse(
        dataset=_to_dataset_response(db, dataset),
        stats=TextStatsResponse(**preprocessed.text_stats),
        detected_encoding=preprocessed.detected_encoding,
        has_bom=preprocessed.has_bom,
        encoding_issues=preprocessed.encoding_issues,
        sample_records=_build_record_previews(preprocessed, limit=25),
        malformed_records=preprocessed.malformed_records[:50],
    )


@router.patch(
    "/text-datasets/{dataset_id}/columns",
    response_model=TextDatasetPreviewResponse,
)
def configure_text_dataset_columns(
    dataset_id: int,
    payload: TextColumnConfigRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dataset = _get_owned_text_dataset(db, dataset_id, current_user)
    if (
        payload.selected_text_column
        and dataset.available_columns
        and payload.selected_text_column not in dataset.available_columns
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Column '{payload.selected_text_column}' is not present in dataset columns.",
        )
    if (
        payload.selected_label_column
        and dataset.available_columns
        and payload.selected_label_column not in dataset.available_columns
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Label column '{payload.selected_label_column}' is not present in dataset columns.",
        )

    file_path = resolve_safe_text_path(dataset.stored_filename)
    preprocessed = preprocess_text_file(
        file_path=file_path,
        file_type=dataset.file_type,
        selected_text_column=payload.selected_text_column or dataset.selected_text_column,
        selected_label_column=payload.selected_label_column,
    )

    dataset.selected_text_column = preprocessed.selected_text_column
    dataset.selected_label_column = preprocessed.selected_label_column
    dataset.total_records = len(preprocessed.records)
    dataset.empty_records = preprocessed.text_stats.get("empty_records", 0)
    dataset.malformed_records = len(preprocessed.malformed_records)
    dataset.text_stats = preprocessed.text_stats
    db.commit()
    db.refresh(dataset)

    return TextDatasetPreviewResponse(
        dataset=_to_dataset_response(db, dataset),
        stats=TextStatsResponse(**preprocessed.text_stats),
        sample_records=_build_record_previews(preprocessed, limit=20),
        malformed_samples=preprocessed.malformed_records[:20],
    )


@router.post(
    "/text-datasets/{dataset_id}/analyze",
    response_model=TextAnalysisRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_text_analysis(
    dataset_id: int,
    background_tasks: BackgroundTasks,
    payload: Optional[TextAnalysisConfigRequest] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dataset = _get_owned_text_dataset(db, dataset_id, current_user)
    req = payload or TextAnalysisConfigRequest()

    text_column = req.text_column or dataset.selected_text_column or "text"
    if dataset.available_columns and text_column not in dataset.available_columns:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Text column '{text_column}' does not exist in dataset.",
        )

    label_column = (
        req.label_column
        if req.label_column is not None
        else dataset.selected_label_column
    )
    if label_column == "":
        label_column = None
    if label_column and dataset.available_columns and label_column not in dataset.available_columns:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Label column '{label_column}' does not exist in dataset.",
        )

    config_dict = req.model_dump()
    run = TextAnalysisRun(
        text_dataset_id=dataset.id,
        user_id=current_user.id,
        text_column=text_column,
        label_column=label_column,
        config=config_dict,
        status="pending",
        current_stage="queued",
        total_records=dataset.total_records,
        total_issues=0,
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    session_factory = make_text_session_factory(db)
    background_tasks.add_task(execute_text_analysis_run, run.id, session_factory)
    return TextAnalysisRunResponse.model_validate(run)


@router.get(
    "/text-analysis/{run_id}/status",
    response_model=TextAnalysisRunResponse,
)
def get_text_analysis_status(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_text_run(db, run_id, current_user)
    return TextAnalysisRunResponse.model_validate(run)


@router.get(
    "/text-analysis/{run_id}/results",
    response_model=TextAnalysisResultsResponse,
)
def get_text_analysis_results(
    run_id: int,
    category: Optional[str] = Query(default=None),
    issue_type: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
    agent_name: Optional[str] = Query(default=None),
    correction_status: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_text_run(db, run_id, current_user)
    dataset = _get_owned_text_dataset(db, run.text_dataset_id, current_user)

    base_query = db.query(TextQualityIssue).filter(
        TextQualityIssue.text_analysis_run_id == run.id
    )

    if category:
        base_query = base_query.filter(TextQualityIssue.issue_category == category)
    if issue_type:
        base_query = base_query.filter(TextQualityIssue.issue_type == issue_type)
    if severity:
        base_query = base_query.filter(TextQualityIssue.severity == severity)
    if agent_name:
        base_query = base_query.filter(TextQualityIssue.agent_name == agent_name)
    if correction_status:
        norm_cs = correction_status.strip().lower()
        if norm_cs == "actionable":
            base_query = base_query.join(
                TextCorrectionSuggestion,
                TextCorrectionSuggestion.issue_id == TextQualityIssue.id,
            ).filter(TextCorrectionSuggestion.status.in_(["pending", "approved"]))
        elif norm_cs in {"pending", "approved", "rejected", "applied"}:
            base_query = base_query.join(
                TextCorrectionSuggestion,
                TextCorrectionSuggestion.issue_id == TextQualityIssue.id,
            ).filter(TextCorrectionSuggestion.status == norm_cs)
    if search and search.strip():
        term = f"%{search.strip()}%"
        base_query = base_query.filter(
            or_(
                TextQualityIssue.record_id.ilike(term),
                TextQualityIssue.original_text.ilike(term),
                TextQualityIssue.matched_text.ilike(term),
                TextQualityIssue.explanation.ilike(term),
                TextQualityIssue.suggested_correction.ilike(term),
                TextQualityIssue.issue_type.ilike(term),
            )
        )

    total_filtered = base_query.count()
    total_pages = max(1, math.ceil(total_filtered / page_size)) if total_filtered > 0 else 1
    safe_page = min(page, total_pages)
    offset = (safe_page - 1) * page_size

    issue_rows = (
        base_query.order_by(
            TextQualityIssue.row_number.asc(),
            TextQualityIssue.id.asc(),
        )
        .offset(offset)
        .limit(page_size)
        .all()
    )

    # Aggregate accurate persisted overview counts directly from text_quality_issues
    cat_counts_rows = (
        db.query(TextQualityIssue.issue_category, func.count(TextQualityIssue.id))
        .filter(TextQualityIssue.text_analysis_run_id == run.id)
        .group_by(TextQualityIssue.issue_category)
        .all()
    )
    cat_counts = {cat: cnt for cat, cnt in cat_counts_rows}

    dup_counts_rows = (
        db.query(TextQualityIssue.issue_type, func.count(TextQualityIssue.id))
        .filter(
            TextQualityIssue.text_analysis_run_id == run.id,
            TextQualityIssue.issue_category == "duplicate_text",
        )
        .group_by(TextQualityIssue.issue_type)
        .all()
    )
    dup_counts = {itype: cnt for itype, cnt in dup_counts_rows}

    summary = dict(run.summary_report or {})
    overview = {
        "total_records": run.total_records or dataset.total_records,
        "total_issues": run.total_issues,
        "missing_text_count": cat_counts.get("missing_text", 0),
        "exact_duplicate_count": dup_counts.get("exact_duplicate", 0),
        "normalized_duplicate_count": dup_counts.get("normalized_duplicate", 0),
        "semantic_duplicate_count": dup_counts.get("semantic_duplicate", 0),
        "noise_issues_count": cat_counts.get("text_noise", 0),
        "spelling_grammar_count": cat_counts.get("spelling_grammar", 0),
        "structure_label_count": cat_counts.get("structure_label", 0),
        "semantic_status": summary.get("semantic_status", "disabled"),
        "semantic_error": summary.get("semantic_error"),
    }

    all_suggestions = (
        db.query(TextCorrectionSuggestion)
        .filter(TextCorrectionSuggestion.text_analysis_run_id == run.id)
        .order_by(TextCorrectionSuggestion.row_number.asc(), TextCorrectionSuggestion.id.asc())
        .all()
    )
    cleaned_exports = (
        db.query(TextCleanedExport)
        .filter(
            TextCleanedExport.text_analysis_run_id == run.id,
            TextCleanedExport.is_reverted.is_(False),
        )
        .order_by(desc(TextCleanedExport.created_at), desc(TextCleanedExport.id))
        .all()
    )

    quality_eval = summary.get("quality_evaluation")
    if quality_eval is None and run.status == "completed":
        all_run_issues = (
            db.query(TextQualityIssue)
            .filter(TextQualityIssue.text_analysis_run_id == run.id)
            .all()
        )
        issue_dicts = [
            {
                "issue_category": iss.issue_category,
                "issue_type": iss.issue_type,
                "record_id": iss.record_id,
                "row_number": iss.row_number,
                "original_text": iss.original_text,
                "matched_text": iss.matched_text,
                "details": iss.details or {},
            }
            for iss in all_run_issues
        ]
        before_fallback = compute_text_quality_scores(
            total_records=run.total_records or dataset.total_records,
            issues=issue_dicts,
            stage="before_correction",
            dataset_version="original",
        )
        quality_eval = {
            "before": before_fallback,
            "after": None,
            "comparison": None,
            "exports": {},
        }

    return TextAnalysisResultsResponse(
        run=TextAnalysisRunResponse.model_validate(run),
        dataset=_to_dataset_response(db, dataset),
        overview=overview,
        issues=[TextQualityIssueResponse.model_validate(row) for row in issue_rows],
        total_filtered_issues=total_filtered,
        page=safe_page,
        page_size=page_size,
        total_pages=total_pages,
        suggestions=[TextCorrectionSuggestionResponse.model_validate(s) for s in all_suggestions],
        suggestion_counts=compute_text_suggestion_counts(all_suggestions),
        cleaned_exports=[TextCleanedExportResponse.model_validate(e) for e in cleaned_exports],
        quality_evaluation=quality_eval,
    )


@router.get(
    "/text-analysis/{run_id}/suggestions",
    response_model=list[TextCorrectionSuggestionResponse],
)
def get_text_correction_suggestions(
    run_id: int,
    status_filter: Optional[str] = Query(default=None, alias="status"),
    category: Optional[str] = Query(default=None),
    issue_type: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Fetch text correction suggestions for an owned Text analysis run."""
    run = _get_owned_text_run(db, run_id, current_user)
    query = db.query(TextCorrectionSuggestion).filter(
        TextCorrectionSuggestion.text_analysis_run_id == run.id
    )
    if status_filter:
        query = query.filter(TextCorrectionSuggestion.status == status_filter)
    if category:
        query = query.filter(TextCorrectionSuggestion.issue_category == category)
    if issue_type:
        query = query.filter(TextCorrectionSuggestion.issue_type == issue_type)
    items = query.order_by(
        TextCorrectionSuggestion.row_number.asc(),
        TextCorrectionSuggestion.id.asc(),
    ).all()
    return [TextCorrectionSuggestionResponse.model_validate(s) for s in items]


@router.post(
    "/text-suggestions/{suggestion_id}/decision",
    response_model=TextCorrectionDecisionResponse,
)
def decide_text_correction_suggestion_endpoint(
    suggestion_id: int,
    payload: TextCorrectionDecisionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Approve (with optional human edit) or reject an individual text correction suggestion."""
    suggestion = (
        db.query(TextCorrectionSuggestion)
        .join(TextAnalysisRun, TextCorrectionSuggestion.text_analysis_run_id == TextAnalysisRun.id)
        .filter(
            TextCorrectionSuggestion.id == suggestion_id,
            TextAnalysisRun.user_id == current_user.id,
        )
        .first()
    )
    if not suggestion:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Text correction suggestion not found.",
        )

    updated = decide_text_suggestion(
        suggestion=suggestion,
        current_user=current_user,
        decision=payload.decision,
        edited_text=payload.edited_text,
        selected_action=payload.selected_action,
        confirm_destructive=payload.confirm_destructive,
        notes=payload.notes,
        db=db,
        retained_record_id=payload.retained_record_id,
        retained_row_number=payload.retained_row_number,
    )
    return TextCorrectionDecisionResponse(
        message=f"Text suggestion {payload.decision}.",
        suggestion=TextCorrectionSuggestionResponse.model_validate(updated),
    )


@router.post(
    "/text-analysis/{run_id}/suggestions/bulk-decision",
    response_model=TextBulkDecisionResponse,
)
def bulk_decide_text_suggestions_endpoint(
    run_id: int,
    payload: TextBulkDecisionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Bulk approve safe high-confidence text suggestions or bulk reject; skips manual-review items."""
    run = _get_owned_text_run(db, run_id, current_user)
    res = bulk_decide_text_suggestions(
        run=run,
        suggestion_ids=payload.suggestion_ids,
        decision=payload.decision,
        notes=payload.notes,
        current_user=current_user,
        db=db,
    )
    return TextBulkDecisionResponse(
        message=f"Updated {len(res['updated'])} suggestion(s) as {payload.decision}.",
        updated_count=len(res["updated"]),
        skipped_manual_review_ids=res["skipped_manual_review_ids"],
        suggestions=[TextCorrectionSuggestionResponse.model_validate(s) for s in res["updated"]],
    )


@router.post(
    "/text-analysis/{run_id}/apply-corrections",
    response_model=TextApplyCorrectionsResponse,
)
def apply_text_corrections_endpoint(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Apply approved text corrections onto a separate cleaned file in original TXT/CSV/JSON/JSONL format."""
    _get_owned_text_run(db, run_id, current_user)
    export_rec, applied_suggs, quality_eval = apply_approved_text_corrections(
        run_id=run_id,
        current_user=current_user,
        db=db,
    )
    return TextApplyCorrectionsResponse(
        message=f"Applied {len(applied_suggs)} correction(s) to '{export_rec.filename}'.",
        applied_count=len(applied_suggs),
        cleaned_export=TextCleanedExportResponse.model_validate(export_rec),
        suggestions=[TextCorrectionSuggestionResponse.model_validate(s) for s in applied_suggs],
        quality_evaluation=quality_eval,
    )


@router.post(
    "/text-analysis/{run_id}/undo",
    response_model=TextUndoResponse,
)
def undo_text_corrections_endpoint(
    run_id: int,
    payload: Optional[TextUndoRequest] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Undo applied text corrections and regenerate cleaned export state."""
    _get_owned_text_run(db, run_id, current_user)
    req = payload or TextUndoRequest()
    res = undo_text_corrections(
        run_id=run_id,
        current_user=current_user,
        db=db,
        export_id=req.export_id,
        suggestion_id=req.suggestion_id,
        target_status=req.target_status,
        notes=req.notes,
    )
    return TextUndoResponse(
        message=f"Reverted {res['reverted_count']} applied correction(s).",
        reverted_count=res["reverted_count"],
        reverted_suggestion_ids=res["reverted_suggestion_ids"],
        active_export=(
            TextCleanedExportResponse.model_validate(res["active_export"])
            if res["active_export"]
            else None
        ),
        suggestions=[TextCorrectionSuggestionResponse.model_validate(s) for s in res["suggestions"]],
        quality_evaluation=res.get("quality_evaluation"),
    )


@router.get(
    "/text-analysis/{run_id}/history",
    response_model=TextCorrectionHistoryResponse,
)
def get_text_correction_history_endpoint(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Retrieve full correction audit trail and cleaned export history for a Text run."""
    run = _get_owned_text_run(db, run_id, current_user)
    logs = (
        db.query(TextCorrectionDecision)
        .filter(TextCorrectionDecision.text_analysis_run_id == run.id)
        .order_by(desc(TextCorrectionDecision.decided_at), desc(TextCorrectionDecision.id))
        .all()
    )
    exports = (
        db.query(TextCleanedExport)
        .filter(TextCleanedExport.text_analysis_run_id == run.id)
        .order_by(desc(TextCleanedExport.created_at), desc(TextCleanedExport.id))
        .all()
    )
    return TextCorrectionHistoryResponse(
        run_id=run.id,
        history_batches=list((run.summary_report or {}).get("correction_history") or []),
        decision_logs=[TextCorrectionDecisionLogRead.model_validate(l) for l in logs],
        cleaned_exports=[TextCleanedExportResponse.model_validate(e) for e in exports],
    )


@router.get("/text-analysis/{run_id}/cleaned/download")
def download_cleaned_text_dataset_endpoint(
    run_id: int,
    export_id: Optional[int] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Download the separate cleaned text dataset in its original TXT, CSV, JSON, or JSONL format."""
    run = _get_owned_text_run(db, run_id, current_user)
    query = db.query(TextCleanedExport).filter(
        TextCleanedExport.text_analysis_run_id == run.id,
        TextCleanedExport.user_id == current_user.id,
        TextCleanedExport.is_reverted.is_(False),
    )
    if export_id is not None:
        query = query.filter(TextCleanedExport.id == export_id)
    export_record = query.order_by(desc(TextCleanedExport.created_at), desc(TextCleanedExport.id)).first()

    if export_record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active cleaned text dataset export found for this run.",
        )

    file_path = resolve_safe_cleaned_path(export_record.stored_filename)
    if not file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Cleaned text dataset file is no longer present on disk.",
        )

    media_type = TEXT_CORRECTION_MEDIA_TYPES.get(export_record.file_type, "application/octet-stream")
    export_filename = export_record.filename
    db.rollback()
    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        filename=export_filename,
    )


@router.get(
    "/text-analysis/{run_id}/issues/{issue_id}",
    response_model=TextQualityIssueResponse,
)
def get_text_issue_detail(
    run_id: int,
    issue_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_text_run(db, run_id, current_user)
    issue = (
        db.query(TextQualityIssue)
        .filter(
            TextQualityIssue.id == issue_id,
            TextQualityIssue.text_analysis_run_id == run.id,
        )
        .first()
    )
    if not issue:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Text quality issue not found.",
        )
    return TextQualityIssueResponse.model_validate(issue)


@router.delete(
    "/text-datasets/{dataset_id}",
    response_model=TextDatasetDeleteResponse,
)
def delete_text_dataset(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dataset = _get_owned_text_dataset(db, dataset_id, current_user)
    stored_filename = dataset.stored_filename
    cleaned_filenames = [
        exp.stored_filename
        for exp in db.query(TextCleanedExport)
        .filter(TextCleanedExport.text_dataset_id == dataset.id)
        .all()
    ]
    db.delete(dataset)
    db.commit()
    delete_text_file(stored_filename)
    for cname in cleaned_filenames:
        delete_cleaned_file(cname)
    return TextDatasetDeleteResponse(
        message="Text dataset and associated analysis runs deleted successfully.",
        dataset_id=dataset_id,
    )
