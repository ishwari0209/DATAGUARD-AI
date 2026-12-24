"""Unified Dataset Classification, Staging & Merged Dataset/Analysis Listing Routes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import logging
import time
from typing import List, Literal, Optional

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
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import get_current_user
from app.database.connection import get_db
from app.models.analysis import AnalysisRun, CorrectionSuggestion, DataQualityScore
from app.models.dataset import Dataset
from app.models.text_dataset import (
    DatasetClassification,
    TextAnalysisRun,
    TextCorrectionSuggestion,
    TextDataset,
)
from app.models.user import User
from app.schemas.unified_dataset import (
    UnifiedAnalysisRunItem,
    UnifiedConfirmRequest,
    UnifiedConfirmResponse,
    UnifiedDashboardStats,
    UnifiedDatasetItem,
    UnifiedDatasetListResponse,
    UnifiedUploadClassificationResponse,
)
from app.services.classification_service import (
    execute_dataset_classification,
    make_classification_session_factory,
)
from app.services.dataset_classifier import (
    TABULAR_PIPELINE_AGENTS,
    TABULAR_SUPPORTED_EXTENSIONS,
    TEXT_PIPELINE_AGENTS,
    TEXT_SUPPORTED_EXTENSIONS,
    validate_unified_upload_only,
)
from app.services.file_service import (
    delete_pending_raw_bytes,
    delete_stored_file,
    delete_text_file,
    resolve_pending_raw_path,
    save_pending_raw_bytes,
    save_text_file,
    save_validated_file,
)
from app.services.profiling_service import validate_and_profile_bytes
from app.services.text_preprocessing import preprocess_text_bytes
from app.utils.validators import sanitize_display_filename

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Unified Datasets & Classification"])


def _to_classification_response(
    record: DatasetClassification,
    duplicate_prevented: bool = False,
) -> UnifiedUploadClassificationResponse:
    return UnifiedUploadClassificationResponse(
        pending_id=record.pending_id,
        filename=record.filename,
        file_type=record.file_type,
        file_size=record.file_size,
        status=record.status,  # type: ignore[arg-type]
        current_stage=record.current_stage,
        detected_type=record.detected_type,  # type: ignore[arg-type]
        confidence=record.confidence,
        is_ambiguous=bool(record.is_ambiguous),
        is_mixed=bool(record.is_mixed),
        classification_reason=record.classification_reason,
        supported_types=list(record.supported_types or []),
        recommended_text_column=record.recommended_text_column,
        recommended_label_column=record.recommended_label_column,
        available_columns=list(record.available_columns or []),
        signals=dict(record.signals or {}),
        sample_preview=list(record.sample_preview or []),
        candidate_pipelines={
            "tabular": TABULAR_PIPELINE_AGENTS,
            "text": TEXT_PIPELINE_AGENTS,
        },
        error_message=record.error_message,
        started_at=record.started_at,
        completed_at=record.completed_at,
        duration_ms=record.duration_ms,
        duplicate_prevented=duplicate_prevented,
        created_at=record.created_at,
    )


def _get_owned_classification(
    db: Session,
    pending_id: str,
    current_user: User,
) -> DatasetClassification:
    record = (
        db.query(DatasetClassification)
        .filter(
            DatasetClassification.pending_id == pending_id,
            DatasetClassification.user_id == current_user.id,
        )
        .first()
    )
    if not record or record.confirmed_dataset_id is not None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Staged dataset classification not found or already confirmed.",
        )
    return record


@router.post(
    "/datasets/unified/upload",
    response_model=UnifiedUploadClassificationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def unified_upload_and_classify(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    dataset_name: Optional[str] = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Persist uploaded dataset immediately and dispatch classification as a non-blocking BackgroundTask."""
    upload_t0 = time.perf_counter()
    user_id = current_user.id

    settings = get_settings()
    max_bytes = settings.max_upload_size_bytes
    chunks = []
    total_read = 0
    chunk_size = 1024 * 1024
    try:
        while True:
            chunk = await file.read(chunk_size)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > max_bytes:
                raise HTTPException(
                    status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
                    detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB} MB.",
                )
            chunks.append(chunk)
    finally:
        await file.close()

    content = b"".join(chunks)

    raw_name = file.filename or "untitled"
    display_filename = raw_name
    if dataset_name and dataset_name.strip():
        custom = sanitize_display_filename(dataset_name.strip())
        orig_ext = raw_name.rsplit(".", 1)[-1].lower() if "." in raw_name else ""
        if orig_ext and not custom.lower().endswith(f".{orig_ext}"):
            display_filename = f"{custom}.{orig_ext}"
        else:
            display_filename = custom

    # Fast validation (<2ms) independent of heavy dataset parsing & classification
    clean_name, ext, supported_types = validate_unified_upload_only(
        raw_filename=display_filename,
        content=content,
    )
    content_sha256 = hashlib.sha256(content).hexdigest()
    mime_type = (file.content_type or "application/octet-stream").split(";")[0].strip()[:128]
    session_factory = make_classification_session_factory(db)

    # Duplicate upload / retry protection: reuse active or previously saved unconfirmed upload
    existing = (
        db.query(DatasetClassification)
        .filter(
            DatasetClassification.user_id == user_id,
            DatasetClassification.content_sha256 == content_sha256,
            DatasetClassification.filename == clean_name,
            DatasetClassification.confirmed_dataset_id.is_(None),
        )
        .order_by(desc(DatasetClassification.created_at), desc(DatasetClassification.id))
        .first()
    )
    if existing is not None:
        raw_path = resolve_pending_raw_path(existing.stored_raw_filename)
        if raw_path.is_file():
            if existing.status in ("pending", "processing", "completed"):
                logger.info(
                    "upload_duplicate_reused pending_id=%s status=%s filename=%s",
                    existing.pending_id,
                    existing.status,
                    clean_name,
                )
                return _to_classification_response(existing, duplicate_prevented=True)

            # Previously failed -> re-queue cleanly without losing uploaded raw file
            existing.status = "pending"
            existing.current_stage = "queued"
            existing.error_message = None
            existing.started_at = None
            existing.completed_at = None
            existing.duration_ms = None
            db.commit()
            db.refresh(existing)
            background_tasks.add_task(
                execute_dataset_classification,
                existing.pending_id,
                session_factory,
            )
            logger.info(
                "upload_failed_record_requeued pending_id=%s filename=%s",
                existing.pending_id,
                clean_name,
            )
            return _to_classification_response(existing, duplicate_prevented=True)

    pending_id, stored_raw_filename = save_pending_raw_bytes(content)
    record = DatasetClassification(
        pending_id=pending_id,
        user_id=user_id,
        filename=clean_name,
        file_type=ext,
        mime_type=mime_type,
        file_size=len(content),
        content_sha256=content_sha256,
        stored_raw_filename=stored_raw_filename,
        status="pending",
        current_stage="queued",
        supported_types=supported_types,
    )
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
    except Exception:
        db.rollback()
        delete_pending_raw_bytes(stored_raw_filename)
        raise

    background_tasks.add_task(
        execute_dataset_classification,
        pending_id,
        session_factory,
    )
    logger.info(
        "upload_saved_async_classification_queued pending_id=%s filename=%s bytes=%d upload_ms=%.2f",
        pending_id,
        clean_name,
        len(content),
        (time.perf_counter() - upload_t0) * 1000.0,
    )
    return _to_classification_response(record)


@router.get(
    "/datasets/unified/{pending_id}/status",
    response_model=UnifiedUploadClassificationResponse,
)
def get_classification_status(
    pending_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return classification status (pending | processing | completed | failed) and progress."""
    record = _get_owned_classification(db, pending_id, current_user)
    return _to_classification_response(record)


@router.get(
    "/datasets/unified/{pending_id}",
    response_model=UnifiedUploadClassificationResponse,
)
def get_staged_classification(
    pending_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Retrieve pending classification details with strict user ownership check."""
    record = _get_owned_classification(db, pending_id, current_user)
    return _to_classification_response(record)


@router.post(
    "/datasets/unified/{pending_id}/retry",
    response_model=UnifiedUploadClassificationResponse,
)
def retry_dataset_classification(
    pending_id: str,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Safely retry a failed classification using preserved raw uploaded file; skips if already active/completed."""
    record = _get_owned_classification(db, pending_id, current_user)
    if record.status in ("pending", "processing", "completed"):
        return _to_classification_response(record, duplicate_prevented=True)

    raw_path = resolve_pending_raw_path(record.stored_raw_filename)
    if not raw_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Preserved uploaded dataset file could not be located for retry.",
        )

    record.status = "pending"
    record.current_stage = "queued"
    record.error_message = None
    record.started_at = None
    record.completed_at = None
    record.duration_ms = None
    db.commit()
    db.refresh(record)

    session_factory = make_classification_session_factory(db)
    background_tasks.add_task(
        execute_dataset_classification,
        record.pending_id,
        session_factory,
    )
    logger.info("classification_retry_queued pending_id=%s", pending_id)
    return _to_classification_response(record)


@router.post(
    "/datasets/unified/{pending_id}/confirm",
    response_model=UnifiedConfirmResponse,
    status_code=status.HTTP_201_CREATED,
)
def confirm_dataset_classification(
    pending_id: str,
    payload: UnifiedConfirmRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Confirm or manually override dataset classification and commit into the appropriate pipeline model."""
    record = _get_owned_classification(db, pending_id, current_user)
    if record.status in ("pending", "processing"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Dataset classification is still processing. Please wait for completion.",
        )

    raw_path = resolve_pending_raw_path(record.stored_raw_filename)
    if not raw_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Uploaded dataset file not found on disk.",
        )
    content = raw_path.read_bytes()

    file_type = str(record.file_type).lower()
    final_name = record.filename
    if payload.dataset_name and payload.dataset_name.strip():
        custom = sanitize_display_filename(payload.dataset_name.strip())
        if not custom.lower().endswith(f".{file_type}"):
            final_name = f"{custom}.{file_type}"
        else:
            final_name = custom

    confirmed = payload.confirmed_type
    settings = get_settings()

    if confirmed == "tabular":
        if file_type not in TABULAR_SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Format '.{file_type}' cannot be processed by the Tabular pipeline. Supported: CSV, XLSX, XLS.",
            )
        profiled = validate_and_profile_bytes(
            raw_filename=final_name,
            content=content,
            max_bytes=settings.max_upload_size_bytes,
            max_mb=settings.MAX_UPLOAD_SIZE_MB,
            preview_limit=settings.PREVIEW_MAX_ROWS,
        )
        stored_filename, relative_path = save_validated_file(
            content=content, file_type=profiled.file_type
        )
        dataset = Dataset(
            user_id=current_user.id,
            filename=profiled.display_filename,
            stored_filename=stored_filename,
            file_path=relative_path,
            file_type=profiled.file_type,
            file_size=profiled.file_size,
            total_rows=profiled.total_rows,
            total_columns=profiled.total_columns,
            upload_status="validated",
        )
        stored_pending_file = record.stored_raw_filename
        try:
            db.add(dataset)
            db.flush()
            db.delete(record)
            db.commit()
            db.refresh(dataset)
        except Exception as exc:
            db.rollback()
            delete_stored_file(stored_filename)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to save tabular dataset metadata.",
            ) from exc

        delete_pending_raw_bytes(stored_pending_file)
        return UnifiedConfirmResponse(
            confirmed_type="tabular",
            dataset_id=dataset.id,
            filename=dataset.filename,
            preview_path=f"/datasets/{dataset.id}",
            analysis_launch_path=f"/datasets/{dataset.id}/analysis?start=1",
            selected_agents=TABULAR_PIPELINE_AGENTS,
        )

    # Text pipeline commit
    if file_type not in TEXT_SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Format '.{file_type}' cannot be processed by the Text pipeline. Supported: TXT, CSV, JSON, JSONL.",
        )

    req_text_col = payload.selected_text_column or record.recommended_text_column
    req_label_col = (
        payload.selected_label_column
        if payload.selected_label_column is not None
        else record.recommended_label_column
    )
    preprocessed = preprocess_text_bytes(
        raw_bytes=content,
        file_type=file_type,
        selected_text_column=req_text_col,
        selected_label_column=req_label_col,
    )
    stored_filename, _ = save_text_file(content=content, file_type=file_type)
    mime_type = str(record.mime_type or "text/plain")[:128]
    text_ds = TextDataset(
        user_id=current_user.id,
        filename=final_name,
        stored_filename=stored_filename,
        file_type=file_type,
        mime_type=mime_type,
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
    stored_pending_file = record.stored_raw_filename
    try:
        db.add(text_ds)
        db.flush()
        db.delete(record)
        db.commit()
        db.refresh(text_ds)
    except Exception as exc:
        db.rollback()
        delete_text_file(stored_filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save text dataset metadata.",
        ) from exc

    delete_pending_raw_bytes(stored_pending_file)
    return UnifiedConfirmResponse(
        confirmed_type="text",
        dataset_id=text_ds.id,
        filename=text_ds.filename,
        preview_path=f"/text-datasets/{text_ds.id}",
        analysis_launch_path=f"/text-datasets/{text_ds.id}",
        selected_agents=TEXT_PIPELINE_AGENTS,
    )


@router.get("/datasets/unified", response_model=UnifiedDatasetListResponse)
def list_unified_datasets(
    type_filter: Literal["all", "tabular", "text"] = Query(default="all"),
    search: Optional[str] = Query(default=None, max_length=120),
    date_filter: Literal["all", "today", "7d", "30d"] = Query(default="all"),
    sort_by: Literal["created_at", "filename", "file_size", "record_count"] = Query(
        default="created_at"
    ),
    sort_order: Literal["asc", "desc"] = Query(default="desc"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Unified listing across both Tabular (datasets) and Text (text_datasets) models."""
    now = datetime.now(timezone.utc)
    cutoff: Optional[datetime] = None
    if date_filter == "today":
        cutoff = now.replace(hour=0, minute=0, second=0, microsecond=0)
    elif date_filter == "7d":
        cutoff = now - timedelta(days=7)
    elif date_filter == "30d":
        cutoff = now - timedelta(days=30)

    tab_all = db.query(Dataset).filter(Dataset.user_id == current_user.id).all()
    text_all = db.query(TextDataset).filter(TextDataset.user_id == current_user.id).all()

    tab_runs = (
        db.query(AnalysisRun)
        .filter(AnalysisRun.user_id == current_user.id)
        .order_by(desc(AnalysisRun.created_at), desc(AnalysisRun.id))
        .all()
    )
    latest_tab_run = {}
    for r in tab_runs:
        if r.dataset_id not in latest_tab_run:
            latest_tab_run[r.dataset_id] = r

    text_runs = (
        db.query(TextAnalysisRun)
        .filter(TextAnalysisRun.user_id == current_user.id)
        .order_by(desc(TextAnalysisRun.created_at), desc(TextAnalysisRun.id))
        .all()
    )
    latest_text_run = {}
    for r in text_runs:
        if r.text_dataset_id not in latest_text_run:
            latest_text_run[r.text_dataset_id] = r

    tab_corrections_approved = (
        db.query(CorrectionSuggestion)
        .join(AnalysisRun, CorrectionSuggestion.analysis_run_id == AnalysisRun.id)
        .filter(
            AnalysisRun.user_id == current_user.id,
            CorrectionSuggestion.status.in_(["approved", "applied"]),
        )
        .count()
    )
    text_corrections_approved = (
        db.query(TextCorrectionSuggestion)
        .join(TextAnalysisRun, TextCorrectionSuggestion.text_analysis_run_id == TextAnalysisRun.id)
        .filter(
            TextAnalysisRun.user_id == current_user.id,
            TextCorrectionSuggestion.status.in_(["approved", "applied"]),
        )
        .count()
    )
    corrections_approved = tab_corrections_approved + text_corrections_approved

    items: List[UnifiedDatasetItem] = []

    if type_filter in {"all", "tabular"}:
        score_rows = (
            db.query(DataQualityScore.analysis_run_id, DataQualityScore.overall_score)
            .join(AnalysisRun, DataQualityScore.analysis_run_id == AnalysisRun.id)
            .filter(AnalysisRun.user_id == current_user.id)
            .all()
        )
        score_by_run = {run_id: round(float(sc), 1) for run_id, sc in score_rows}
        for ds in tab_all:
            run = latest_tab_run.get(ds.id)
            run_status = run.status if run else "not_analyzed"
            quality_summary = {}
            if run and run.status == "completed":
                run_score = score_by_run.get(run.id)
                quality_summary = {
                    "quality_score": run_score,
                    "total_issues": run.total_issues,
                    "affected_rows": run.affected_rows,
                    "label": (
                        f"Score {run_score}/100 • {run.total_issues} issues"
                        if run_score is not None
                        else f"{run.total_issues} issues"
                    ),
                }
            elif run:
                quality_summary = {"label": f"Analysis {run.status}"}
            else:
                quality_summary = {"label": "Awaiting analysis"}

            items.append(
                UnifiedDatasetItem(
                    uid=f"tabular-{ds.id}",
                    id=ds.id,
                    dataset_type="tabular",
                    filename=ds.filename,
                    file_type=ds.file_type,
                    file_size=ds.file_size,
                    record_count=ds.total_rows,
                    column_count=ds.total_columns,
                    analysis_status=run_status,
                    latest_run_id=run.id if run else None,
                    quality_summary=quality_summary,
                    preview_path=f"/datasets/{ds.id}",
                    analysis_path=(
                        f"/analysis/{run.id}" if run else f"/datasets/{ds.id}/analysis?start=1"
                    ),
                    created_at=ds.created_at,
                )
            )

    if type_filter in {"all", "text"}:
        for tds in text_all:
            run = latest_text_run.get(tds.id)
            run_status = run.status if run else "not_analyzed"
            if run and run.status == "completed":
                quality_summary = {
                    "quality_score": None,
                    "total_issues": run.total_issues,
                    "label": f"{run.total_issues} text issues detected",
                }
            elif run:
                quality_summary = {"label": f"Analysis {run.status}"}
            else:
                quality_summary = {"label": f"{tds.empty_records} empty • Awaiting analysis"}

            items.append(
                UnifiedDatasetItem(
                    uid=f"text-{tds.id}",
                    id=tds.id,
                    dataset_type="text",
                    filename=tds.filename,
                    file_type=tds.file_type,
                    file_size=tds.file_size,
                    record_count=tds.total_records,
                    column_count=len(tds.available_columns or []),
                    selected_text_column=tds.selected_text_column,
                    selected_label_column=tds.selected_label_column,
                    analysis_status=run_status,
                    latest_run_id=run.id if run else None,
                    quality_summary=quality_summary,
                    preview_path=f"/text-datasets/{tds.id}",
                    analysis_path=(
                        f"/text-analysis/{run.id}" if run else f"/text-datasets/{tds.id}"
                    ),
                    created_at=tds.created_at,
                )
            )

    # Search & date filtering
    search_term = search.strip().lower() if search and search.strip() else ""
    filtered: List[UnifiedDatasetItem] = []
    for item in items:
        if search_term and search_term not in item.filename.lower():
            continue
        if cutoff is not None:
            created = item.created_at
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            if created < cutoff:
                continue
        filtered.append(item)

    reverse = sort_order == "desc"
    if sort_by == "filename":
        filtered.sort(key=lambda i: i.filename.lower(), reverse=reverse)
    elif sort_by == "file_size":
        filtered.sort(key=lambda i: i.file_size, reverse=reverse)
    elif sort_by == "record_count":
        filtered.sort(key=lambda i: i.record_count, reverse=reverse)
    else:
        filtered.sort(
            key=lambda i: (
                i.created_at.replace(tzinfo=timezone.utc)
                if i.created_at.tzinfo is None
                else i.created_at
            ),
            reverse=reverse,
        )

    analyzed_tab = sum(1 for r in latest_tab_run.values() if r.status == "completed")
    analyzed_text = sum(1 for r in latest_text_run.values() if r.status == "completed")
    issues_tab = sum(r.total_issues for r in latest_tab_run.values() if r.status == "completed")
    issues_text = sum(r.total_issues for r in latest_text_run.values() if r.status == "completed")

    stats = UnifiedDashboardStats(
        total_datasets=len(tab_all) + len(text_all),
        tabular_count=len(tab_all),
        text_count=len(text_all),
        datasets_analyzed=analyzed_tab + analyzed_text,
        issues_detected=issues_tab + issues_text,
        corrections_approved=corrections_approved,
    )
    return UnifiedDatasetListResponse(
        datasets=filtered,
        total_count=len(filtered),
        stats=stats,
    )


@router.get("/analysis/unified", response_model=List[UnifiedAnalysisRunItem])
def list_unified_analyses(
    type_filter: Literal["all", "tabular", "text"] = Query(default="all"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Unified list of Tabular and Text analysis runs for the Data Analysis hub."""
    out: List[UnifiedAnalysisRunItem] = []

    if type_filter in {"all", "tabular"}:
        score_rows = (
            db.query(DataQualityScore.analysis_run_id, DataQualityScore.overall_score)
            .join(AnalysisRun, DataQualityScore.analysis_run_id == AnalysisRun.id)
            .filter(AnalysisRun.user_id == current_user.id)
            .all()
        )
        score_by_run = {run_id: round(float(sc), 1) for run_id, sc in score_rows}
        tab_rows = (
            db.query(AnalysisRun, Dataset.filename, Dataset.file_type)
            .join(Dataset, AnalysisRun.dataset_id == Dataset.id)
            .filter(AnalysisRun.user_id == current_user.id)
            .all()
        )
        for run, fname, ftype in tab_rows:
            suggs = (
                db.query(CorrectionSuggestion.status)
                .filter(CorrectionSuggestion.analysis_run_id == run.id)
                .all()
            )
            pending_c = sum(1 for (s,) in suggs if s == "pending")
            approved_c = sum(1 for (s,) in suggs if s == "approved")
            applied_c = sum(1 for (s,) in suggs if s == "applied")
            out.append(
                UnifiedAnalysisRunItem(
                    uid=f"tabular-{run.id}",
                    run_id=run.id,
                    dataset_id=run.dataset_id,
                    dataset_type="tabular",
                    dataset_filename=fname,
                    file_type=ftype,
                    dataset_version=getattr(run, "dataset_version", None),
                    status=run.status,
                    overall_score=score_by_run.get(run.id),
                    total_issues=run.total_issues,
                    affected_rows=run.affected_rows,
                    pending_suggestions=pending_c,
                    approved_suggestions=approved_c,
                    applied_suggestions=applied_c,
                    results_path=f"/analysis/{run.id}",
                    created_at=run.created_at,
                    completed_at=run.completed_at,
                )
            )

    if type_filter in {"all", "text"}:
        text_rows = (
            db.query(TextAnalysisRun, TextDataset.filename, TextDataset.file_type)
            .join(TextDataset, TextAnalysisRun.text_dataset_id == TextDataset.id)
            .filter(TextAnalysisRun.user_id == current_user.id)
            .all()
        )
        for trun, fname, ftype in text_rows:
            tsuggs = (
                db.query(TextCorrectionSuggestion.status)
                .filter(TextCorrectionSuggestion.text_analysis_run_id == trun.id)
                .all()
            )
            tpending = sum(1 for (s,) in tsuggs if s == "pending")
            tapproved = sum(1 for (s,) in tsuggs if s == "approved")
            tapplied = sum(1 for (s,) in tsuggs if s == "applied")
            out.append(
                UnifiedAnalysisRunItem(
                    uid=f"text-{trun.id}",
                    run_id=trun.id,
                    dataset_id=trun.text_dataset_id,
                    dataset_type="text",
                    dataset_filename=fname,
                    file_type=ftype,
                    dataset_version=None,
                    status=trun.status,
                    overall_score=None,
                    total_issues=trun.total_issues,
                    affected_rows=trun.total_records,
                    pending_suggestions=tpending,
                    approved_suggestions=tapproved,
                    applied_suggestions=tapplied,
                    results_path=f"/text-analysis/{trun.id}",
                    created_at=trun.created_at,
                    completed_at=trun.completed_at,
                )
            )

    out.sort(
        key=lambda item: (
            item.created_at.replace(tzinfo=timezone.utc)
            if item.created_at.tzinfo is None
            else item.created_at
        ),
        reverse=True,
    )
    return out
