"""Authenticated API routes for Image-Only & Multimodal Dataset Preview, Analysis, Corrections & Export."""

from __future__ import annotations

import json
import math
from typing import Optional

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from sqlalchemy import desc, func, or_
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import get_current_user
from app.database.connection import get_db
from app.models.image_dataset import (
    ImageAnalysisRun,
    ImageCleanedExport,
    ImageCorrectionDecision,
    ImageCorrectionSuggestion,
    ImageDataset,
    ImageQualityIssue,
    ImageRecord,
)
from app.models.user import User
from app.schemas.image_dataset import (
    ImageAnalysisConfigRequest,
    ImageAnalysisResultsResponse,
    ImageAnalysisRunResponse,
    ImageApplyCorrectionsResponse,
    ImageBulkDecisionRequest,
    ImageBulkDecisionResponse,
    ImageCleanedExportResponse,
    ImageColumnConfigRequest,
    ImageCorrectionDecisionLogRead,
    ImageCorrectionDecisionRequest,
    ImageCorrectionDecisionResponse,
    ImageCorrectionHistoryResponse,
    ImageCorrectionSuggestionResponse,
    ImageDatasetDeleteResponse,
    ImageDatasetPreviewResponse,
    ImageDatasetResponse,
    ImageQualityIssueResponse,
    ImageRecordPreview,
    ImageUndoRequest,
    ImageUndoResponse,
)
from app.services.file_service import (
    delete_cleaned_file,
    delete_cleaned_image_dir,
    delete_image_bundle,
    resolve_record_image_disk_path,
    resolve_safe_cleaned_image_dir,
    resolve_safe_cleaned_path,
    resolve_safe_image_bundle_dir,
    resolve_safe_image_member_path,
    resolve_safe_thumbnail_path,
)
from app.services.image_analysis_service import (
    apply_approved_image_corrections,
    bulk_decide_image_suggestions,
    compute_image_suggestion_counts,
    decide_image_suggestion,
    execute_image_analysis_run,
    make_image_session_factory,
    persist_image_records,
    undo_image_corrections,
    upload_replacement_image,
)
from app.services.image_evaluation_service import compute_image_quality_scores
from app.services.image_preprocessing import (
    detect_multimodal_columns,
    _parse_metadata_table,
)

router = APIRouter(tags=["Image & Multimodal Datasets"])


def _get_owned_image_dataset(db: Session, dataset_id: int, current_user: User) -> ImageDataset:
    ds = (
        db.query(ImageDataset)
        .filter(ImageDataset.id == dataset_id, ImageDataset.user_id == current_user.id)
        .first()
    )
    if not ds:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image dataset not found.")
    return ds


def _get_owned_image_run(db: Session, run_id: int, current_user: User) -> ImageAnalysisRun:
    run = (
        db.query(ImageAnalysisRun)
        .filter(ImageAnalysisRun.id == run_id, ImageAnalysisRun.user_id == current_user.id)
        .first()
    )
    if not run:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image analysis run not found.")
    return run


def _to_dataset_response(db: Session, dataset: ImageDataset) -> ImageDatasetResponse:
    latest_run = (
        db.query(ImageAnalysisRun.id, ImageAnalysisRun.status)
        .filter(ImageAnalysisRun.image_dataset_id == dataset.id)
        .order_by(desc(ImageAnalysisRun.created_at), desc(ImageAnalysisRun.id))
        .first()
    )
    resp = ImageDatasetResponse.model_validate(dataset)
    if latest_run:
        resp.latest_run_id = latest_run[0]
        resp.latest_run_status = latest_run[1]
    return resp


def _thumbnail_url_for(dataset_id: int, record_id: str, has_thumb: bool) -> Optional[str]:
    if not has_thumb:
        return None
    return f"/api/image-datasets/{dataset_id}/records/{record_id}/thumbnail"


@router.get("/image-datasets/{dataset_id}", response_model=ImageDatasetResponse)
def get_image_dataset_detail(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = _get_owned_image_dataset(db, dataset_id, current_user)
    return _to_dataset_response(db, ds)


@router.get("/image-datasets/{dataset_id}/preview", response_model=ImageDatasetPreviewResponse)
def preview_image_dataset(
    dataset_id: int,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=24, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = _get_owned_image_dataset(db, dataset_id, current_user)
    base_q = db.query(ImageRecord).filter(ImageRecord.image_dataset_id == ds.id)
    total = base_q.count()
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    safe_page = min(page, total_pages)
    offset = (safe_page - 1) * page_size

    rows = (
        base_q.order_by(ImageRecord.row_number.asc(), ImageRecord.id.asc())
        .offset(offset)
        .limit(page_size)
        .all()
    )
    previews = [
        ImageRecordPreview(
            id=r.id,
            record_id=r.record_id,
            row_number=r.row_number,
            relative_path=r.relative_path,
            source_url=r.source_url,
            fetch_status=r.fetch_status,
            filename=r.filename,
            thumbnail_url=_thumbnail_url_for(ds.id, r.record_id, bool(r.thumbnail_filename)),
            image_exists=r.image_exists,
            is_readable=r.is_readable,
            is_corrupted=r.is_corrupted,
            file_size=r.file_size,
            width=r.width,
            height=r.height,
            dimensions=f"{r.width}x{r.height}" if r.width and r.height else None,
            aspect_ratio=r.aspect_ratio,
            detected_format=r.detected_format,
            declared_extension=r.declared_extension,
            color_mode=r.color_mode,
            label=r.label,
            text_value=r.text_value,
            error_reason=r.error_reason,
            raw_record=r.raw_record or {},
            quality_metrics=r.quality_metrics or {},
        )
        for r in rows
    ]
    return ImageDatasetPreviewResponse(
        dataset=_to_dataset_response(db, ds),
        records=previews,
        total_records=total,
        page=safe_page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get("/image-datasets/{dataset_id}/records/{record_id}/thumbnail")
def get_image_record_thumbnail(
    dataset_id: int,
    record_id: str,
    full: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = _get_owned_image_dataset(db, dataset_id, current_user)
    rec = (
        db.query(ImageRecord)
        .filter(ImageRecord.image_dataset_id == ds.id, ImageRecord.record_id == record_id)
        .first()
    )
    if not rec:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image record not found.")

    if full and rec.relative_path and rec.image_exists and rec.is_readable:
        bundle_dir = resolve_safe_image_bundle_dir(ds.stored_bundle_id)
        full_path = resolve_record_image_disk_path(bundle_dir, rec.relative_path)
        if full_path.is_file():
            return FileResponse(path=str(full_path))

    if not rec.thumbnail_filename:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thumbnail unavailable for this record.")
    thumb_path = resolve_safe_thumbnail_path(ds.stored_bundle_id, rec.thumbnail_filename)
    if not thumb_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thumbnail file missing on disk.")
    return FileResponse(path=str(thumb_path), media_type="image/jpeg")


@router.patch("/image-datasets/{dataset_id}/columns", response_model=ImageDatasetPreviewResponse)
def configure_multimodal_columns(
    dataset_id: int,
    payload: ImageColumnConfigRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = _get_owned_image_dataset(db, dataset_id, current_user)
    cols = list(ds.available_columns or [])
    for field_label, val in (
        ("image column", payload.selected_image_column),
        ("text column", payload.selected_text_column),
        ("label column", payload.selected_label_column),
    ):
        if val and cols and val not in cols:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Selected {field_label} '{val}' is not present in dataset columns.",
            )

    if payload.selected_image_column is not None:
        ds.selected_image_column = payload.selected_image_column or None
    if payload.selected_text_column is not None:
        ds.selected_text_column = payload.selected_text_column or None
    if payload.selected_label_column is not None:
        ds.selected_label_column = payload.selected_label_column or None

    records = db.query(ImageRecord).filter(ImageRecord.image_dataset_id == ds.id).all()
    for r in records:
        raw = r.raw_record or {}
        if ds.selected_label_column and ds.selected_label_column in raw:
            v = raw.get(ds.selected_label_column)
            r.has_label_field = True
            r.label = None if v is None else str(v)
        elif payload.selected_label_column == "":
            r.has_label_field = False
            r.label = None
        if ds.selected_text_column and ds.selected_text_column in raw:
            tv = raw.get(ds.selected_text_column)
            r.text_value = None if tv is None else str(tv)
        elif payload.selected_text_column == "":
            r.text_value = None

    db.commit()
    db.refresh(ds)
    return preview_image_dataset(dataset_id=ds.id, page=1, page_size=24, current_user=current_user, db=db)


@router.post(
    "/image-datasets/{dataset_id}/analyze",
    response_model=ImageAnalysisRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_image_analysis(
    dataset_id: int,
    background_tasks: BackgroundTasks,
    payload: Optional[ImageAnalysisConfigRequest] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = _get_owned_image_dataset(db, dataset_id, current_user)
    req = payload or ImageAnalysisConfigRequest()

    img_col = req.image_column or ds.selected_image_column
    txt_col = req.text_column if req.text_column is not None else ds.selected_text_column
    lbl_col = req.label_column if req.label_column is not None else ds.selected_label_column
    if txt_col == "":
        txt_col = None
    if lbl_col == "":
        lbl_col = None

    run = ImageAnalysisRun(
        image_dataset_id=ds.id,
        user_id=current_user.id,
        dataset_mode=ds.dataset_mode,
        image_column=img_col,
        text_column=txt_col,
        label_column=lbl_col,
        config=req.model_dump(),
        status="pending",
        current_stage="queued",
        total_records=ds.total_records,
        total_images=ds.total_images,
        total_issues=0,
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    session_factory = make_image_session_factory(db)
    background_tasks.add_task(execute_image_analysis_run, run.id, session_factory)
    return ImageAnalysisRunResponse.model_validate(run)


@router.get("/image-analysis/{run_id}/status", response_model=ImageAnalysisRunResponse)
def get_image_analysis_status(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_image_run(db, run_id, current_user)
    return ImageAnalysisRunResponse.model_validate(run)


@router.get("/image-analysis/{run_id}/results", response_model=ImageAnalysisResultsResponse)
def get_image_analysis_results(
    run_id: int,
    category: Optional[str] = Query(default=None),
    issue_type: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
    correction_status: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_image_run(db, run_id, current_user)
    dataset = _get_owned_image_dataset(db, run.image_dataset_id, current_user)

    base_q = db.query(ImageQualityIssue).filter(ImageQualityIssue.image_analysis_run_id == run.id)
    if category:
        base_q = base_q.filter(ImageQualityIssue.issue_category == category)
    if issue_type:
        base_q = base_q.filter(ImageQualityIssue.issue_type == issue_type)
    if severity:
        base_q = base_q.filter(ImageQualityIssue.severity == severity)
    if correction_status:
        norm_cs = correction_status.strip().lower()
        if norm_cs == "actionable":
            base_q = base_q.join(
                ImageCorrectionSuggestion,
                ImageCorrectionSuggestion.issue_id == ImageQualityIssue.id,
            ).filter(ImageCorrectionSuggestion.status.in_(["pending", "approved"]))
        elif norm_cs in {"pending", "approved", "rejected", "applied"}:
            base_q = base_q.join(
                ImageCorrectionSuggestion,
                ImageCorrectionSuggestion.issue_id == ImageQualityIssue.id,
            ).filter(ImageCorrectionSuggestion.status == norm_cs)
    if search and search.strip():
        term = f"%{search.strip()}%"
        base_q = base_q.filter(
            or_(
                ImageQualityIssue.record_id.ilike(term),
                ImageQualityIssue.image_path.ilike(term),
                ImageQualityIssue.observed_value.ilike(term),
                ImageQualityIssue.explanation.ilike(term),
                ImageQualityIssue.issue_type.ilike(term),
            )
        )

    total_filtered = base_q.count()
    total_pages = max(1, math.ceil(total_filtered / page_size)) if total_filtered > 0 else 1
    safe_page = min(page, total_pages)
    offset = (safe_page - 1) * page_size

    issue_rows = (
        base_q.order_by(ImageQualityIssue.row_number.asc(), ImageQualityIssue.id.asc())
        .offset(offset)
        .limit(page_size)
        .all()
    )

    thumb_map = {
        r.record_id: bool(r.thumbnail_filename)
        for r in db.query(ImageRecord.record_id, ImageRecord.thumbnail_filename)
        .filter(ImageRecord.image_dataset_id == dataset.id)
        .all()
    }

    issue_responses = []
    for row in issue_rows:
        resp = ImageQualityIssueResponse.model_validate(row)
        resp.thumbnail_url = _thumbnail_url_for(dataset.id, row.record_id, thumb_map.get(row.record_id, False))
        if row.matched_record_id:
            resp.matched_thumbnail_url = _thumbnail_url_for(
                dataset.id, row.matched_record_id, thumb_map.get(row.matched_record_id, False)
            )
        issue_responses.append(resp)

    cat_rows = (
        db.query(ImageQualityIssue.issue_category, func.count(ImageQualityIssue.id))
        .filter(ImageQualityIssue.image_analysis_run_id == run.id)
        .group_by(ImageQualityIssue.issue_category)
        .all()
    )
    cat_counts = {cat: cnt for cat, cnt in cat_rows}

    dup_rows = (
        db.query(ImageQualityIssue.issue_type, func.count(ImageQualityIssue.id))
        .filter(
            ImageQualityIssue.image_analysis_run_id == run.id,
            ImageQualityIssue.issue_type.in_(
                ["exact_image_duplicate", "near_image_duplicate", "image_label_conflict"]
            ),
        )
        .group_by(ImageQualityIssue.issue_type)
        .all()
    )
    dup_counts = {itype: cnt for itype, cnt in dup_rows}

    summary = dict(run.summary_report or {})
    overview = {
        "dataset_mode": dataset.dataset_mode,
        "total_records": run.total_records or dataset.total_records,
        "total_images": run.total_images or dataset.total_images,
        "readable_images": summary.get("readable_images", 0),
        "total_issues": run.total_issues,
        "missing_image_count": cat_counts.get("missing_image", 0),
        "duplicate_image_count": cat_counts.get("duplicate_image", 0),
        "exact_duplicate_count": dup_counts.get("exact_image_duplicate", 0),
        "near_duplicate_count": dup_counts.get("near_image_duplicate", 0),
        "image_label_conflict_count": dup_counts.get("image_label_conflict", 0),
        "image_quality_count": cat_counts.get("image_quality", 0),
        "image_format_count": cat_counts.get("image_format", 0),
        "image_label_count": cat_counts.get("image_label", 0),
        "text_metadata_count": cat_counts.get("text_metadata", 0),
        "tabular_metadata_count": cat_counts.get("tabular_metadata", 0),
        "labels_evaluated": summary.get("labels_evaluated", False),
        "near_duplicate_threshold": summary.get("near_duplicate_threshold"),
        "phash_max_distance": summary.get("phash_max_distance"),
    }

    all_suggestions = (
        db.query(ImageCorrectionSuggestion)
        .filter(ImageCorrectionSuggestion.image_analysis_run_id == run.id)
        .order_by(ImageCorrectionSuggestion.row_number.asc(), ImageCorrectionSuggestion.id.asc())
        .all()
    )
    cleaned_exports = (
        db.query(ImageCleanedExport)
        .filter(
            ImageCleanedExport.image_analysis_run_id == run.id,
            ImageCleanedExport.is_reverted.is_(False),
        )
        .order_by(desc(ImageCleanedExport.created_at), desc(ImageCleanedExport.id))
        .all()
    )

    quality_eval = summary.get("quality_evaluation")
    if quality_eval is None and run.status == "completed":
        all_iss = (
            db.query(ImageQualityIssue)
            .filter(ImageQualityIssue.image_analysis_run_id == run.id)
            .all()
        )
        before_fallback = compute_image_quality_scores(
            total_records=run.total_records or dataset.total_records,
            readable_images=summary.get("readable_images", 0),
            issues=[
                {
                    "issue_category": i.issue_category,
                    "issue_type": i.issue_type,
                    "record_id": i.record_id,
                    "row_number": i.row_number,
                    "image_path": i.image_path,
                    "matched_image_path": i.matched_image_path,
                    "details": i.details or {},
                }
                for i in all_iss
            ],
            dataset_mode=dataset.dataset_mode,
            stage="before_correction",
            dataset_version="original",
        )
        quality_eval = {"before": before_fallback, "after": None, "comparison": None, "exports": {}}

    return ImageAnalysisResultsResponse(
        run=ImageAnalysisRunResponse.model_validate(run),
        dataset=_to_dataset_response(db, dataset),
        overview=overview,
        issues=issue_responses,
        total_filtered_issues=total_filtered,
        page=safe_page,
        page_size=page_size,
        total_pages=total_pages,
        suggestions=[ImageCorrectionSuggestionResponse.model_validate(s) for s in all_suggestions],
        suggestion_counts=compute_image_suggestion_counts(all_suggestions),
        cleaned_exports=[ImageCleanedExportResponse.model_validate(e) for e in cleaned_exports],
        quality_evaluation=quality_eval,
    )


@router.get("/image-analysis/{run_id}/suggestions", response_model=list[ImageCorrectionSuggestionResponse])
def get_image_suggestions(
    run_id: int,
    status_filter: Optional[str] = Query(default=None, alias="status"),
    category: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_image_run(db, run_id, current_user)
    q = db.query(ImageCorrectionSuggestion).filter(ImageCorrectionSuggestion.image_analysis_run_id == run.id)
    if status_filter:
        q = q.filter(ImageCorrectionSuggestion.status == status_filter)
    if category:
        q = q.filter(ImageCorrectionSuggestion.issue_category == category)
    items = q.order_by(ImageCorrectionSuggestion.row_number.asc(), ImageCorrectionSuggestion.id.asc()).all()
    return [ImageCorrectionSuggestionResponse.model_validate(s) for s in items]


@router.post("/image-suggestions/{suggestion_id}/decision", response_model=ImageCorrectionDecisionResponse)
def decide_image_suggestion_endpoint(
    suggestion_id: int,
    payload: ImageCorrectionDecisionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    sugg = (
        db.query(ImageCorrectionSuggestion)
        .join(ImageAnalysisRun, ImageCorrectionSuggestion.image_analysis_run_id == ImageAnalysisRun.id)
        .filter(ImageCorrectionSuggestion.id == suggestion_id, ImageAnalysisRun.user_id == current_user.id)
        .first()
    )
    if not sugg:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image suggestion not found.")

    updated = decide_image_suggestion(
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
    return ImageCorrectionDecisionResponse(
        message=f"Image suggestion {updated.status}.",
        suggestion=ImageCorrectionSuggestionResponse.model_validate(updated),
    )


@router.post("/image-suggestions/{suggestion_id}/replace-image", response_model=ImageCorrectionDecisionResponse)
async def upload_replacement_image_endpoint(
    suggestion_id: int,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    sugg = (
        db.query(ImageCorrectionSuggestion)
        .join(ImageAnalysisRun, ImageCorrectionSuggestion.image_analysis_run_id == ImageAnalysisRun.id)
        .filter(ImageCorrectionSuggestion.id == suggestion_id, ImageAnalysisRun.user_id == current_user.id)
        .first()
    )
    if not sugg:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image suggestion not found.")

    ds = _get_owned_image_dataset(db, sugg.image_dataset_id, current_user)
    settings = get_settings()
    content = await file.read()
    await file.close()
    if len(content) > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
            detail=f"Replacement image exceeds {settings.MAX_UPLOAD_SIZE_MB} MB limit.",
        )

    updated = upload_replacement_image(
        suggestion=sugg,
        dataset=ds,
        raw_filename=file.filename or "replacement.png",
        content=content,
        current_user=current_user,
        db=db,
    )
    return ImageCorrectionDecisionResponse(
        message=f"Replacement image '{updated.replacement_filename}' uploaded and approved.",
        suggestion=ImageCorrectionSuggestionResponse.model_validate(updated),
    )


@router.post("/image-analysis/{run_id}/suggestions/bulk-decision", response_model=ImageBulkDecisionResponse)
def bulk_decide_image_suggestions_endpoint(
    run_id: int,
    payload: ImageBulkDecisionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_image_run(db, run_id, current_user)
    res = bulk_decide_image_suggestions(
        run=run,
        suggestion_ids=payload.suggestion_ids,
        decision=payload.decision,
        notes=payload.notes,
        current_user=current_user,
        db=db,
    )
    return ImageBulkDecisionResponse(
        message=f"Updated {len(res['updated'])} suggestion(s) as {payload.decision}.",
        updated_count=len(res["updated"]),
        skipped_manual_review_ids=res["skipped_manual_review_ids"],
        suggestions=[ImageCorrectionSuggestionResponse.model_validate(s) for s in res["updated"]],
    )


@router.post("/image-analysis/{run_id}/apply-corrections", response_model=ImageApplyCorrectionsResponse)
def apply_image_corrections_endpoint(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_image_run(db, run_id, current_user)
    export_rec, applied_suggs, quality_eval = apply_approved_image_corrections(
        run_id=run_id,
        current_user=current_user,
        db=db,
    )
    return ImageApplyCorrectionsResponse(
        message=f"Applied {len(applied_suggs)} correction(s) to '{export_rec.filename}'.",
        applied_count=len(applied_suggs),
        cleaned_export=ImageCleanedExportResponse.model_validate(export_rec),
        suggestions=[ImageCorrectionSuggestionResponse.model_validate(s) for s in applied_suggs],
        quality_evaluation=quality_eval,
    )


@router.post("/image-analysis/{run_id}/undo", response_model=ImageUndoResponse)
def undo_image_corrections_endpoint(
    run_id: int,
    payload: Optional[ImageUndoRequest] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_image_run(db, run_id, current_user)
    req = payload or ImageUndoRequest()
    res = undo_image_corrections(
        run_id=run_id,
        current_user=current_user,
        db=db,
        export_id=req.export_id,
        suggestion_id=req.suggestion_id,
        target_status=req.target_status,
        notes=req.notes,
    )
    return ImageUndoResponse(
        message=f"Reverted {res['reverted_count']} applied correction(s).",
        reverted_count=res["reverted_count"],
        reverted_suggestion_ids=res["reverted_suggestion_ids"],
        active_export=(
            ImageCleanedExportResponse.model_validate(res["active_export"])
            if res["active_export"]
            else None
        ),
        suggestions=[ImageCorrectionSuggestionResponse.model_validate(s) for s in res["suggestions"]],
        quality_evaluation=res.get("quality_evaluation"),
    )


@router.get("/image-analysis/{run_id}/history", response_model=ImageCorrectionHistoryResponse)
def get_image_correction_history_endpoint(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_image_run(db, run_id, current_user)
    logs = (
        db.query(ImageCorrectionDecision)
        .filter(ImageCorrectionDecision.image_analysis_run_id == run.id)
        .order_by(desc(ImageCorrectionDecision.decided_at), desc(ImageCorrectionDecision.id))
        .all()
    )
    exports = (
        db.query(ImageCleanedExport)
        .filter(ImageCleanedExport.image_analysis_run_id == run.id)
        .order_by(desc(ImageCleanedExport.created_at), desc(ImageCleanedExport.id))
        .all()
    )
    return ImageCorrectionHistoryResponse(
        run_id=run.id,
        history_batches=list((run.summary_report or {}).get("correction_history") or []),
        decision_logs=[ImageCorrectionDecisionLogRead.model_validate(l) for l in logs],
        cleaned_exports=[ImageCleanedExportResponse.model_validate(e) for e in exports],
    )


@router.get("/image-analysis/{run_id}/cleaned/download")
def download_cleaned_image_dataset_endpoint(
    run_id: int,
    export_id: Optional[int] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_image_run(db, run_id, current_user)
    q = db.query(ImageCleanedExport).filter(
        ImageCleanedExport.image_analysis_run_id == run.id,
        ImageCleanedExport.user_id == current_user.id,
        ImageCleanedExport.is_reverted.is_(False),
    )
    if export_id is not None:
        q = q.filter(ImageCleanedExport.id == export_id)
    exp = q.order_by(desc(ImageCleanedExport.created_at), desc(ImageCleanedExport.id)).first()
    if not exp:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active cleaned image dataset export found for this run.",
        )

    file_path = resolve_safe_cleaned_path(exp.stored_filename)
    if not file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Cleaned image export file is no longer present on disk.",
        )
    export_filename = exp.filename
    db.rollback()
    return FileResponse(path=str(file_path), media_type="application/zip", filename=export_filename)


@router.get("/image-analysis/{run_id}/cleaned/records/{record_id}/image")
def get_cleaned_image_record_file(
    run_id: int,
    record_id: str,
    export_id: Optional[int] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Serve a processed cleaned image file from the separate cleaned output directory for Before/After preview."""
    run = _get_owned_image_run(db, run_id, current_user)
    q = db.query(ImageCleanedExport).filter(
        ImageCleanedExport.image_analysis_run_id == run.id,
        ImageCleanedExport.user_id == current_user.id,
        ImageCleanedExport.is_reverted.is_(False),
    )
    if export_id is not None:
        q = q.filter(ImageCleanedExport.id == export_id)
    exp = q.order_by(desc(ImageCleanedExport.created_at), desc(ImageCleanedExport.id)).first()
    if not exp:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active cleaned image export found.",
        )

    qe = (run.summary_report or {}).get("quality_evaluation") or {}
    exp_entry = (qe.get("exports") or {}).get(str(exp.id)) or {}
    cleaned_dir_name = (
        (exp_entry.get("after") or {}).get("cleaned_dir_name")
        or (qe.get("after") or {}).get("cleaned_dir_name")
    )
    if not cleaned_dir_name:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Cleaned image directory is unavailable for this export.",
        )

    cleaned_dir = resolve_safe_cleaned_image_dir(cleaned_dir_name)
    manifest_file = cleaned_dir / "cleaned_manifest.json"
    rel_path: Optional[str] = None
    if manifest_file.is_file():
        try:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            for item in manifest.get("records") or []:
                if str(item.get("record_id")) == str(record_id):
                    rel_path = item.get("relative_path")
                    break
        except Exception:
            rel_path = None

    if not rel_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Processed cleaned image not found for this record.",
        )
    target_path = resolve_safe_image_member_path(cleaned_dir, rel_path)
    if not target_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Processed cleaned image file missing on disk.",
        )
    return FileResponse(path=str(target_path))


@router.delete("/image-datasets/{dataset_id}", response_model=ImageDatasetDeleteResponse)
def delete_image_dataset_endpoint(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = _get_owned_image_dataset(db, dataset_id, current_user)
    bundle_id = ds.stored_bundle_id
    cleaned_files = [
        e.stored_filename
        for e in db.query(ImageCleanedExport).filter(ImageCleanedExport.image_dataset_id == ds.id).all()
    ]
    cleaned_dirs = []
    for r in db.query(ImageAnalysisRun).filter(ImageAnalysisRun.image_dataset_id == ds.id).all():
        qe = (r.summary_report or {}).get("quality_evaluation") or {}
        if isinstance(qe.get("after"), dict) and qe["after"].get("cleaned_dir_name"):
            cleaned_dirs.append(qe["after"]["cleaned_dir_name"])
        for val in (qe.get("exports") or {}).values():
            cd = ((val or {}).get("after") or {}).get("cleaned_dir_name")
            if cd:
                cleaned_dirs.append(cd)
    db.delete(ds)
    db.commit()
    delete_image_bundle(bundle_id)
    for cf in cleaned_files:
        delete_cleaned_file(cf)
    for cd in set(cleaned_dirs):
        delete_cleaned_image_dir(cd)
    return ImageDatasetDeleteResponse(
        message="Image dataset and associated analysis runs deleted successfully.",
        dataset_id=dataset_id,
    )
