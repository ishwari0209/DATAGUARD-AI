"""Authenticated API routes for Audio-Only & Audio-Multimodal Preview, Analysis, Corrections & Export."""

from __future__ import annotations

import csv
import io
import json
import math
from typing import Literal, Optional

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
from fastapi.responses import FileResponse, Response
from sqlalchemy import desc, func, or_
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import get_current_user
from app.database.connection import get_db
from app.models.audio_dataset import (
    AudioAnalysisRun,
    AudioCleanedExport,
    AudioCorrectionDecision,
    AudioCorrectionSuggestion,
    AudioDataset,
    AudioQualityIssue,
    AudioRecord,
)
from app.models.user import User
from app.schemas.audio_dataset import (
    AudioAnalysisConfigRequest,
    AudioAnalysisResultsResponse,
    AudioAnalysisRunResponse,
    AudioApplyCorrectionsResponse,
    AudioBulkDecisionRequest,
    AudioBulkDecisionResponse,
    AudioCleanedExportResponse,
    AudioColumnConfigRequest,
    AudioCorrectionDecisionLogRead,
    AudioCorrectionDecisionRequest,
    AudioCorrectionDecisionResponse,
    AudioCorrectionHistoryResponse,
    AudioCorrectionSuggestionResponse,
    AudioDatasetDeleteResponse,
    AudioDatasetPreviewResponse,
    AudioDatasetResponse,
    AudioQualityIssueResponse,
    AudioRecordPreview,
    AudioUndoRequest,
    AudioUndoResponse,
)
from app.services.audio_analysis_service import (
    apply_approved_audio_corrections,
    bulk_decide_audio_suggestions,
    compute_audio_suggestion_counts,
    decide_audio_suggestion,
    execute_audio_analysis_run,
    make_audio_session_factory,
    undo_audio_corrections,
    upload_replacement_audio,
)
from app.services.audio_evaluation_service import compute_audio_quality_scores
from app.services.file_service import (
    delete_audio_bundle,
    delete_cleaned_audio_dir,
    delete_cleaned_file,
    resolve_record_audio_disk_path,
    resolve_safe_audio_bundle_dir,
    resolve_safe_audio_member_path,
    resolve_safe_cleaned_audio_dir,
    resolve_safe_cleaned_path,
)

_AUDIO_MEDIA_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
    "ogg": "audio/ogg",
    "opus": "audio/opus",
    "m4a": "audio/mp4",
    "aac": "audio/aac",
    "aiff": "audio/aiff",
    "aif": "audio/aiff",
}

router = APIRouter(tags=["Audio & Audio-Multimodal Datasets"])


def _get_owned_audio_dataset(db: Session, dataset_id: int, current_user: User) -> AudioDataset:
    ds = (
        db.query(AudioDataset)
        .filter(AudioDataset.id == dataset_id, AudioDataset.user_id == current_user.id)
        .first()
    )
    if not ds:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio dataset not found.")
    return ds


def _get_owned_audio_run(db: Session, run_id: int, current_user: User) -> AudioAnalysisRun:
    run = (
        db.query(AudioAnalysisRun)
        .filter(AudioAnalysisRun.id == run_id, AudioAnalysisRun.user_id == current_user.id)
        .first()
    )
    if not run:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio analysis run not found.")
    return run


def _to_dataset_response(db: Session, dataset: AudioDataset) -> AudioDatasetResponse:
    latest_run = (
        db.query(AudioAnalysisRun.id, AudioAnalysisRun.status)
        .filter(AudioAnalysisRun.audio_dataset_id == dataset.id)
        .order_by(desc(AudioAnalysisRun.created_at), desc(AudioAnalysisRun.id))
        .first()
    )
    resp = AudioDatasetResponse.model_validate(dataset)
    if latest_run:
        resp.latest_run_id = latest_run[0]
        resp.latest_run_status = latest_run[1]
    return resp


@router.get("/audio-datasets/{dataset_id}", response_model=AudioDatasetResponse)
def get_audio_dataset_detail(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = _get_owned_audio_dataset(db, dataset_id, current_user)
    return _to_dataset_response(db, ds)


@router.get("/audio-datasets/{dataset_id}/preview", response_model=AudioDatasetPreviewResponse)
def preview_audio_dataset(
    dataset_id: int,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=24, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = _get_owned_audio_dataset(db, dataset_id, current_user)
    base_q = db.query(AudioRecord).filter(AudioRecord.audio_dataset_id == ds.id)
    total = base_q.count()
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    safe_page = min(page, total_pages)
    offset = (safe_page - 1) * page_size

    rows = (
        base_q.order_by(AudioRecord.row_number.asc(), AudioRecord.id.asc())
        .offset(offset)
        .limit(page_size)
        .all()
    )
    previews = [
        AudioRecordPreview(
            id=r.id,
            record_id=r.record_id,
            row_number=r.row_number,
            relative_path=r.relative_path,
            source_url=r.source_url,
            fetch_status=r.fetch_status,
            filename=r.filename,
            audio_exists=r.audio_exists,
            is_readable=r.is_readable,
            is_corrupted=r.is_corrupted,
            file_size=r.file_size,
            duration_seconds=r.duration_seconds,
            sample_rate=r.sample_rate,
            channels=r.channels,
            bit_depth=r.bit_depth,
            detected_format=r.detected_format,
            declared_extension=r.declared_extension,
            codec_info=r.codec_info,
            peak_amplitude=r.peak_amplitude,
            rms_volume_db=r.rms_volume_db,
            silence_pct=r.silence_pct,
            clipping_pct=r.clipping_pct,
            noise_floor_db=r.noise_floor_db,
            waveform_peaks=r.waveform_peaks or [],
            transcript=r.transcript,
            speaker_id=r.speaker_id,
            label=r.label,
            error_reason=r.error_reason,
            raw_record=r.raw_record or {},
            quality_metrics=r.quality_metrics or {},
        )
        for r in rows
    ]
    return AudioDatasetPreviewResponse(
        dataset=_to_dataset_response(db, ds),
        records=previews,
        total_records=total,
        page=safe_page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.patch("/audio-datasets/{dataset_id}/columns", response_model=AudioDatasetPreviewResponse)
def configure_audio_multimodal_columns(
    dataset_id: int,
    payload: AudioColumnConfigRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = _get_owned_audio_dataset(db, dataset_id, current_user)
    cols = list(ds.available_columns or [])
    for field_label, val in (
        ("audio column", payload.selected_audio_column),
        ("transcript column", payload.selected_transcript_column),
        ("speaker column", payload.selected_speaker_column),
        ("label column", payload.selected_label_column),
    ):
        if val and cols and val not in cols:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Selected {field_label} '{val}' is not present in dataset columns.",
            )

    if payload.selected_audio_column is not None:
        ds.selected_audio_column = payload.selected_audio_column or None
    if payload.selected_transcript_column is not None:
        ds.selected_transcript_column = payload.selected_transcript_column or None
    if payload.selected_speaker_column is not None:
        ds.selected_speaker_column = payload.selected_speaker_column or None
    if payload.selected_label_column is not None:
        ds.selected_label_column = payload.selected_label_column or None

    records = db.query(AudioRecord).filter(AudioRecord.audio_dataset_id == ds.id).all()
    for r in records:
        raw = r.raw_record or {}
        if ds.selected_label_column and ds.selected_label_column in raw:
            v = raw.get(ds.selected_label_column)
            r.has_label_field = True
            r.label = None if v is None else str(v)
        elif payload.selected_label_column == "":
            r.has_label_field = False
            r.label = None
        if ds.selected_transcript_column and ds.selected_transcript_column in raw:
            tv = raw.get(ds.selected_transcript_column)
            r.has_transcript_field = True
            r.transcript = None if tv is None else str(tv)
        elif payload.selected_transcript_column == "":
            r.has_transcript_field = False
            r.transcript = None
        if ds.selected_speaker_column and ds.selected_speaker_column in raw:
            sv = raw.get(ds.selected_speaker_column)
            r.speaker_id = None if sv is None else (str(sv).strip() or None)
        elif payload.selected_speaker_column == "":
            r.speaker_id = None

    db.commit()
    db.refresh(ds)
    return preview_audio_dataset(dataset_id=ds.id, page=1, page_size=24, current_user=current_user, db=db)


@router.post(
    "/audio-datasets/{dataset_id}/analyze",
    response_model=AudioAnalysisRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_audio_analysis(
    dataset_id: int,
    background_tasks: BackgroundTasks,
    payload: Optional[AudioAnalysisConfigRequest] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = _get_owned_audio_dataset(db, dataset_id, current_user)
    req = payload or AudioAnalysisConfigRequest()

    aud_col = req.audio_column or ds.selected_audio_column
    trn_col = req.transcript_column if req.transcript_column is not None else ds.selected_transcript_column
    spk_col = req.speaker_column if req.speaker_column is not None else ds.selected_speaker_column
    lbl_col = req.label_column if req.label_column is not None else ds.selected_label_column
    if trn_col == "":
        trn_col = None
    if spk_col == "":
        spk_col = None
    if lbl_col == "":
        lbl_col = None

    run = AudioAnalysisRun(
        audio_dataset_id=ds.id,
        user_id=current_user.id,
        dataset_mode=ds.dataset_mode,
        audio_column=aud_col,
        transcript_column=trn_col,
        speaker_column=spk_col,
        label_column=lbl_col,
        config=req.model_dump(),
        status="pending",
        current_stage="queued",
        total_records=ds.total_records,
        total_audio_files=ds.total_audio_files,
        total_issues=0,
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    session_factory = make_audio_session_factory(db)
    background_tasks.add_task(execute_audio_analysis_run, run.id, session_factory)
    return AudioAnalysisRunResponse.model_validate(run)


@router.get("/audio-analysis/{run_id}/status", response_model=AudioAnalysisRunResponse)
def get_audio_analysis_status(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_audio_run(db, run_id, current_user)
    return AudioAnalysisRunResponse.model_validate(run)


@router.get("/audio-analysis/{run_id}/results", response_model=AudioAnalysisResultsResponse)
def get_audio_analysis_results(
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
    run = _get_owned_audio_run(db, run_id, current_user)
    dataset = _get_owned_audio_dataset(db, run.audio_dataset_id, current_user)

    base_q = db.query(AudioQualityIssue).filter(AudioQualityIssue.audio_analysis_run_id == run.id)
    if category:
        base_q = base_q.filter(AudioQualityIssue.issue_category == category)
    if issue_type:
        base_q = base_q.filter(AudioQualityIssue.issue_type == issue_type)
    if severity:
        base_q = base_q.filter(AudioQualityIssue.severity == severity)
    if correction_status:
        norm_cs = correction_status.strip().lower()
        if norm_cs == "actionable":
            base_q = base_q.join(
                AudioCorrectionSuggestion,
                AudioCorrectionSuggestion.issue_id == AudioQualityIssue.id,
            ).filter(AudioCorrectionSuggestion.status.in_(["pending", "approved"]))
        elif norm_cs in {"pending", "approved", "rejected", "applied"}:
            base_q = base_q.join(
                AudioCorrectionSuggestion,
                AudioCorrectionSuggestion.issue_id == AudioQualityIssue.id,
            ).filter(AudioCorrectionSuggestion.status == norm_cs)
    if search and search.strip():
        term = f"%{search.strip()}%"
        base_q = base_q.filter(
            or_(
                AudioQualityIssue.record_id.ilike(term),
                AudioQualityIssue.audio_path.ilike(term),
                AudioQualityIssue.observed_value.ilike(term),
                AudioQualityIssue.explanation.ilike(term),
                AudioQualityIssue.issue_type.ilike(term),
            )
        )

    total_filtered = base_q.count()
    total_pages = max(1, math.ceil(total_filtered / page_size)) if total_filtered > 0 else 1
    safe_page = min(page, total_pages)
    offset = (safe_page - 1) * page_size

    issue_rows = (
        base_q.order_by(AudioQualityIssue.row_number.asc(), AudioQualityIssue.id.asc())
        .offset(offset)
        .limit(page_size)
        .all()
    )

    cat_rows = (
        db.query(AudioQualityIssue.issue_category, func.count(AudioQualityIssue.id))
        .filter(AudioQualityIssue.audio_analysis_run_id == run.id)
        .group_by(AudioQualityIssue.issue_category)
        .all()
    )
    cat_counts = {cat: cnt for cat, cnt in cat_rows}

    dup_rows = (
        db.query(AudioQualityIssue.issue_type, func.count(AudioQualityIssue.id))
        .filter(
            AudioQualityIssue.audio_analysis_run_id == run.id,
            AudioQualityIssue.issue_type.in_(
                ["exact_audio_duplicate", "near_audio_duplicate", "audio_label_conflict"]
            ),
        )
        .group_by(AudioQualityIssue.issue_type)
        .all()
    )
    dup_counts = {itype: cnt for itype, cnt in dup_rows}

    summary = dict(run.summary_report or {})
    sev_rows = (
        db.query(AudioQualityIssue.severity, func.count(AudioQualityIssue.id))
        .filter(AudioQualityIssue.audio_analysis_run_id == run.id)
        .group_by(AudioQualityIssue.severity)
        .all()
    )
    sev_counts = {"high": 0, "medium": 0, "low": 0}
    for sev, cnt in sev_rows:
        sev_counts[str(sev or "medium").lower()] = cnt

    type_rows = (
        db.query(AudioQualityIssue.issue_type, func.count(AudioQualityIssue.id))
        .filter(AudioQualityIssue.audio_analysis_run_id == run.id)
        .group_by(AudioQualityIssue.issue_type)
        .all()
    )
    issue_type_counts = {itype: cnt for itype, cnt in type_rows}

    records_with_issues = (
        db.query(func.count(func.distinct(AudioQualityIssue.row_number)))
        .filter(
            AudioQualityIssue.audio_analysis_run_id == run.id,
            AudioQualityIssue.row_number.isnot(None),
        )
        .scalar()
        or 0
    )
    total_rec_num = run.total_records or dataset.total_records
    healthy_records = max(0, int(total_rec_num) - int(records_with_issues))

    overview = {
        "dataset_mode": dataset.dataset_mode,
        "total_records": total_rec_num,
        "total_audio_files": run.total_audio_files or dataset.total_audio_files,
        "readable_audio_files": summary.get("readable_audio_files", 0),
        "corrupted_audio_files": dataset.corrupted_audio_files,
        "missing_audio_files": dataset.missing_audio_files,
        "healthy_records": healthy_records,
        "records_with_issues": int(records_with_issues),
        "total_issues": run.total_issues,
        "missing_audio_count": cat_counts.get("missing_audio", 0),
        "duplicate_audio_count": cat_counts.get("duplicate_audio", 0),
        "exact_duplicate_count": dup_counts.get("exact_audio_duplicate", 0),
        "near_duplicate_count": dup_counts.get("near_audio_duplicate", 0),
        "audio_label_conflict_count": dup_counts.get("audio_label_conflict", 0),
        "audio_signal_count": cat_counts.get("audio_signal", 0),
        "audio_metadata_count": cat_counts.get("audio_metadata", 0),
        "text_metadata_count": cat_counts.get("text_metadata", 0),
        "tabular_metadata_count": cat_counts.get("tabular_metadata", 0),
        "severity_counts": sev_counts,
        "category_counts": cat_counts,
        "issue_type_counts": issue_type_counts,
        "dominant_sample_rate": summary.get("dominant_sample_rate"),
        "dominant_channels": summary.get("dominant_channels"),
        "dominant_format": summary.get("dominant_format"),
        "near_duplicate_threshold": summary.get("near_duplicate_threshold"),
        "fingerprint_max_distance": summary.get("fingerprint_max_distance"),
    }

    all_suggestions = (
        db.query(AudioCorrectionSuggestion)
        .filter(AudioCorrectionSuggestion.audio_analysis_run_id == run.id)
        .order_by(AudioCorrectionSuggestion.row_number.asc(), AudioCorrectionSuggestion.id.asc())
        .all()
    )
    cleaned_exports = (
        db.query(AudioCleanedExport)
        .filter(
            AudioCleanedExport.audio_analysis_run_id == run.id,
            AudioCleanedExport.is_reverted.is_(False),
        )
        .order_by(desc(AudioCleanedExport.created_at), desc(AudioCleanedExport.id))
        .all()
    )

    quality_eval = summary.get("quality_evaluation")
    if quality_eval is None and run.status == "completed":
        all_iss = (
            db.query(AudioQualityIssue)
            .filter(AudioQualityIssue.audio_analysis_run_id == run.id)
            .all()
        )
        before_fallback = compute_audio_quality_scores(
            total_records=run.total_records or dataset.total_records,
            readable_audio_files=summary.get("readable_audio_files", 0),
            issues=[
                {
                    "issue_category": i.issue_category,
                    "issue_type": i.issue_type,
                    "record_id": i.record_id,
                    "row_number": i.row_number,
                    "audio_path": i.audio_path,
                    "matched_audio_path": i.matched_audio_path,
                    "details": i.details or {},
                }
                for i in all_iss
            ],
            dataset_mode=dataset.dataset_mode,
            stage="before_correction",
            dataset_version="original",
        )
        quality_eval = {"before": before_fallback, "after": None, "comparison": None, "exports": {}}

    return AudioAnalysisResultsResponse(
        run=AudioAnalysisRunResponse.model_validate(run),
        dataset=_to_dataset_response(db, dataset),
        overview=overview,
        issues=[AudioQualityIssueResponse.model_validate(r) for r in issue_rows],
        total_filtered_issues=total_filtered,
        page=safe_page,
        page_size=page_size,
        total_pages=total_pages,
        suggestions=[AudioCorrectionSuggestionResponse.model_validate(s) for s in all_suggestions],
        suggestion_counts=compute_audio_suggestion_counts(all_suggestions),
        cleaned_exports=[AudioCleanedExportResponse.model_validate(e) for e in cleaned_exports],
        quality_evaluation=quality_eval,
    )


@router.get("/audio-analysis/{run_id}/suggestions", response_model=list[AudioCorrectionSuggestionResponse])
def get_audio_suggestions(
    run_id: int,
    status_filter: Optional[str] = Query(default=None, alias="status"),
    category: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_audio_run(db, run_id, current_user)
    q = db.query(AudioCorrectionSuggestion).filter(AudioCorrectionSuggestion.audio_analysis_run_id == run.id)
    if status_filter:
        q = q.filter(AudioCorrectionSuggestion.status == status_filter)
    if category:
        q = q.filter(AudioCorrectionSuggestion.issue_category == category)
    items = q.order_by(AudioCorrectionSuggestion.row_number.asc(), AudioCorrectionSuggestion.id.asc()).all()
    return [AudioCorrectionSuggestionResponse.model_validate(s) for s in items]


@router.post("/audio-suggestions/{suggestion_id}/decision", response_model=AudioCorrectionDecisionResponse)
def decide_audio_suggestion_endpoint(
    suggestion_id: int,
    payload: AudioCorrectionDecisionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    sugg = (
        db.query(AudioCorrectionSuggestion)
        .join(AudioAnalysisRun, AudioCorrectionSuggestion.audio_analysis_run_id == AudioAnalysisRun.id)
        .filter(AudioCorrectionSuggestion.id == suggestion_id, AudioAnalysisRun.user_id == current_user.id)
        .first()
    )
    if not sugg:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio suggestion not found.")

    updated = decide_audio_suggestion(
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
    return AudioCorrectionDecisionResponse(
        message=f"Audio suggestion {updated.status}.",
        suggestion=AudioCorrectionSuggestionResponse.model_validate(updated),
    )


@router.post("/audio-suggestions/{suggestion_id}/replace-audio", response_model=AudioCorrectionDecisionResponse)
async def upload_replacement_audio_endpoint(
    suggestion_id: int,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    sugg = (
        db.query(AudioCorrectionSuggestion)
        .join(AudioAnalysisRun, AudioCorrectionSuggestion.audio_analysis_run_id == AudioAnalysisRun.id)
        .filter(AudioCorrectionSuggestion.id == suggestion_id, AudioAnalysisRun.user_id == current_user.id)
        .first()
    )
    if not sugg:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio suggestion not found.")

    ds = _get_owned_audio_dataset(db, sugg.audio_dataset_id, current_user)
    settings = get_settings()
    content = await file.read()
    await file.close()
    if len(content) > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
            detail=f"Replacement audio exceeds {settings.MAX_UPLOAD_SIZE_MB} MB limit.",
        )

    updated = upload_replacement_audio(
        suggestion=sugg,
        dataset=ds,
        raw_filename=file.filename or "replacement.wav",
        content=content,
        current_user=current_user,
        db=db,
    )
    return AudioCorrectionDecisionResponse(
        message=f"Replacement audio '{updated.replacement_filename}' uploaded and approved.",
        suggestion=AudioCorrectionSuggestionResponse.model_validate(updated),
    )


@router.post("/audio-analysis/{run_id}/suggestions/bulk-decision", response_model=AudioBulkDecisionResponse)
def bulk_decide_audio_suggestions_endpoint(
    run_id: int,
    payload: AudioBulkDecisionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_audio_run(db, run_id, current_user)
    res = bulk_decide_audio_suggestions(
        run=run,
        suggestion_ids=payload.suggestion_ids,
        decision=payload.decision,
        notes=payload.notes,
        current_user=current_user,
        db=db,
    )
    return AudioBulkDecisionResponse(
        message=f"Updated {len(res['updated'])} suggestion(s) as {payload.decision}.",
        updated_count=len(res["updated"]),
        skipped_manual_review_ids=res["skipped_manual_review_ids"],
        suggestions=[AudioCorrectionSuggestionResponse.model_validate(s) for s in res["updated"]],
    )


@router.post("/audio-analysis/{run_id}/apply-corrections", response_model=AudioApplyCorrectionsResponse)
def apply_audio_corrections_endpoint(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_audio_run(db, run_id, current_user)
    export_rec, applied_suggs, quality_eval = apply_approved_audio_corrections(
        run_id=run_id,
        current_user=current_user,
        db=db,
    )
    return AudioApplyCorrectionsResponse(
        message=f"Applied {len(applied_suggs)} correction(s) to '{export_rec.filename}'.",
        applied_count=len(applied_suggs),
        cleaned_export=AudioCleanedExportResponse.model_validate(export_rec),
        suggestions=[AudioCorrectionSuggestionResponse.model_validate(s) for s in applied_suggs],
        quality_evaluation=quality_eval,
    )


@router.post("/audio-analysis/{run_id}/undo", response_model=AudioUndoResponse)
def undo_audio_corrections_endpoint(
    run_id: int,
    payload: Optional[AudioUndoRequest] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_audio_run(db, run_id, current_user)
    req = payload or AudioUndoRequest()
    res = undo_audio_corrections(
        run_id=run_id,
        current_user=current_user,
        db=db,
        export_id=req.export_id,
        suggestion_id=req.suggestion_id,
        target_status=req.target_status,
        notes=req.notes,
    )
    return AudioUndoResponse(
        message=f"Reverted {res['reverted_count']} applied correction(s).",
        reverted_count=res["reverted_count"],
        reverted_suggestion_ids=res["reverted_suggestion_ids"],
        active_export=(
            AudioCleanedExportResponse.model_validate(res["active_export"])
            if res["active_export"]
            else None
        ),
        suggestions=[AudioCorrectionSuggestionResponse.model_validate(s) for s in res["suggestions"]],
        quality_evaluation=res.get("quality_evaluation"),
    )


@router.get("/audio-analysis/{run_id}/history", response_model=AudioCorrectionHistoryResponse)
def get_audio_correction_history_endpoint(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_audio_run(db, run_id, current_user)
    logs = (
        db.query(AudioCorrectionDecision)
        .filter(AudioCorrectionDecision.audio_analysis_run_id == run.id)
        .order_by(desc(AudioCorrectionDecision.decided_at), desc(AudioCorrectionDecision.id))
        .all()
    )
    exports = (
        db.query(AudioCleanedExport)
        .filter(AudioCleanedExport.audio_analysis_run_id == run.id)
        .order_by(desc(AudioCleanedExport.created_at), desc(AudioCleanedExport.id))
        .all()
    )
    return AudioCorrectionHistoryResponse(
        run_id=run.id,
        history_batches=list((run.summary_report or {}).get("correction_history") or []),
        decision_logs=[AudioCorrectionDecisionLogRead.model_validate(l) for l in logs],
        cleaned_exports=[AudioCleanedExportResponse.model_validate(e) for e in exports],
    )


@router.get("/audio-analysis/{run_id}/cleaned/download")
def download_cleaned_audio_dataset_endpoint(
    run_id: int,
    export_id: Optional[int] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = _get_owned_audio_run(db, run_id, current_user)
    q = db.query(AudioCleanedExport).filter(
        AudioCleanedExport.audio_analysis_run_id == run.id,
        AudioCleanedExport.user_id == current_user.id,
        AudioCleanedExport.is_reverted.is_(False),
    )
    if export_id is not None:
        q = q.filter(AudioCleanedExport.id == export_id)
    exp = q.order_by(desc(AudioCleanedExport.created_at), desc(AudioCleanedExport.id)).first()
    if not exp:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active cleaned audio dataset export found for this run.",
        )

    file_path = resolve_safe_cleaned_path(exp.stored_filename)
    if not file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Cleaned audio export file is no longer present on disk.",
        )
    export_filename = exp.filename
    db.rollback()
    return FileResponse(path=str(file_path), media_type="application/zip", filename=export_filename)


@router.get("/audio-datasets/{dataset_id}/records/{record_id}/audio")
def stream_audio_record_endpoint(
    dataset_id: int,
    record_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = _get_owned_audio_dataset(db, dataset_id, current_user)
    rec = (
        db.query(AudioRecord)
        .filter(AudioRecord.audio_dataset_id == ds.id, AudioRecord.record_id == record_id)
        .first()
    )
    if not rec or not rec.relative_path or not rec.audio_exists:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio file unavailable for this record.")
    bundle_dir = resolve_safe_audio_bundle_dir(ds.stored_bundle_id)
    file_path = resolve_record_audio_disk_path(bundle_dir, rec.relative_path)
    if not file_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio file missing on disk.")
    ext = file_path.suffix.lower().lstrip(".")
    return FileResponse(path=str(file_path), media_type=_AUDIO_MEDIA_TYPES.get(ext, "application/octet-stream"))


@router.get("/audio-analysis/{run_id}/cleaned/records/{record_id}/audio")
def stream_cleaned_audio_record_endpoint(
    run_id: int,
    record_id: str,
    export_id: Optional[int] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Stream an enhanced/cleaned audio file from the separate cleaned output directory for Before/After playback."""
    run = _get_owned_audio_run(db, run_id, current_user)
    q = db.query(AudioCleanedExport).filter(
        AudioCleanedExport.audio_analysis_run_id == run.id,
        AudioCleanedExport.user_id == current_user.id,
        AudioCleanedExport.is_reverted.is_(False),
    )
    if export_id is not None:
        q = q.filter(AudioCleanedExport.id == export_id)
    exp = q.order_by(desc(AudioCleanedExport.created_at), desc(AudioCleanedExport.id)).first()
    if not exp:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active cleaned audio export found.",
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
            detail="Cleaned audio directory is unavailable for this export.",
        )

    cleaned_dir = resolve_safe_cleaned_audio_dir(cleaned_dir_name)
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
            detail="Processed cleaned audio not found for this record.",
        )
    target_path = resolve_safe_audio_member_path(cleaned_dir, rel_path)
    if not target_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Processed cleaned audio file missing on disk.",
        )
    ext = target_path.suffix.lower().lstrip(".")
    return FileResponse(path=str(target_path), media_type=_AUDIO_MEDIA_TYPES.get(ext, "application/octet-stream"))


@router.get("/audio-analysis/{run_id}/report/download")
def download_audio_quality_report_endpoint(
    run_id: int,
    format: Literal["json", "csv"] = Query(default="json"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Generate a downloadable JSON or CSV quality report with evaluation results and correction history."""
    run = _get_owned_audio_run(db, run_id, current_user)
    dataset = _get_owned_audio_dataset(db, run.audio_dataset_id, current_user)
    issues = (
        db.query(AudioQualityIssue)
        .filter(AudioQualityIssue.audio_analysis_run_id == run.id)
        .order_by(AudioQualityIssue.row_number.asc(), AudioQualityIssue.id.asc())
        .all()
    )
    suggestions = (
        db.query(AudioCorrectionSuggestion)
        .filter(AudioCorrectionSuggestion.audio_analysis_run_id == run.id)
        .order_by(AudioCorrectionSuggestion.row_number.asc(), AudioCorrectionSuggestion.id.asc())
        .all()
    )
    decisions = (
        db.query(AudioCorrectionDecision)
        .filter(AudioCorrectionDecision.audio_analysis_run_id == run.id)
        .order_by(desc(AudioCorrectionDecision.decided_at), desc(AudioCorrectionDecision.id))
        .all()
    )
    exports = (
        db.query(AudioCleanedExport)
        .filter(AudioCleanedExport.audio_analysis_run_id == run.id)
        .order_by(desc(AudioCleanedExport.created_at), desc(AudioCleanedExport.id))
        .all()
    )
    sugg_by_issue = {s.issue_id: s for s in suggestions if s.issue_id is not None}

    if format == "csv":
        buf = io.StringIO(newline="")
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(
            [
                "issue_id",
                "record_id",
                "row_number",
                "audio_path",
                "agent_name",
                "issue_category",
                "issue_type",
                "severity",
                "observed_value",
                "explanation",
                "recommended_action",
                "suggestion_status",
                "edited_or_suggested_value",
                "confidence",
            ]
        )
        for iss in issues:
            s = sugg_by_issue.get(iss.id)
            writer.writerow(
                [
                    iss.id,
                    iss.record_id,
                    iss.row_number,
                    iss.audio_path or "",
                    iss.agent_name,
                    iss.issue_category,
                    iss.issue_type,
                    iss.severity,
                    iss.observed_value or "",
                    iss.explanation,
                    s.recommended_action if s else (iss.suggested_action or ""),
                    s.status if s else "",
                    (s.edited_value or s.replacement_filename or s.suggested_value or "") if s else "",
                    s.confidence if s else "",
                ]
            )
        fname = f"audio_quality_report_run_{run.id}.csv"
        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    summary = dict(run.summary_report or {})
    report_payload = {
        "report_type": "DataGuard AI Audio Quality Report",
        "run_id": run.id,
        "dataset": {
            "id": dataset.id,
            "filename": dataset.filename,
            "dataset_mode": dataset.dataset_mode,
            "source_type": dataset.source_type,
            "file_type": dataset.file_type,
            "file_size": dataset.file_size,
            "total_records": dataset.total_records,
            "total_audio_files": dataset.total_audio_files,
            "corrupted_audio_files": dataset.corrupted_audio_files,
            "missing_audio_files": dataset.missing_audio_files,
            "audio_stats": dataset.audio_stats or {},
        },
        "analysis": {
            "status": run.status,
            "started_at": run.started_at.isoformat() if run.started_at else None,
            "completed_at": run.completed_at.isoformat() if run.completed_at else None,
            "total_issues": run.total_issues,
            "category_counts": summary.get("category_counts", {}),
            "severity_counts": summary.get("severity_counts", {}),
            "duplicate_breakdown": summary.get("duplicate_breakdown", {}),
            "agent_states": run.agent_states or {},
        },
        "quality_evaluation": summary.get("quality_evaluation"),
        "correction_summary": compute_audio_suggestion_counts(suggestions),
        "correction_history": summary.get("correction_history", []),
        "decision_logs": [
            {
                "id": d.id,
                "suggestion_id": d.suggestion_id,
                "decision": d.decision,
                "before_value": d.before_value,
                "after_value": d.after_value,
                "notes": d.notes,
                "decided_at": d.decided_at.isoformat() if d.decided_at else None,
            }
            for d in decisions
        ],
        "cleaned_exports": [
            {
                "id": e.id,
                "filename": e.filename,
                "file_size": e.file_size,
                "total_records": e.total_records,
                "total_audio_files": e.total_audio_files,
                "removed_count": e.removed_count,
                "replaced_count": e.replaced_count,
                "applied_corrections_count": e.applied_corrections_count,
                "is_reverted": e.is_reverted,
                "created_at": e.created_at.isoformat() if e.created_at else None,
            }
            for e in exports
        ],
        "issues": [
            {
                "id": iss.id,
                "record_id": iss.record_id,
                "row_number": iss.row_number,
                "audio_path": iss.audio_path,
                "agent_name": iss.agent_name,
                "issue_category": iss.issue_category,
                "issue_type": iss.issue_type,
                "severity": iss.severity,
                "observed_value": iss.observed_value,
                "matched_record_id": iss.matched_record_id,
                "matched_audio_path": iss.matched_audio_path,
                "similarity_score": iss.similarity_score,
                "explanation": iss.explanation,
                "details": iss.details or {},
                "suggestion": (
                    {
                        "id": sugg_by_issue[iss.id].id,
                        "recommended_action": sugg_by_issue[iss.id].recommended_action,
                        "status": sugg_by_issue[iss.id].status,
                        "suggested_value": sugg_by_issue[iss.id].suggested_value,
                        "edited_value": sugg_by_issue[iss.id].edited_value,
                        "replacement_filename": sugg_by_issue[iss.id].replacement_filename,
                        "confidence": sugg_by_issue[iss.id].confidence,
                        "reasoning": sugg_by_issue[iss.id].reasoning,
                    }
                    if iss.id in sugg_by_issue
                    else None
                ),
            }
            for iss in issues
        ],
    }
    fname = f"audio_quality_report_run_{run.id}.json"
    return Response(
        content=json.dumps(report_payload, indent=2, ensure_ascii=False),
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@router.delete("/audio-datasets/{dataset_id}", response_model=AudioDatasetDeleteResponse)
def delete_audio_dataset_endpoint(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = _get_owned_audio_dataset(db, dataset_id, current_user)
    bundle_id = ds.stored_bundle_id
    cleaned_files = [
        e.stored_filename
        for e in db.query(AudioCleanedExport).filter(AudioCleanedExport.audio_dataset_id == ds.id).all()
    ]
    cleaned_dirs = []
    for r in db.query(AudioAnalysisRun).filter(AudioAnalysisRun.audio_dataset_id == ds.id).all():
        qe = (r.summary_report or {}).get("quality_evaluation") or {}
        if isinstance(qe.get("after"), dict) and qe["after"].get("cleaned_dir_name"):
            cleaned_dirs.append(qe["after"]["cleaned_dir_name"])
        for val in (qe.get("exports") or {}).values():
            cd = ((val or {}).get("after") or {}).get("cleaned_dir_name")
            if cd:
                cleaned_dirs.append(cd)
    db.delete(ds)
    db.commit()
    delete_audio_bundle(bundle_id)
    for cf in cleaned_files:
        delete_cleaned_file(cf)
    for cd in set(cleaned_dirs):
        delete_cleaned_audio_dir(cd)
    return AudioDatasetDeleteResponse(
        message="Audio dataset and associated analysis runs deleted successfully.",
        dataset_id=dataset_id,
    )
