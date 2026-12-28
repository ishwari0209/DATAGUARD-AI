"""Unified Dataset Classification, Staging & Merged Dataset/Analysis Listing Routes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import io
import logging
from pathlib import Path
import time
from typing import List, Literal, Optional, Tuple
import zipfile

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
from app.models.audio_dataset import (
    AudioAnalysisRun,
    AudioCorrectionSuggestion,
    AudioDataset,
)
from app.models.conversation_dataset import (
    ConversationAnalysisRun,
    ConversationCorrectionSuggestion,
    ConversationDataset,
)
from app.models.dataset import Dataset
from app.models.image_dataset import (
    ImageAnalysisRun,
    ImageCorrectionSuggestion,
    ImageDataset,
)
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
    UnifiedDelimiterPreviewRequest,
    UnifiedUploadClassificationResponse,
)
from app.services.dataset_classifier import classify_dataset_bytes
from app.services.classification_service import (
    execute_dataset_classification,
    make_classification_session_factory,
)
from app.services.dataset_classifier import (
    AUDIO_PIPELINE_AGENTS,
    AUDIO_SUPPORTED_EXTENSIONS,
    CONVERSATIONAL_PIPELINE_AGENTS,
    CONVERSATIONAL_SUPPORTED_EXTENSIONS,
    IMAGE_PIPELINE_AGENTS,
    IMAGE_SUPPORTED_EXTENSIONS,
    MULTIMODAL_PIPELINE_AGENTS,
    MULTIMODAL_SUPPORTED_EXTENSIONS,
    TABULAR_PIPELINE_AGENTS,
    TABULAR_SUPPORTED_EXTENSIONS,
    TEXT_PIPELINE_AGENTS,
    TEXT_SUPPORTED_EXTENSIONS,
    validate_unified_upload_only,
)
from app.services.conversation_preprocessing import preprocess_conversation_bytes
from app.services.audio_analysis_service import persist_audio_records
from app.services.audio_preprocessing import ingest_audio_bundle
from app.services.file_service import (
    delete_audio_bundle,
    delete_conversation_file,
    delete_image_bundle,
    delete_pending_raw_bytes,
    delete_stored_file,
    delete_text_file,
    resolve_pending_raw_path,
    save_conversation_file,
    save_pending_raw_bytes,
    save_text_file,
    save_validated_file,
)
from app.services.image_analysis_service import persist_image_records
from app.services.image_preprocessing import ingest_image_bundle, inspect_zip_manifest
from app.services.profiling_service import validate_and_profile_bytes
from app.services.text_preprocessing import preprocess_text_bytes
from app.utils.validators import DatasetValidationError, normalize_csv_delimiter, sanitize_display_filename

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Unified Datasets & Classification"])


def _to_classification_response(
    record: DatasetClassification,
    duplicate_prevented: bool = False,
) -> UnifiedUploadClassificationResponse:
    sigs = dict(record.signals or {})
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
        recommended_image_column=getattr(record, "recommended_image_column", None),
        recommended_audio_column=getattr(record, "recommended_audio_column", None),
        available_columns=list(record.available_columns or []),
        csv_delimiter=sigs.get("csv_delimiter"),
        csv_delimiter_label=sigs.get("csv_delimiter_label"),
        delimiter_ambiguous=bool(sigs.get("delimiter_ambiguous", False)),
        delimiter_candidates=list(sigs.get("delimiter_candidates") or []),
        signals=sigs,
        sample_preview=list(record.sample_preview or []),
        candidate_pipelines={
            "tabular": TABULAR_PIPELINE_AGENTS,
            "text": TEXT_PIPELINE_AGENTS,
            "image": IMAGE_PIPELINE_AGENTS,
            "audio": AUDIO_PIPELINE_AGENTS,
            "multimodal": MULTIMODAL_PIPELINE_AGENTS,
            "conversational": CONVERSATIONAL_PIPELINE_AGENTS,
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


async def _read_upload_bounded(upload: UploadFile, max_bytes: int, max_mb: int) -> bytes:
    chunks = []
    total_read = 0
    chunk_size = 1024 * 1024
    try:
        while True:
            chunk = await upload.read(chunk_size)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > max_bytes:
                raise HTTPException(
                    status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
                    detail=f"File exceeds maximum allowed size of {max_mb} MB.",
                )
            chunks.append(chunk)
    finally:
        await upload.close()
    return b"".join(chunks)


@router.post(
    "/datasets/unified/upload",
    response_model=UnifiedUploadClassificationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def unified_upload_and_classify(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(default=None),
    files: Optional[List[UploadFile]] = File(default=None),
    dataset_name: Optional[str] = Form(default=None),
    delimiter: Optional[str] = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Persist uploaded dataset (single file, ZIP, or multiple files) immediately and classify asynchronously."""
    upload_t0 = time.perf_counter()
    user_id = current_user.id

    settings = get_settings()
    max_bytes = settings.max_upload_size_bytes

    upload_list: List[UploadFile] = []
    if file is not None:
        upload_list.append(file)
    if files:
        upload_list.extend(files)
    if not upload_list:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please provide at least one file to upload.",
        )

    if len(upload_list) == 1:
        single_upload = upload_list[0]
        content = await _read_upload_bounded(single_upload, max_bytes, settings.MAX_UPLOAD_SIZE_MB)
        raw_name = single_upload.filename or "untitled"
        display_filename = raw_name
        if dataset_name and dataset_name.strip():
            custom = sanitize_display_filename(dataset_name.strip())
            orig_ext = raw_name.rsplit(".", 1)[-1].lower() if "." in raw_name else ""
            if orig_ext and not custom.lower().endswith(f".{orig_ext}"):
                display_filename = f"{custom}.{orig_ext}"
            else:
                display_filename = custom
        mime_type = (single_upload.content_type or "application/octet-stream").split(";")[0].strip()[:128]
    else:
        # Package multiple uploaded files into a lossless staging bundle ZIP preserving original names & bytes
        total_bytes = 0
        file_entries: List[Tuple[str, bytes]] = []
        seen_names: set[str] = set()
        for up in upload_list:
            up_bytes = await _read_upload_bounded(up, max_bytes, settings.MAX_UPLOAD_SIZE_MB)
            total_bytes += len(up_bytes)
            if total_bytes > max_bytes * 4:
                raise HTTPException(
                    status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
                    detail=f"Combined multi-file upload exceeds {settings.MAX_UPLOAD_SIZE_MB * 4} MB limit.",
                )
            raw_fn = (up.filename or f"file_{len(file_entries) + 1}").replace("\\", "/").strip("/")
            parts = [seg for seg in raw_fn.split("/") if seg and seg != "."]
            if len(parts) > 1 and ".." not in parts and ":" not in parts[0]:
                cname = "/".join(sanitize_display_filename(seg) for seg in parts)[:255]
            else:
                cname = sanitize_display_filename(up.filename or f"file_{len(file_entries) + 1}")
            if cname in seen_names:
                stem = Path(cname).stem
                suf = Path(cname).suffix
                parent = "" if "/" not in cname else f"{cname.rsplit('/', 1)[0]}/"
                cname = f"{parent}{stem}_{len(file_entries) + 1}{suf}"
            seen_names.add(cname)
            file_entries.append((cname, up_bytes))

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
            for cname, up_bytes in file_entries:
                zf.writestr(cname, up_bytes)
        content = buf.getvalue()
        base_label = (
            sanitize_display_filename(dataset_name.strip())
            if dataset_name and dataset_name.strip()
            else f"{Path(file_entries[0][0]).stem}_bundle"
        )
        if not base_label.lower().endswith(".bundle"):
            display_filename = f"{base_label}.bundle"
        else:
            display_filename = base_label
        mime_type = "application/zip"

    # Fast validation (<2ms) independent of heavy dataset parsing & classification
    clean_name, ext, supported_types = validate_unified_upload_only(
        raw_filename=display_filename,
        content=content,
    )
    requested_delim = normalize_csv_delimiter(delimiter)
    content_sha256 = hashlib.sha256(content).hexdigest()
    session_factory = make_classification_session_factory(db)

    # Duplicate upload / retry protection: reuse active or previously saved unconfirmed upload,
    # EXCEPT re-classify if the existing CSV record lacks delimiter metadata or caller supplied a different delimiter.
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
            existing_sigs = dict(existing.signals or {})
            is_csv_record = str(existing.file_type).lower() == "csv"
            stale_csv_meta = (
                is_csv_record
                and existing.status == "completed"
                and "csv_delimiter" not in existing_sigs
            )
            delimiter_override_changed = bool(
                is_csv_record
                and requested_delim
                and requested_delim != (existing_sigs.get("requested_delimiter") or existing_sigs.get("csv_delimiter"))
            )
            if (
                existing.status in ("pending", "processing", "completed")
                and not stale_csv_meta
                and not delimiter_override_changed
            ):
                logger.info(
                    "upload_duplicate_reused pending_id=%s status=%s filename=%s",
                    existing.pending_id,
                    existing.status,
                    clean_name,
                )
                return _to_classification_response(existing, duplicate_prevented=True)

            # Previously failed, stale pre-delimiter CSV, or caller overrode delimiter -> re-queue cleanly
            existing.status = "pending"
            existing.current_stage = "queued"
            existing.detected_type = None
            existing.confidence = None
            existing.is_ambiguous = False
            existing.is_mixed = False
            existing.classification_reason = None
            existing.available_columns = []
            existing.sample_preview = []
            existing.signals = {"requested_delimiter": requested_delim} if requested_delim else {}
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
                "upload_record_requeued pending_id=%s filename=%s stale_csv=%s delim_changed=%s",
                existing.pending_id,
                clean_name,
                stale_csv_meta,
                delimiter_override_changed,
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
        signals={"requested_delimiter": requested_delim} if requested_delim else {},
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


def _refresh_stale_csv_classification_if_needed(
    db: Session,
    record: DatasetClassification,
) -> DatasetClassification:
    """Re-classify legacy completed CSV pending records that lack delimiter metadata."""
    sigs = dict(record.signals or {})
    if (
        record.status == "completed"
        and str(record.file_type).lower() == "csv"
        and "csv_delimiter" not in sigs
    ):
        raw_path = resolve_pending_raw_path(record.stored_raw_filename)
        if raw_path.is_file():
            t0 = time.perf_counter()
            result = classify_dataset_bytes(
                raw_filename=record.filename,
                content=raw_path.read_bytes(),
                explicit_delimiter=sigs.get("requested_delimiter"),
            )
            record.detected_type = result.detected_type
            record.confidence = result.confidence
            record.is_ambiguous = result.is_ambiguous
            record.is_mixed = result.is_mixed
            record.classification_reason = result.classification_reason
            record.supported_types = result.supported_types
            record.recommended_text_column = result.recommended_text_column
            record.recommended_label_column = result.recommended_label_column
            record.recommended_image_column = result.recommended_image_column
            record.recommended_audio_column = result.recommended_audio_column
            record.available_columns = result.available_columns
            record.signals = result.signals
            record.sample_preview = result.sample_preview
            record.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            record.error_message = None
            db.commit()
            db.refresh(record)
    return record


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
    record = _refresh_stale_csv_classification_if_needed(db, record)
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
    record = _refresh_stale_csv_classification_if_needed(db, record)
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
    record = _refresh_stale_csv_classification_if_needed(db, record)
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
    "/datasets/unified/{pending_id}/preview-delimiter",
    response_model=UnifiedUploadClassificationResponse,
)
def preview_csv_with_delimiter(
    pending_id: str,
    payload: UnifiedDelimiterPreviewRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Re-inspect a staged CSV file with a manually selected delimiter without modifying raw bytes."""
    record = _get_owned_classification(db, pending_id, current_user)
    if str(record.file_type).lower() != "csv":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Delimiter selection only applies to CSV files.",
        )
    raw_path = resolve_pending_raw_path(record.stored_raw_filename)
    if not raw_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Preserved uploaded dataset file could not be located.",
        )
    norm_delim = normalize_csv_delimiter(payload.delimiter)
    t0 = time.perf_counter()
    content = raw_path.read_bytes()
    result = classify_dataset_bytes(
        raw_filename=record.filename,
        content=content,
        explicit_delimiter=norm_delim,
    )
    record.status = "completed"
    record.current_stage = "completed"
    record.detected_type = result.detected_type
    record.confidence = result.confidence
    record.is_ambiguous = result.is_ambiguous
    record.is_mixed = result.is_mixed
    record.classification_reason = result.classification_reason
    record.supported_types = result.supported_types
    record.recommended_text_column = result.recommended_text_column
    record.recommended_label_column = result.recommended_label_column
    record.recommended_image_column = result.recommended_image_column
    record.recommended_audio_column = result.recommended_audio_column
    record.available_columns = list(result.available_columns or [])
    record.signals = {**(result.signals or {}), "requested_delimiter": norm_delim, "delimiter_ambiguous": False}
    record.sample_preview = list(result.sample_preview or [])
    record.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    record.error_message = None
    db.commit()
    db.refresh(record)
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

    if confirmed == "audio" or (
        confirmed == "multimodal"
        and (
            getattr(record, "recommended_audio_column", None)
            or payload.selected_audio_column
            or (record.signals or {}).get("audio_count", 0) > 0
        )
    ):
        if file_type not in AUDIO_SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Format '.{file_type}' cannot be processed by the Audio pipeline.",
            )
        if file_type == "bundle":
            files_payload: List[Tuple[str, bytes]] = []
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                for info in zf.infolist():
                    if not info.is_dir():
                        files_payload.append((info.filename, zf.read(info.filename)))
            disp_name = final_name[:-7] if final_name.lower().endswith(".bundle") else final_name
        else:
            files_payload = [(final_name, content)]
            disp_name = final_name

        req_aud_col = payload.selected_audio_column or getattr(record, "recommended_audio_column", None)
        req_txt_col = (
            payload.selected_text_column
            if payload.selected_text_column is not None
            else record.recommended_text_column
        )
        req_lbl_col = (
            payload.selected_label_column
            if payload.selected_label_column is not None
            else record.recommended_label_column
        )

        preprocessed_aud = ingest_audio_bundle(
            files_payload=files_payload,
            dataset_mode=confirmed,
            selected_audio_column=req_aud_col,
            selected_transcript_column=req_txt_col,
            selected_label_column=req_lbl_col,
        )
        aud_ds = AudioDataset(
            user_id=current_user.id,
            filename=disp_name[:255],
            stored_bundle_id=preprocessed_aud.bundle_id,
            source_type=preprocessed_aud.source_type,
            dataset_mode=confirmed,
            file_type="zip" if file_type == "bundle" else file_type,
            file_size=len(content),
            total_audio_files=sum(1 for r in preprocessed_aud.records if r.audio_exists),
            total_records=len(preprocessed_aud.records),
            corrupted_audio_files=preprocessed_aud.audio_stats.get("corrupted_audio_files", 0),
            missing_audio_files=preprocessed_aud.audio_stats.get("missing_audio_files", 0),
            available_columns=preprocessed_aud.available_columns,
            selected_audio_column=preprocessed_aud.selected_audio_column,
            selected_transcript_column=preprocessed_aud.selected_transcript_column,
            selected_speaker_column=preprocessed_aud.selected_speaker_column,
            selected_label_column=preprocessed_aud.selected_label_column,
            metadata_filename=preprocessed_aud.metadata_filename,
            metadata_file_type=preprocessed_aud.metadata_file_type,
            audio_stats=preprocessed_aud.audio_stats,
        )
        stored_pending_file = record.stored_raw_filename
        try:
            db.add(aud_ds)
            db.flush()
            persist_audio_records(db, aud_ds.id, preprocessed_aud.records)
            db.delete(record)
            db.commit()
            db.refresh(aud_ds)
        except Exception as exc:
            db.rollback()
            delete_audio_bundle(preprocessed_aud.bundle_id)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to save audio dataset metadata.",
            ) from exc

        delete_pending_raw_bytes(stored_pending_file)
        return UnifiedConfirmResponse(
            confirmed_type=confirmed,
            dataset_id=aud_ds.id,
            filename=aud_ds.filename,
            preview_path=f"/audio-datasets/{aud_ds.id}",
            analysis_launch_path=f"/audio-datasets/{aud_ds.id}",
            selected_agents=(
                MULTIMODAL_PIPELINE_AGENTS if confirmed == "multimodal" else AUDIO_PIPELINE_AGENTS
            ),
        )

    if confirmed in {"image", "multimodal"}:
        if file_type not in IMAGE_SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Format '.{file_type}' cannot be processed by the Image/Multimodal pipeline.",
            )
        if file_type in {"csv", "xlsx", "xls", "json", "jsonl"}:
            allowed_types = set(record.supported_types or [])
            if confirmed not in allowed_types and not (payload.selected_image_column or getattr(record, "recommended_image_column", None)):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Uploaded tabular/text file does not contain a detected image URL column.",
                )
        elif confirmed == "multimodal" and file_type not in MULTIMODAL_SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Multimodal datasets require a ZIP, multi-file bundle, or structured table with image paths/URLs.",
            )

        if file_type == "bundle":
            files_payload: List[Tuple[str, bytes]] = []
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                for info in zf.infolist():
                    if not info.is_dir():
                        files_payload.append((info.filename, zf.read(info.filename)))
            disp_name = final_name[:-7] if final_name.lower().endswith(".bundle") else final_name
        else:
            files_payload = [(final_name, content)]
            disp_name = final_name

        req_img_col = payload.selected_image_column or getattr(record, "recommended_image_column", None)
        req_txt_col = (
            payload.selected_text_column
            if payload.selected_text_column is not None
            else record.recommended_text_column
        )
        req_lbl_col = (
            payload.selected_label_column
            if payload.selected_label_column is not None
            else record.recommended_label_column
        )

        preprocessed = ingest_image_bundle(
            files_payload=files_payload,
            dataset_mode=confirmed,
            selected_image_column=req_img_col,
            selected_text_column=req_txt_col,
            selected_label_column=req_lbl_col,
        )
        img_ds = ImageDataset(
            user_id=current_user.id,
            filename=disp_name[:255],
            stored_bundle_id=preprocessed.bundle_id,
            source_type=preprocessed.source_type,
            dataset_mode=confirmed,
            file_type="zip" if file_type == "bundle" else file_type,
            file_size=len(content),
            total_images=sum(1 for r in preprocessed.records if r.image_exists),
            total_records=len(preprocessed.records),
            corrupted_images=preprocessed.image_stats.get("corrupted_images", 0),
            missing_images=preprocessed.image_stats.get("missing_images", 0),
            available_columns=preprocessed.available_columns,
            selected_image_column=preprocessed.selected_image_column,
            selected_text_column=preprocessed.selected_text_column,
            selected_label_column=preprocessed.selected_label_column,
            metadata_filename=preprocessed.metadata_filename,
            metadata_file_type=preprocessed.metadata_file_type,
            image_stats=preprocessed.image_stats,
        )
        stored_pending_file = record.stored_raw_filename
        try:
            db.add(img_ds)
            db.flush()
            persist_image_records(db, img_ds.id, preprocessed.records)
            db.delete(record)
            db.commit()
            db.refresh(img_ds)
        except Exception as exc:
            db.rollback()
            delete_image_bundle(preprocessed.bundle_id)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to save image dataset metadata.",
            ) from exc

        delete_pending_raw_bytes(stored_pending_file)
        return UnifiedConfirmResponse(
            confirmed_type=confirmed,
            dataset_id=img_ds.id,
            filename=img_ds.filename,
            preview_path=f"/image-datasets/{img_ds.id}",
            analysis_launch_path=f"/image-datasets/{img_ds.id}",
            selected_agents=(
                MULTIMODAL_PIPELINE_AGENTS if confirmed == "multimodal" else IMAGE_PIPELINE_AGENTS
            ),
        )

    # Support single-metadata-file ZIP confirmation into Tabular, Text, or Conversational cleanly
    if file_type in {"zip", "bundle"} and confirmed in {"tabular", "text", "conversational"}:
        manifest = inspect_zip_manifest(content)
        if len(manifest["metadata_entries"]) == 1 and not manifest["image_entries"]:
            inner_name = manifest["metadata_entries"][0]
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                content = zf.read(inner_name)
            file_type = Path(inner_name).suffix.lower().lstrip(".")
            final_name = Path(inner_name).name

    if confirmed == "conversational":
        if file_type not in CONVERSATIONAL_SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Format '.{file_type}' cannot be processed by the Conversational pipeline. Supported: CSV, XLSX, JSON, JSONL.",
            )
        schema_sig = dict((record.signals or {}).get("conversation_schema") or {})
        conv_col = (
            payload.selected_conversation_column
            if payload.selected_conversation_column is not None
            else schema_sig.get("conversation_column")
        )
        turn_col = (
            payload.selected_turn_column
            if payload.selected_turn_column is not None
            else schema_sig.get("turn_column")
        )
        speaker_col = (
            payload.selected_speaker_column
            if payload.selected_speaker_column is not None
            else schema_sig.get("speaker_column") or record.recommended_label_column
        )
        msg_col = (
            payload.selected_text_column
            or schema_sig.get("message_column")
            or record.recommended_text_column
        )
        ts_col = (
            payload.selected_timestamp_column
            if payload.selected_timestamp_column is not None
            else schema_sig.get("timestamp_column")
        )
        preprocessed_conv = preprocess_conversation_bytes(
            raw_bytes=content,
            file_type=file_type,
            selected_conversation_column=conv_col,
            selected_turn_column=turn_col,
            selected_speaker_column=speaker_col,
            selected_message_column=msg_col,
            selected_timestamp_column=ts_col,
        )
        stored_filename, _ = save_conversation_file(content=content, file_type=file_type)
        mime_type = str(record.mime_type or "text/csv")[:128]
        conv_ds = ConversationDataset(
            user_id=current_user.id,
            filename=final_name,
            stored_filename=stored_filename,
            file_type=file_type,
            mime_type=mime_type,
            file_size=len(content),
            detected_encoding=preprocessed_conv.detected_encoding[:64],
            has_bom=preprocessed_conv.has_bom,
            encoding_issues=preprocessed_conv.encoding_issues,
            available_columns=preprocessed_conv.available_columns,
            selected_conversation_column=preprocessed_conv.selected_conversation_column,
            selected_turn_column=preprocessed_conv.selected_turn_column,
            selected_speaker_column=preprocessed_conv.selected_speaker_column,
            selected_message_column=preprocessed_conv.selected_message_column,
            selected_timestamp_column=preprocessed_conv.selected_timestamp_column,
            total_records=len(preprocessed_conv.records),
            total_conversations=preprocessed_conv.conversation_stats.get("total_conversations", 0),
            empty_messages=preprocessed_conv.conversation_stats.get("empty_messages", 0),
            malformed_records=len(preprocessed_conv.malformed_records),
            conversation_stats=preprocessed_conv.conversation_stats,
        )
        stored_pending_file = record.stored_raw_filename
        try:
            db.add(conv_ds)
            db.flush()
            db.delete(record)
            db.commit()
            db.refresh(conv_ds)
        except Exception as exc:
            db.rollback()
            delete_conversation_file(stored_filename)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to save conversational dataset metadata.",
            ) from exc

        delete_pending_raw_bytes(stored_pending_file)
        return UnifiedConfirmResponse(
            confirmed_type="conversational",
            dataset_id=conv_ds.id,
            filename=conv_ds.filename,
            preview_path=f"/conversation-datasets/{conv_ds.id}",
            analysis_launch_path=f"/conversation-datasets/{conv_ds.id}",
            selected_agents=CONVERSATIONAL_PIPELINE_AGENTS,
        )

    if confirmed == "tabular":
        if file_type not in TABULAR_SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Format '.{file_type}' cannot be processed by the Tabular pipeline. Supported: CSV, XLSX, XLS.",
            )
        sigs = dict(record.signals or {})
        selected_delim = normalize_csv_delimiter(payload.selected_delimiter) if payload.selected_delimiter else None
        if file_type == "csv" and sigs.get("delimiter_ambiguous") and not selected_delim and not sigs.get("requested_delimiter"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="CSV delimiter detection was ambiguous. Please select a delimiter (Comma, Semicolon, Tab, or Pipe) before confirming.",
            )
        eff_delim = selected_delim or sigs.get("requested_delimiter") or sigs.get("csv_delimiter")
        profiled = validate_and_profile_bytes(
            raw_filename=final_name,
            content=content,
            max_bytes=settings.max_upload_size_bytes,
            max_mb=settings.MAX_UPLOAD_SIZE_MB,
            preview_limit=settings.PREVIEW_MAX_ROWS,
            explicit_delimiter=eff_delim,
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
            csv_delimiter=profiled.csv_delimiter,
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
    type_filter: Literal["all", "tabular", "text", "image", "audio", "multimodal", "conversational"] = Query(default="all"),
    search: Optional[str] = Query(default=None, max_length=120),
    date_filter: Literal["all", "today", "7d", "30d"] = Query(default="all"),
    sort_by: Literal["created_at", "filename", "file_size", "record_count"] = Query(
        default="created_at"
    ),
    sort_order: Literal["asc", "desc"] = Query(default="desc"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Unified listing across Tabular, Text, Image, and Multimodal dataset models."""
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
    img_all = db.query(ImageDataset).filter(ImageDataset.user_id == current_user.id).all()
    aud_all = db.query(AudioDataset).filter(AudioDataset.user_id == current_user.id).all()
    conv_all = db.query(ConversationDataset).filter(ConversationDataset.user_id == current_user.id).all()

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

    img_runs = (
        db.query(ImageAnalysisRun)
        .filter(ImageAnalysisRun.user_id == current_user.id)
        .order_by(desc(ImageAnalysisRun.created_at), desc(ImageAnalysisRun.id))
        .all()
    )
    latest_img_run = {}
    for r in img_runs:
        if r.image_dataset_id not in latest_img_run:
            latest_img_run[r.image_dataset_id] = r

    aud_runs = (
        db.query(AudioAnalysisRun)
        .filter(AudioAnalysisRun.user_id == current_user.id)
        .order_by(desc(AudioAnalysisRun.created_at), desc(AudioAnalysisRun.id))
        .all()
    )
    latest_aud_run = {}
    for r in aud_runs:
        if r.audio_dataset_id not in latest_aud_run:
            latest_aud_run[r.audio_dataset_id] = r

    conv_runs = (
        db.query(ConversationAnalysisRun)
        .filter(ConversationAnalysisRun.user_id == current_user.id)
        .order_by(desc(ConversationAnalysisRun.created_at), desc(ConversationAnalysisRun.id))
        .all()
    )
    latest_conv_run = {}
    for r in conv_runs:
        if r.conversation_dataset_id not in latest_conv_run:
            latest_conv_run[r.conversation_dataset_id] = r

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
    img_corrections_approved = (
        db.query(ImageCorrectionSuggestion)
        .join(ImageAnalysisRun, ImageCorrectionSuggestion.image_analysis_run_id == ImageAnalysisRun.id)
        .filter(
            ImageAnalysisRun.user_id == current_user.id,
            ImageCorrectionSuggestion.status.in_(["approved", "applied"]),
        )
        .count()
    )
    aud_corrections_approved = (
        db.query(AudioCorrectionSuggestion)
        .join(AudioAnalysisRun, AudioCorrectionSuggestion.audio_analysis_run_id == AudioAnalysisRun.id)
        .filter(
            AudioAnalysisRun.user_id == current_user.id,
            AudioCorrectionSuggestion.status.in_(["approved", "applied"]),
        )
        .count()
    )
    conv_corrections_approved = (
        db.query(ConversationCorrectionSuggestion)
        .join(
            ConversationAnalysisRun,
            ConversationCorrectionSuggestion.conversation_analysis_run_id == ConversationAnalysisRun.id,
        )
        .filter(
            ConversationAnalysisRun.user_id == current_user.id,
            ConversationCorrectionSuggestion.status.in_(["approved", "applied"]),
        )
        .count()
    )
    corrections_approved = (
        tab_corrections_approved
        + text_corrections_approved
        + img_corrections_approved
        + aud_corrections_approved
        + conv_corrections_approved
    )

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

    if type_filter in {"all", "image", "multimodal"}:
        for ids in img_all:
            dmode = "multimodal" if ids.dataset_mode == "multimodal" else "image"
            if type_filter != "all" and dmode != type_filter:
                continue
            run = latest_img_run.get(ids.id)
            run_status = run.status if run else "not_analyzed"
            if run and run.status == "completed":
                q_eval = (run.summary_report or {}).get("quality_evaluation") or {}
                active_eval = q_eval.get("after") or q_eval.get("before") or {}
                run_score = active_eval.get("overall_score")
                quality_summary = {
                    "quality_score": run_score,
                    "total_issues": run.total_issues,
                    "label": (
                        f"Score {run_score}/100 • {run.total_issues} issues"
                        if run_score is not None
                        else f"{run.total_issues} issues detected"
                    ),
                }
            elif run:
                quality_summary = {"label": f"Analysis {run.status}"}
            else:
                quality_summary = {
                    "label": f"{ids.total_images} image(s) • Awaiting analysis"
                }

            items.append(
                UnifiedDatasetItem(
                    uid=f"{dmode}-{ids.id}",
                    id=ids.id,
                    dataset_type=dmode,  # type: ignore[arg-type]
                    filename=ids.filename,
                    file_type=ids.file_type,
                    file_size=ids.file_size,
                    record_count=ids.total_records,
                    column_count=len(ids.available_columns or []),
                    selected_text_column=ids.selected_text_column,
                    selected_label_column=ids.selected_label_column,
                    selected_image_column=ids.selected_image_column,
                    analysis_status=run_status,
                    latest_run_id=run.id if run else None,
                    quality_summary=quality_summary,
                    preview_path=f"/image-datasets/{ids.id}",
                    analysis_path=(
                        f"/image-analysis/{run.id}" if run else f"/image-datasets/{ids.id}"
                    ),
                    created_at=ids.created_at,
                )
            )

    if type_filter in {"all", "audio", "multimodal"}:
        for ads in aud_all:
            dmode = "multimodal" if ads.dataset_mode == "multimodal" else "audio"
            if type_filter != "all" and dmode != type_filter:
                continue
            run = latest_aud_run.get(ads.id)
            run_status = run.status if run else "not_analyzed"
            if run and run.status == "completed":
                q_eval = (run.summary_report or {}).get("quality_evaluation") or {}
                active_eval = q_eval.get("after") or q_eval.get("before") or {}
                run_score = active_eval.get("overall_score")
                quality_summary = {
                    "quality_score": run_score,
                    "total_issues": run.total_issues,
                    "label": (
                        f"Score {run_score}/100 • {run.total_issues} issues"
                        if run_score is not None
                        else f"{run.total_issues} issues detected"
                    ),
                }
            elif run:
                quality_summary = {"label": f"Analysis {run.status}"}
            else:
                quality_summary = {
                    "label": f"{ads.total_audio_files} audio file(s) • Awaiting analysis"
                }

            items.append(
                UnifiedDatasetItem(
                    uid=f"{dmode}-audio-{ads.id}",
                    id=ads.id,
                    dataset_type=dmode,  # type: ignore[arg-type]
                    filename=ads.filename,
                    file_type=ads.file_type,
                    file_size=ads.file_size,
                    record_count=ads.total_records,
                    column_count=len(ads.available_columns or []),
                    selected_text_column=ads.selected_transcript_column,
                    selected_label_column=ads.selected_label_column,
                    selected_audio_column=ads.selected_audio_column,
                    analysis_status=run_status,
                    latest_run_id=run.id if run else None,
                    quality_summary=quality_summary,
                    preview_path=f"/audio-datasets/{ads.id}",
                    analysis_path=(
                        f"/audio-analysis/{run.id}" if run else f"/audio-datasets/{ads.id}"
                    ),
                    created_at=ads.created_at,
                )
            )

    if type_filter in {"all", "conversational"}:
        for cds in conv_all:
            run = latest_conv_run.get(cds.id)
            run_status = run.status if run else "not_analyzed"
            quality_summary = {}
            if run and run.status == "completed":
                q_eval = (run.summary_report or {}).get("quality_evaluation") or {}
                active_eval = q_eval.get("after") or q_eval.get("before") or {}
                score = active_eval.get("overall_score")
                quality_summary = {
                    "quality_score": score,
                    "total_issues": run.total_issues,
                    "total_conversations": run.total_conversations,
                    "label": (
                        f"DQS {score}/100 • {run.total_issues} issues"
                        if score is not None
                        else f"{run.total_issues} issues"
                    ),
                }
            elif run:
                quality_summary = {"label": f"Analysis {run.status}"}
            else:
                quality_summary = {
                    "label": f"{cds.total_conversations} conversation(s) • {cds.total_records} turns",
                }
            items.append(
                UnifiedDatasetItem(
                    uid=f"conversational-{cds.id}",
                    id=cds.id,
                    dataset_type="conversational",
                    filename=cds.filename,
                    file_type=cds.file_type,
                    file_size=cds.file_size,
                    record_count=cds.total_records,
                    column_count=len(cds.available_columns or []),
                    selected_text_column=cds.selected_message_column,
                    selected_label_column=cds.selected_speaker_column,
                    analysis_status=run_status,
                    latest_run_id=run.id if run else None,
                    quality_summary=quality_summary,
                    preview_path=f"/conversation-datasets/{cds.id}",
                    analysis_path=(
                        f"/conversation-analysis/{run.id}"
                        if run
                        else f"/conversation-datasets/{cds.id}"
                    ),
                    created_at=cds.created_at,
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
    analyzed_img = sum(1 for r in latest_img_run.values() if r.status == "completed")
    analyzed_aud = sum(1 for r in latest_aud_run.values() if r.status == "completed")
    analyzed_conv = sum(1 for r in latest_conv_run.values() if r.status == "completed")
    issues_tab = sum(r.total_issues for r in latest_tab_run.values() if r.status == "completed")
    issues_text = sum(r.total_issues for r in latest_text_run.values() if r.status == "completed")
    issues_img = sum(r.total_issues for r in latest_img_run.values() if r.status == "completed")
    issues_aud = sum(r.total_issues for r in latest_aud_run.values() if r.status == "completed")
    issues_conv = sum(r.total_issues for r in latest_conv_run.values() if r.status == "completed")

    img_only_count = sum(1 for ids in img_all if ids.dataset_mode != "multimodal")
    aud_only_count = sum(1 for ads in aud_all if ads.dataset_mode != "multimodal")
    mm_count = sum(1 for ids in img_all if ids.dataset_mode == "multimodal") + sum(
        1 for ads in aud_all if ads.dataset_mode == "multimodal"
    )

    stats = UnifiedDashboardStats(
        total_datasets=len(tab_all) + len(text_all) + len(img_all) + len(aud_all) + len(conv_all),
        tabular_count=len(tab_all),
        text_count=len(text_all),
        image_count=img_only_count,
        audio_count=aud_only_count,
        multimodal_count=mm_count,
        conversational_count=len(conv_all),
        datasets_analyzed=analyzed_tab + analyzed_text + analyzed_img + analyzed_aud + analyzed_conv,
        issues_detected=issues_tab + issues_text + issues_img + issues_aud + issues_conv,
        corrections_approved=corrections_approved,
    )
    return UnifiedDatasetListResponse(
        datasets=filtered,
        total_count=len(filtered),
        stats=stats,
    )


@router.get("/analysis/unified", response_model=List[UnifiedAnalysisRunItem])
def list_unified_analyses(
    type_filter: Literal["all", "tabular", "text", "image", "audio", "multimodal", "conversational"] = Query(default="all"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Unified list of Tabular, Text, Image, and Multimodal analysis runs."""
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

    if type_filter in {"all", "image", "multimodal"}:
        img_rows = (
            db.query(ImageAnalysisRun, ImageDataset.filename, ImageDataset.file_type, ImageDataset.dataset_mode)
            .join(ImageDataset, ImageAnalysisRun.image_dataset_id == ImageDataset.id)
            .filter(ImageAnalysisRun.user_id == current_user.id)
            .all()
        )
        for irun, fname, ftype, dmode in img_rows:
            norm_mode = "multimodal" if dmode == "multimodal" else "image"
            if type_filter != "all" and norm_mode != type_filter:
                continue
            isuggs = (
                db.query(ImageCorrectionSuggestion.status)
                .filter(ImageCorrectionSuggestion.image_analysis_run_id == irun.id)
                .all()
            )
            ipending = sum(1 for (s,) in isuggs if s == "pending")
            iapproved = sum(1 for (s,) in isuggs if s == "approved")
            iapplied = sum(1 for (s,) in isuggs if s == "applied")
            q_eval = (irun.summary_report or {}).get("quality_evaluation") or {}
            active_eval = q_eval.get("after") or q_eval.get("before") or {}
            out.append(
                UnifiedAnalysisRunItem(
                    uid=f"{norm_mode}-{irun.id}",
                    run_id=irun.id,
                    dataset_id=irun.image_dataset_id,
                    dataset_type=norm_mode,  # type: ignore[arg-type]
                    dataset_filename=fname,
                    file_type=ftype,
                    dataset_version=None,
                    status=irun.status,
                    overall_score=active_eval.get("overall_score"),
                    total_issues=irun.total_issues,
                    affected_rows=irun.total_records,
                    pending_suggestions=ipending,
                    approved_suggestions=iapproved,
                    applied_suggestions=iapplied,
                    results_path=f"/image-analysis/{irun.id}",
                    created_at=irun.created_at,
                    completed_at=irun.completed_at,
                )
            )

    if type_filter in {"all", "audio", "multimodal"}:
        aud_rows = (
            db.query(AudioAnalysisRun, AudioDataset.filename, AudioDataset.file_type, AudioDataset.dataset_mode)
            .join(AudioDataset, AudioAnalysisRun.audio_dataset_id == AudioDataset.id)
            .filter(AudioAnalysisRun.user_id == current_user.id)
            .all()
        )
        for arun, fname, ftype, dmode in aud_rows:
            norm_mode = "multimodal" if dmode == "multimodal" else "audio"
            if type_filter != "all" and norm_mode != type_filter:
                continue
            asuggs = (
                db.query(AudioCorrectionSuggestion.status)
                .filter(AudioCorrectionSuggestion.audio_analysis_run_id == arun.id)
                .all()
            )
            apending = sum(1 for (s,) in asuggs if s == "pending")
            aapproved = sum(1 for (s,) in asuggs if s == "approved")
            aapplied = sum(1 for (s,) in asuggs if s == "applied")
            q_eval = (arun.summary_report or {}).get("quality_evaluation") or {}
            active_eval = q_eval.get("after") or q_eval.get("before") or {}
            out.append(
                UnifiedAnalysisRunItem(
                    uid=f"{norm_mode}-audio-{arun.id}",
                    run_id=arun.id,
                    dataset_id=arun.audio_dataset_id,
                    dataset_type=norm_mode,  # type: ignore[arg-type]
                    dataset_filename=fname,
                    file_type=ftype,
                    dataset_version=None,
                    status=arun.status,
                    overall_score=active_eval.get("overall_score"),
                    total_issues=arun.total_issues,
                    affected_rows=arun.total_records,
                    pending_suggestions=apending,
                    approved_suggestions=aapproved,
                    applied_suggestions=aapplied,
                    results_path=f"/audio-analysis/{arun.id}",
                    created_at=arun.created_at,
                    completed_at=arun.completed_at,
                )
            )

    if type_filter in {"all", "conversational"}:
        conv_rows = (
            db.query(ConversationAnalysisRun, ConversationDataset.filename, ConversationDataset.file_type)
            .join(ConversationDataset, ConversationAnalysisRun.conversation_dataset_id == ConversationDataset.id)
            .filter(ConversationAnalysisRun.user_id == current_user.id)
            .all()
        )
        for crun, fname, ftype in conv_rows:
            csuggs = (
                db.query(ConversationCorrectionSuggestion.status)
                .filter(ConversationCorrectionSuggestion.conversation_analysis_run_id == crun.id)
                .all()
            )
            cpending = sum(1 for (s,) in csuggs if s == "pending")
            capproved = sum(1 for (s,) in csuggs if s == "approved")
            capplied = sum(1 for (s,) in csuggs if s == "applied")
            q_eval = (crun.summary_report or {}).get("quality_evaluation") or {}
            active_eval = q_eval.get("after") or q_eval.get("before") or {}
            out.append(
                UnifiedAnalysisRunItem(
                    uid=f"conversational-{crun.id}",
                    run_id=crun.id,
                    dataset_id=crun.conversation_dataset_id,
                    dataset_type="conversational",
                    dataset_filename=fname,
                    file_type=ftype,
                    dataset_version=None,
                    status=crun.status,
                    overall_score=active_eval.get("overall_score"),
                    total_issues=crun.total_issues,
                    affected_rows=crun.total_records,
                    pending_suggestions=cpending,
                    approved_suggestions=capproved,
                    applied_suggestions=capplied,
                    results_path=f"/conversation-analysis/{crun.id}",
                    created_at=crun.created_at,
                    completed_at=crun.completed_at,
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
