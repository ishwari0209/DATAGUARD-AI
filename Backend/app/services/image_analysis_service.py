"""Image & Multimodal Analysis, Inline Correction Lifecycle, Export & Before/After Evaluation Service."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import posixpath
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from urllib.parse import urlsplit

from fastapi import HTTPException, status
from PIL import Image
from sqlalchemy import desc
from sqlalchemy.orm import Session, sessionmaker

from app.agents.image.image_supervisor import (
    initial_image_agent_states,
    initial_multimodal_agent_states,
    run_image_detection_pipeline,
    run_multimodal_detection_pipeline,
)
from app.evaluation.efficiency_metrics import track_pipeline_resources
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
from app.services.file_service import (
    delete_cleaned_file,
    delete_cleaned_image_dir,
    resolve_record_image_disk_path,
    resolve_safe_cleaned_image_dir,
    resolve_safe_image_bundle_dir,
    resolve_safe_image_member_path,
    save_cleaned_file,
)
from app.services.image_correction_processor import (
    IMAGE_PROCESSING_ACTIONS,
    IMAGE_TRANSFORM_ORDER,
    apply_single_image_operation,
    parse_dimensions_spec,
)
from app.services.image_url_service import (
    fetch_and_cache_image_url,
    validate_url_and_resolve,
)
from app.services.image_evaluation_service import (
    build_image_quality_comparison,
    compute_image_quality_scores,
)
from app.services.image_preprocessing import (
    EXT_TO_PIL_FORMAT,
    PreprocessedImageDataset,
    PreprocessedImageRecord,
    inspect_single_image_file,
)
from app.utils.validators import DatasetValidationError, sanitize_display_filename

logger = logging.getLogger(__name__)
_IMG_PROGRESS_LOCK = threading.Lock()

_DELETE_ACTIONS = {"remove_row", "keep_original_delete_copy", "delete_copies"}
_RESTRICTED_MANUAL_TYPES = {
    "near_image_duplicate",
    "image_label_conflict",
}


def make_image_session_factory(db: Session) -> Callable[[], Session]:
    bind = db.get_bind()
    return sessionmaker(autocommit=False, autoflush=False, bind=bind)


def compute_image_suggestion_counts(suggestions: List[ImageCorrectionSuggestion]) -> Dict[str, int]:
    counts = {
        "total": len(suggestions),
        "pending": 0,
        "approved": 0,
        "rejected": 0,
        "applied": 0,
        "safe_bulk_pending": 0,
        "manual_review_pending": 0,
    }
    for s in suggestions:
        st = (s.status or "pending").lower()
        if st in counts:
            counts[st] += 1
        if st == "pending":
            if (
                not s.requires_manual_review
                and float(s.confidence or 0.0) >= 0.85
                and s.issue_type not in _RESTRICTED_MANUAL_TYPES
                and s.recommended_action not in {"replace_image", "edit_url", "replace_url"}
            ):
                counts["safe_bulk_pending"] += 1
            else:
                counts["manual_review_pending"] += 1
    return counts


def persist_image_records(
    db: Session,
    image_dataset_id: int,
    records: List[PreprocessedImageRecord],
) -> None:
    objs = [
        ImageRecord(
            image_dataset_id=image_dataset_id,
            record_id=rec.record_id[:128],
            row_number=rec.row_number,
            relative_path=rec.relative_path[:512] if rec.relative_path else None,
            source_url=rec.source_url,
            fetch_status=rec.fetch_status[:48] if rec.fetch_status else None,
            filename=rec.filename[:255],
            thumbnail_filename=rec.thumbnail_filename[:255] if rec.thumbnail_filename else None,
            image_exists=rec.image_exists,
            is_readable=rec.is_readable,
            is_corrupted=rec.is_corrupted,
            file_size=int(rec.file_size or 0),
            sha256_hash=rec.sha256_hash,
            phash=rec.phash,
            width=rec.width,
            height=rec.height,
            aspect_ratio=rec.aspect_ratio,
            detected_format=rec.detected_format,
            declared_extension=rec.declared_extension,
            color_mode=rec.color_mode,
            label=rec.label[:255] if rec.label else None,
            has_label_field=rec.has_label_field,
            text_value=rec.text_value,
            error_reason=rec.error_reason,
            raw_record=rec.raw_record or {},
            quality_metrics=rec.quality_metrics or {},
            folder_label=rec.folder_label[:255] if rec.folder_label else None,
        )
        for rec in records
    ]
    if objs:
        db.bulk_save_objects(objs)


def reconstruct_preprocessed_dataset(
    dataset: ImageDataset,
    db_records: List[ImageRecord],
) -> PreprocessedImageDataset:
    bundle_dir = resolve_safe_image_bundle_dir(dataset.stored_bundle_id)
    extracted_dir = bundle_dir / "extracted"
    recs = [
        PreprocessedImageRecord(
            record_id=r.record_id,
            row_number=r.row_number,
            relative_path=r.relative_path,
            source_url=r.source_url,
            fetch_status=r.fetch_status,
            filename=r.filename,
            image_exists=r.image_exists,
            is_readable=r.is_readable,
            is_corrupted=r.is_corrupted,
            file_size=int(r.file_size or 0),
            sha256_hash=r.sha256_hash,
            phash=r.phash,
            width=r.width,
            height=r.height,
            aspect_ratio=r.aspect_ratio,
            detected_format=r.detected_format,
            declared_extension=r.declared_extension,
            color_mode=r.color_mode,
            thumbnail_filename=r.thumbnail_filename,
            label=r.label,
            has_label_field=r.has_label_field,
            text_value=r.text_value,
            error_reason=r.error_reason,
            raw_record=dict(r.raw_record or {}),
            quality_metrics=dict(r.quality_metrics or {}),
            folder_label=r.folder_label,
        )
        for r in db_records
    ]
    return PreprocessedImageDataset(
        dataset_mode=dataset.dataset_mode,
        source_type=dataset.source_type,
        bundle_id=dataset.stored_bundle_id,
        extracted_dir=extracted_dir,
        records=recs,
        available_columns=list(dataset.available_columns or []),
        selected_image_column=dataset.selected_image_column,
        selected_text_column=dataset.selected_text_column,
        selected_label_column=dataset.selected_label_column,
        metadata_filename=dataset.metadata_filename,
        metadata_file_type=dataset.metadata_file_type,
        image_stats=dict(dataset.image_stats or {}),
    )


def execute_image_analysis_run(
    run_id: int,
    session_factory: Callable[[], Session],
) -> None:
    """Execute Image or Multimodal LangGraph pipeline using short-lived DB sessions."""
    with session_factory() as db:
        run = db.query(ImageAnalysisRun).filter(ImageAnalysisRun.id == run_id).first()
        if not run:
            return
        dataset = db.query(ImageDataset).filter(ImageDataset.id == run.image_dataset_id).first()
        if not dataset:
            run.status = "failed"
            run.current_stage = "failed"
            run.error_message = "Associated image dataset not found."
            run.completed_at = datetime.now(timezone.utc)
            db.commit()
            return

        db_records = (
            db.query(ImageRecord)
            .filter(ImageRecord.image_dataset_id == dataset.id)
            .order_by(ImageRecord.row_number.asc(), ImageRecord.id.asc())
            .all()
        )
        preprocessed = reconstruct_preprocessed_dataset(dataset, db_records)
        if run.image_column:
            preprocessed.selected_image_column = run.image_column
        if run.text_column:
            preprocessed.selected_text_column = run.text_column
        if run.label_column is not None:
            preprocessed.selected_label_column = run.label_column or None
            if preprocessed.selected_label_column:
                for rec in preprocessed.records:
                    if rec.raw_record and preprocessed.selected_label_column in rec.raw_record:
                        raw_l = rec.raw_record.get(preprocessed.selected_label_column)
                        rec.has_label_field = True
                        rec.label = None if raw_l is None else str(raw_l)

        dataset_mode = dataset.dataset_mode
        config = dict(run.config or {})
        run.status = "running"
        run.current_stage = "running_image_agents"
        run.agent_states = (
            initial_multimodal_agent_states()
            if dataset_mode == "multimodal"
            else initial_image_agent_states()
        )
        db.commit()

    def _on_progress(stage: str, agent_updates: Dict[str, Any]) -> None:
        with _IMG_PROGRESS_LOCK:
            with session_factory() as progress_db:
                prun = progress_db.query(ImageAnalysisRun).filter(ImageAnalysisRun.id == run_id).first()
                if not prun:
                    return
                merged = dict(prun.agent_states or {})
                merged.update(agent_updates)
                prun.current_stage = stage
                prun.agent_states = merged
                progress_db.commit()

    try:
        t0 = time.perf_counter()
        with track_pipeline_resources() as exec_telemetry:
            if dataset_mode == "multimodal":
                pipeline_res = run_multimodal_detection_pipeline(
                    preprocessed=preprocessed,
                    config=config,
                    progress_callback=_on_progress,
                )
            else:
                pipeline_res = run_image_detection_pipeline(
                    preprocessed=preprocessed,
                    config=config,
                    progress_callback=_on_progress,
                )

        issues_payload: List[Dict[str, Any]] = pipeline_res.get("issues", [])
        suggestions_payload: List[Dict[str, Any]] = pipeline_res.get("correction_suggestions", [])
        final_agent_states: Dict[str, Any] = pipeline_res.get("agent_states", {})
        summary_report: Dict[str, Any] = pipeline_res.get("summary_report", {})

        readable_count = sum(1 for r in preprocessed.records if r.image_exists and r.is_readable and not r.is_corrupted)
        before_eval = compute_image_quality_scores(
            total_records=len(preprocessed.records),
            readable_images=readable_count,
            issues=issues_payload,
            dataset_mode=dataset_mode,
            stage="before_correction",
            dataset_version="original",
        )
        summary_report["quality_score"] = before_eval
        summary_report["quality_evaluation"] = {
            "before": before_eval,
            "after": None,
            "comparison": None,
            "exports": {},
        }
        summary_report["duration_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        summary_report["execution_metrics"] = {
            "wall_clock_ms": exec_telemetry.get("wall_clock_ms"),
            "heap_memory_mb": exec_telemetry.get("heap_memory_mb"),
            "process_memory_mb": exec_telemetry.get("process_memory_mb"),
        }

        with session_factory() as db:
            run = db.query(ImageAnalysisRun).filter(ImageAnalysisRun.id == run_id).first()
            if not run:
                return

            db.query(ImageCorrectionSuggestion).filter(
                ImageCorrectionSuggestion.image_analysis_run_id == run.id
            ).delete(synchronize_session=False)
            db.query(ImageQualityIssue).filter(
                ImageQualityIssue.image_analysis_run_id == run.id
            ).delete(synchronize_session=False)

            issue_objs = [
                ImageQualityIssue(
                    image_analysis_run_id=run.id,
                    image_dataset_id=run.image_dataset_id,
                    agent_name=str(item.get("agent_name", "Image Agent"))[:64],
                    issue_category=str(item.get("issue_category", "image_quality"))[:64],
                    issue_type=str(item.get("issue_type", "unknown"))[:64],
                    severity=str(item.get("severity", "medium"))[:24],
                    record_id=str(item.get("record_id", "img_0"))[:128],
                    row_number=item.get("row_number"),
                    image_path=str(item["image_path"])[:512] if item.get("image_path") else None,
                    field_name=str(item["field_name"])[:255] if item.get("field_name") else None,
                    observed_value=(
                        None if item.get("observed_value") is None else str(item.get("observed_value"))
                    ),
                    matched_record_id=(
                        str(item["matched_record_id"])[:128] if item.get("matched_record_id") else None
                    ),
                    matched_image_path=(
                        str(item["matched_image_path"])[:512] if item.get("matched_image_path") else None
                    ),
                    similarity_score=item.get("similarity_score"),
                    suggested_action=(
                        str(item["suggested_action"])[:64] if item.get("suggested_action") else None
                    ),
                    explanation=str(item.get("explanation", "Image quality issue detected.")),
                    details=item.get("details") or {},
                )
                for item in issues_payload
            ]
            if issue_objs:
                db.add_all(issue_objs)
                db.flush()

            issue_id_by_idx = {idx: obj.id for idx, obj in enumerate(issue_objs)}
            sugg_objs = [
                ImageCorrectionSuggestion(
                    image_analysis_run_id=run.id,
                    image_dataset_id=run.image_dataset_id,
                    issue_id=issue_id_by_idx.get(item.get("issue_index")),
                    agent_name=str(item.get("agent_name", "Image Correction Agent"))[:64],
                    issue_category=str(item.get("issue_category", "image_quality"))[:64],
                    issue_type=str(item.get("issue_type", "unknown"))[:64],
                    severity=str(item.get("severity", "medium"))[:24],
                    record_id=str(item.get("record_id", "img_0"))[:128],
                    row_number=item.get("row_number"),
                    image_path=str(item["image_path"])[:512] if item.get("image_path") else None,
                    field_name=str(item["field_name"])[:255] if item.get("field_name") else None,
                    original_value=item.get("original_value"),
                    suggested_value=item.get("suggested_value"),
                    edited_value=None,
                    matched_record_id=(
                        str(item["matched_record_id"])[:128] if item.get("matched_record_id") else None
                    ),
                    matched_image_path=(
                        str(item["matched_image_path"])[:512] if item.get("matched_image_path") else None
                    ),
                    recommended_action=str(item.get("recommended_action", "manual_review"))[:64],
                    reasoning=str(item.get("reasoning", "Correction suggestion.")),
                    evidence=item.get("evidence") or {},
                    expected_impact=item.get("expected_impact"),
                    confidence=float(item.get("confidence", 0.75)),
                    requires_manual_review=bool(item.get("requires_manual_review", True)),
                    status="pending",
                )
                for item in suggestions_payload
            ]
            if sugg_objs:
                db.bulk_save_objects(sugg_objs)

            run.status = "completed"
            run.current_stage = "completed"
            run.agent_states = final_agent_states
            run.summary_report = summary_report
            run.total_records = len(preprocessed.records)
            run.total_images = sum(1 for r in preprocessed.records if r.image_exists)
            run.total_issues = len(issue_objs)
            run.error_message = None
            run.completed_at = datetime.now(timezone.utc)
            db.commit()
    except (asyncio.CancelledError, KeyboardInterrupt):
        with session_factory() as err_db:
            er = err_db.query(ImageAnalysisRun).filter(ImageAnalysisRun.id == run_id).first()
            if er and er.status != "completed":
                er.status = "failed"
                er.current_stage = "failed"
                er.error_message = "Image analysis interrupted by server shutdown."
                er.completed_at = datetime.now(timezone.utc)
                err_db.commit()
        raise
    except Exception as exc:
        logger.exception("Image analysis run %s failed: %s", run_id, exc)
        with session_factory() as err_db:
            er = err_db.query(ImageAnalysisRun).filter(ImageAnalysisRun.id == run_id).first()
            if er:
                er.status = "failed"
                er.current_stage = "failed"
                er.error_message = str(exc)
                er.completed_at = datetime.now(timezone.utc)
                err_db.commit()


def decide_image_suggestion(
    suggestion: ImageCorrectionSuggestion,
    current_user: User,
    decision: str,
    edited_value: Optional[str],
    selected_action: Optional[str],
    confirm_destructive: bool,
    notes: Optional[str],
    db: Session,
    retained_record_id: Optional[str] = None,
    retained_row_number: Optional[int] = None,
) -> ImageCorrectionSuggestion:
    if suggestion.status == "applied":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Already-applied corrections cannot be changed directly. Use Undo to revert.",
        )

    effective_action = selected_action or suggestion.recommended_action
    if decision == "approved" and effective_action == "reject":
        decision = "rejected"

    if decision == "approved":
        if effective_action == "delete_both" and not confirm_destructive:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Deleting both duplicate images is destructive and requires explicit confirmation.",
            )
        if effective_action == "replace_image" and not suggestion.replacement_stored_filename:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Please upload a replacement image first before approving Replace Image, or choose Remove Row / Reject.",
            )
        if effective_action in {"edit_label", "edit_metadata"}:
            candidate = edited_value if edited_value is not None else (suggestion.edited_value or suggestion.suggested_value)
            if candidate is None or str(candidate).strip() == "":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Please provide an edited value before approving.",
                )
            suggestion.edited_value = str(candidate).strip()
        elif effective_action in {"edit_url", "replace_url"}:
            candidate = edited_value if edited_value is not None else suggestion.edited_value
            if candidate is None or str(candidate).strip() == "":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Please enter a replacement HTTP/HTTPS image URL before approving.",
                )
            candidate_url = str(candidate).strip()
            ok_url, err_cat, err_msg, _ = validate_url_and_resolve(candidate_url)
            if not ok_url and err_cat in {"empty_url", "invalid_url", "unsafe_url_ssrf"}:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=err_msg or "Replacement image URL failed security/format validation.",
                )
            suggestion.edited_value = candidate_url
        elif effective_action in {"normalize_dimensions", "normalize_dimensions_crop"}:
            ev_ref = ((suggestion.evidence or {}).get("reference_values") or {}) if isinstance(suggestion.evidence, dict) else {}
            candidate = edited_value if edited_value is not None else (suggestion.edited_value or suggestion.suggested_value)
            try:
                tw, th, strat = parse_dimensions_spec(
                    candidate,
                    ev_ref.get("target_width") or ev_ref.get("dominant_width"),
                    ev_ref.get("target_height") or ev_ref.get("dominant_height"),
                    default_strategy="crop" if effective_action == "normalize_dimensions_crop" else "pad",
                )
                suggestion.edited_value = f"{tw}x{th} ({strat})" if candidate else suggestion.edited_value
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        elif edited_value is not None:
            suggestion.edited_value = edited_value

        suggestion.recommended_action = effective_action
    elif edited_value is not None:
        suggestion.edited_value = edited_value

    suggestion.status = decision
    ev = dict(suggestion.evidence or {})
    ev["selected_action"] = effective_action
    if effective_action == "keep_one":
        ev["retained_record_id"] = retained_record_id or suggestion.matched_record_id
        if retained_row_number is not None:
            ev["retained_row_number"] = retained_row_number
    suggestion.evidence = ev

    after_val = (
        suggestion.replacement_filename
        if effective_action == "replace_image" and suggestion.replacement_filename
        else (suggestion.edited_value if suggestion.edited_value is not None else suggestion.suggested_value or effective_action)
    )
    db.add(
        ImageCorrectionDecision(
            suggestion_id=suggestion.id,
            image_analysis_run_id=suggestion.image_analysis_run_id,
            user_id=current_user.id,
            decision=decision,
            before_value=suggestion.original_value or suggestion.image_path,
            after_value=after_val,
            notes=notes or f"Action: {effective_action}",
        )
    )
    db.commit()
    db.refresh(suggestion)
    return suggestion


def upload_replacement_image(
    suggestion: ImageCorrectionSuggestion,
    dataset: ImageDataset,
    raw_filename: str,
    content: bytes,
    current_user: User,
    db: Session,
) -> ImageCorrectionSuggestion:
    """Validate and stage a replacement image inside bundle/replacements without overwriting originals."""
    if suggestion.status == "applied":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Already-applied corrections cannot be replaced directly. Use Undo first.",
        )
    clean_name = sanitize_display_filename(raw_filename)
    ext = Path(clean_name).suffix.lower().lstrip(".")
    if ext not in EXT_TO_PIL_FORMAT:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported replacement image format. Supported: JPG/JPEG, PNG, WebP, BMP, TIFF, GIF.",
        )
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Replacement image is empty.")

    bundle_dir = resolve_safe_image_bundle_dir(dataset.stored_bundle_id)
    rep_dir = bundle_dir / "replacements"
    rep_dir.mkdir(parents=True, exist_ok=True)
    stored_rep_name = f"rep_{suggestion.id}_{uuid.uuid4().hex[:10]}.{ext}"
    rep_path = resolve_safe_image_member_path(rep_dir, stored_rep_name)
    rep_path.write_bytes(content)

    probe = inspect_single_image_file(
        rep_path,
        bundle_id=dataset.stored_bundle_id,
        thumb_key=f"rep_{suggestion.id}_{uuid.uuid4().hex[:6]}",
        declared_extension=ext,
    )
    if not probe.get("is_readable") or probe.get("is_corrupted"):
        rep_path.unlink(missing_ok=True)
        raise DatasetValidationError(
            f"Uploaded replacement image '{clean_name}' is corrupted or unreadable: {probe.get('error_reason')}"
        )

    suggestion.replacement_stored_filename = stored_rep_name
    suggestion.replacement_filename = clean_name
    suggestion.recommended_action = "replace_image"
    suggestion.status = "approved"
    ev = dict(suggestion.evidence or {})
    ev["selected_action"] = "replace_image"
    ev["replacement_meta"] = {
        "filename": clean_name,
        "format": probe.get("detected_format"),
        "width": probe.get("width"),
        "height": probe.get("height"),
        "color_mode": probe.get("color_mode"),
    }
    suggestion.evidence = ev

    db.add(
        ImageCorrectionDecision(
            suggestion_id=suggestion.id,
            image_analysis_run_id=suggestion.image_analysis_run_id,
            user_id=current_user.id,
            decision="replace_image",
            before_value=suggestion.image_path or suggestion.original_value,
            after_value=clean_name,
            notes=f"Uploaded validated replacement image '{clean_name}'",
        )
    )
    db.commit()
    db.refresh(suggestion)
    return suggestion


def bulk_decide_image_suggestions(
    run: ImageAnalysisRun,
    suggestion_ids: List[int],
    decision: str,
    notes: Optional[str],
    current_user: User,
    db: Session,
) -> Dict[str, Any]:
    suggestions = (
        db.query(ImageCorrectionSuggestion)
        .filter(
            ImageCorrectionSuggestion.image_analysis_run_id == run.id,
            ImageCorrectionSuggestion.id.in_(suggestion_ids),
            ImageCorrectionSuggestion.status != "applied",
        )
        .order_by(ImageCorrectionSuggestion.id.asc())
        .all()
    )

    updated: List[ImageCorrectionSuggestion] = []
    skipped_manual: List[int] = []

    for sugg in suggestions:
        is_restricted = (
            sugg.requires_manual_review
            or float(sugg.confidence or 0.0) < 0.85
            or sugg.issue_type in _RESTRICTED_MANUAL_TYPES
            or (sugg.recommended_action == "replace_image" and not sugg.replacement_stored_filename)
            or (sugg.recommended_action in {"edit_url", "replace_url"} and not sugg.edited_value)
        )
        if decision == "approved" and is_restricted:
            skipped_manual.append(sugg.id)
            continue

        sugg.status = decision
        db.add(
            ImageCorrectionDecision(
                suggestion_id=sugg.id,
                image_analysis_run_id=run.id,
                user_id=current_user.id,
                decision=decision,
                before_value=sugg.original_value or sugg.image_path,
                after_value=sugg.edited_value or sugg.suggested_value or sugg.recommended_action,
                notes=notes or f"Bulk {decision}",
            )
        )
        updated.append(sugg)

    if decision == "approved" and suggestions and not updated and skipped_manual:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Selected suggestion(s) require manual review (such as near duplicates, "
                "image-label conflicts, or replacement uploads) and cannot be bulk-approved."
            ),
        )

    db.commit()
    for item in updated:
        db.refresh(item)
    return {"updated": updated, "skipped_manual_review_ids": skipped_manual}


def _suggestion_snapshot(s: ImageCorrectionSuggestion) -> Dict[str, Any]:
    return {
        "id": s.id,
        "record_id": s.record_id,
        "row_number": s.row_number,
        "image_path": s.image_path,
        "matched_record_id": s.matched_record_id,
        "matched_image_path": s.matched_image_path,
        "issue_category": s.issue_category,
        "issue_type": s.issue_type,
        "field_name": s.field_name,
        "original_value": s.original_value,
        "suggested_value": s.suggested_value,
        "edited_value": s.edited_value,
        "replacement_stored_filename": s.replacement_stored_filename,
        "replacement_filename": s.replacement_filename,
        "recommended_action": s.recommended_action,
        "evidence": dict(s.evidence or {}),
    }


def _extract_keep_both_pairs(active_snaps: List[Dict[str, Any]]) -> Set[Tuple[str, str]]:
    kept: Set[Tuple[str, str]] = set()
    for s in active_snaps:
        if s.get("recommended_action") == "keep_both" and s.get("issue_type") in {
            "near_image_duplicate",
            "normalized_duplicate",
            "semantic_duplicate",
        }:
            a = str(s.get("image_path") or s.get("original_value") or "").strip()
            b = str(s.get("matched_image_path") or (s.get("evidence") or {}).get("reference_values", {}).get("matched_text") or "").strip()
            if a or b:
                kept.add(tuple(sorted((a, b))))
    return kept


def _materialize_and_evaluate_cleaned_zip(
    dataset: ImageDataset,
    db_records: List[ImageRecord],
    active_snaps: List[Dict[str, Any]],
    run_config: Dict[str, Any],
    dataset_version: str,
    export_filename: str,
    run_id: Optional[int] = None,
    cleaned_dir_name: Optional[str] = None,
) -> Tuple[bytes, int, int, int, int, List[Dict[str, Any]], Dict[str, Any], Dict[int, Dict[str, Any]]]:
    """
    Execute approved image corrections and materialize a separate cleaned output directory + ZIP archive
    without modifying originals, then re-evaluate DQS and return per-suggestion processing evidence.
    """
    bundle_dir = resolve_safe_image_bundle_dir(dataset.stored_bundle_id)
    extracted_dir = bundle_dir / "extracted"
    rep_dir = bundle_dir / "replacements"

    drop_rows: Set[int] = set()
    replacements_by_row: Dict[int, Dict[str, Any]] = {}
    url_edits_by_row: Dict[int, Dict[str, Any]] = {}
    transforms_by_row: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    metadata_edits_by_row: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    changes_summary: List[Dict[str, Any]] = []
    processing_results_by_sugg: Dict[int, Dict[str, Any]] = {}
    processing_failures: List[Dict[str, Any]] = []
    processed_count = 0

    row_by_rec_id = {r.record_id: r.row_number for r in db_records}

    for s in active_snaps:
        act = s["recommended_action"]
        rnum = s.get("row_number")
        if act == "delete_both":
            for target_rn in (
                row_by_rec_id.get(s.get("matched_record_id") or ""),
                rnum,
            ):
                if target_rn is not None:
                    drop_rows.add(int(target_rn))
            changes_summary.append(
                {
                    "suggestion_id": s["id"],
                    "record_id": f"{s.get('matched_record_id') or 'anchor'} + {s['record_id']}",
                    "action": act,
                    "before": s.get("image_path") or s.get("original_value"),
                    "after": "[both records removed]",
                }
            )
            continue

        if act == "keep_one":
            ev = dict(s.get("evidence") or {})
            retained_rec = ev.get("retained_record_id")
            retained_rn = ev.get("retained_row_number")
            anchor_rn = row_by_rec_id.get(s.get("matched_record_id") or "")
            keep_copy = (retained_rn is not None and rnum == retained_rn) or (
                retained_rec is not None and retained_rec == s.get("record_id")
            )
            drop_rn = anchor_rn if keep_copy else rnum
            if drop_rn is not None:
                drop_rows.add(int(drop_rn))
            changes_summary.append(
                {
                    "suggestion_id": s["id"],
                    "record_id": s["record_id"],
                    "row_number": drop_rn,
                    "action": act,
                    "before": s.get("image_path") or s.get("original_value"),
                    "after": f"[retained selected occurrence; removed row {drop_rn}]",
                }
            )
            continue

        if act in _DELETE_ACTIONS:
            if rnum is not None:
                drop_rows.add(int(rnum))
            changes_summary.append(
                {
                    "suggestion_id": s["id"],
                    "record_id": s["record_id"],
                    "row_number": rnum,
                    "action": act,
                    "before": s.get("image_path") or s.get("original_value"),
                    "after": "[record removed from cleaned dataset]",
                }
            )
            continue

        if act == "keep_both":
            changes_summary.append(
                {
                    "suggestion_id": s["id"],
                    "record_id": s["record_id"],
                    "row_number": rnum,
                    "action": act,
                    "before": s.get("image_path") or s.get("original_value"),
                    "after": "[kept unchanged per Keep Both policy]",
                }
            )
            continue

        if rnum is None:
            continue
        r_int = int(rnum)

        if act == "replace_image" and s.get("replacement_stored_filename"):
            replacements_by_row[r_int] = s
            changes_summary.append(
                {
                    "suggestion_id": s["id"],
                    "record_id": s["record_id"],
                    "row_number": r_int,
                    "action": act,
                    "before": s.get("image_path"),
                    "after": s.get("replacement_filename"),
                }
            )
        elif act in {"edit_url", "replace_url"}:
            url_edits_by_row[r_int] = s
        elif act in IMAGE_PROCESSING_ACTIONS:
            transforms_by_row[r_int].append(s)
        elif act in {"normalize_label", "edit_label", "edit_metadata"}:
            metadata_edits_by_row[r_int].append(s)

    removed_count = 0
    replaced_count = 0
    kept_records: List[PreprocessedImageRecord] = []
    cleaned_metadata_rows: List[Dict[str, Any]] = []
    cleaned_manifest_records: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="dg_img_clean_") as tmp_root:
        tmp_dir = Path(tmp_root)
        cleaned_images_dir = tmp_dir / "files"
        cleaned_images_dir.mkdir(parents=True, exist_ok=True)

        for idx_rec, rec in enumerate(db_records, start=1):
            if rec.row_number in drop_rows:
                removed_count += 1
                continue

            row_meta = dict(rec.raw_record or {})
            new_rel_path = rec.relative_path or rec.filename
            new_filename = rec.filename
            new_source_url = rec.source_url
            new_fetch_status = rec.fetch_status
            new_error_reason = rec.error_reason
            new_label = rec.label
            new_text = rec.text_value

            # Apply metadata / label edits
            for ms in metadata_edits_by_row.get(rec.row_number, []):
                new_val = ms.get("edited_value") if ms.get("edited_value") is not None else ms.get("suggested_value")
                if new_val is None:
                    continue
                target_field = ms.get("field_name") or dataset.selected_label_column
                if ms["issue_category"] == "image_label" or target_field == dataset.selected_label_column:
                    old_v = new_label
                    new_label = str(new_val)
                    if dataset.selected_label_column:
                        row_meta[dataset.selected_label_column] = new_label
                    changes_summary.append(
                        {
                            "suggestion_id": ms["id"],
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "action": ms["recommended_action"],
                            "before": old_v,
                            "after": new_label,
                        }
                    )
                elif target_field:
                    old_v = row_meta.get(target_field)
                    row_meta[target_field] = new_val
                    if target_field == dataset.selected_text_column:
                        new_text = str(new_val)
                    changes_summary.append(
                        {
                            "suggestion_id": ms["id"],
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "action": ms["recommended_action"],
                            "before": old_v,
                            "after": new_val,
                        }
                    )

            # Determine source image bytes (uploaded replacement vs URL edit vs original/url_cache)
            rep_sugg = replacements_by_row.get(rec.row_number)
            url_sugg = url_edits_by_row.get(rec.row_number)
            src_img_path: Optional[Path] = None
            url_transport_override = (run_config or {}).get("_url_transport")
            url_resolver_override = (run_config or {}).get("_url_resolver")

            if rep_sugg:
                cand = resolve_safe_image_member_path(rep_dir, rep_sugg["replacement_stored_filename"])
                if cand.is_file():
                    src_img_path = cand
                    replaced_count += 1
                    rep_ext = cand.suffix.lstrip(".")
                    base_dir_rel = posixpath.dirname(new_rel_path) if "/" in new_rel_path else ""
                    rep_name = rep_sugg.get("replacement_filename") or f"{Path(new_filename).stem}.{rep_ext}"
                    new_filename = sanitize_display_filename(rep_name)
                    new_rel_path = f"{base_dir_rel}/{new_filename}" if base_dir_rel else new_filename
                    if dataset.selected_image_column:
                        row_meta[dataset.selected_image_column] = new_rel_path
            elif url_sugg:
                updated_url = str(url_sugg.get("edited_value") or "").strip()
                old_url = new_source_url or rec.relative_path
                if updated_url:
                    url_col_name = dataset.selected_image_column or url_sugg.get("field_name") or "image_url"
                    if url_col_name in row_meta or dataset.selected_image_column:
                        row_meta[url_col_name] = updated_url
                    new_source_url = updated_url
                    fres = fetch_and_cache_image_url(
                        updated_url,
                        bundle_dir / "url_cache",
                        transport=url_transport_override,
                        resolver=url_resolver_override,
                    )
                    if fres.ok and fres.cached_disk_path is not None and fres.cached_disk_path.is_file():
                        src_img_path = fres.cached_disk_path
                        replaced_count += 1
                        new_fetch_status = "fetched"
                        new_error_reason = None
                        new_rel_path = f"url_cache/{fres.cached_filename}"
                        new_filename = posixpath.basename(urlsplit(fres.final_url or updated_url).path) or f"url_{rec.row_number}"
                    else:
                        new_fetch_status = fres.error_category or "inaccessible_url"
                        new_error_reason = f"{new_fetch_status}: {fres.error_detail}"
                    changes_summary.append(
                        {
                            "suggestion_id": url_sugg["id"],
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "action": url_sugg["recommended_action"],
                            "before": old_url,
                            "after": updated_url,
                        }
                    )
            elif rec.image_exists and rec.relative_path:
                cand = resolve_record_image_disk_path(bundle_dir, rec.relative_path)
                if cand.is_file():
                    src_img_path = cand

            dest_img_path: Optional[Path] = None
            row_img_transforms = sorted(
                transforms_by_row.get(rec.row_number, []),
                key=lambda item: (IMAGE_TRANSFORM_ORDER.get(item["recommended_action"], 50), item["id"]),
            )
            step_records: List[Dict[str, Any]] = []
            orig_dims_str = f"{rec.width}x{rec.height}" if rec.width and rec.height else None
            orig_qm = dict(rec.quality_metrics or {})

            if src_img_path is not None:
                dest_img_path = resolve_safe_image_member_path(cleaned_images_dir, new_rel_path)
                dest_img_path.parent.mkdir(parents=True, exist_ok=True)

                if row_img_transforms:
                    try:
                        with Image.open(src_img_path) as im:
                            im.load()
                            out_im = im.copy()
                            target_fmt = im.format or "PNG"
                            for ts in row_img_transforms:
                                t_act = ts["recommended_action"]
                                t_det = (ts.get("evidence") or {}).get("reference_values", {})
                                step_before = f"{out_im.width}x{out_im.height}"
                                method_used = t_act
                                if t_act == "convert_format":
                                    target_fmt = str(ts.get("edited_value") or ts.get("suggested_value") or t_det.get("target_format") or "PNG").upper()
                                    if target_fmt == "JPG":
                                        target_fmt = "JPEG"
                                    new_ext = "jpg" if target_fmt == "JPEG" else target_fmt.lower()
                                    new_rel_path = str(Path(new_rel_path).with_suffix(f".{new_ext}")).replace("\\", "/")
                                    new_filename = posixpath.basename(new_rel_path)
                                    dest_img_path = resolve_safe_image_member_path(cleaned_images_dir, new_rel_path)
                                    dest_img_path.parent.mkdir(parents=True, exist_ok=True)
                                    if dataset.selected_image_column:
                                        row_meta[dataset.selected_image_column] = new_rel_path
                                    method_used = f"Image container conversion to {target_fmt}"
                                else:
                                    out_im, method_used = apply_single_image_operation(
                                        out_im,
                                        t_act,
                                        reference_values=t_det,
                                        edited_value=ts.get("edited_value"),
                                        suggested_value=ts.get("suggested_value"),
                                        config=run_config,
                                    )
                                step_records.append(
                                    {
                                        "suggestion": ts,
                                        "action": t_act,
                                        "correction_method": method_used,
                                        "before_dimensions": orig_dims_str or step_before,
                                        "step_after_dimensions": f"{out_im.width}x{out_im.height}",
                                    }
                                )
                            if target_fmt == "JPEG" and out_im.mode not in ("RGB", "L"):
                                out_im = out_im.convert("RGB")
                            out_im.save(dest_img_path, format=target_fmt)
                            processed_count += 1
                    except Exception as exc:
                        for ts in row_img_transforms:
                            processing_failures.append(
                                {
                                    "suggestion_id": ts["id"],
                                    "record_id": rec.record_id,
                                    "image_path": rec.relative_path or rec.filename,
                                    "action": ts["recommended_action"],
                                    "error": f"Failed to process image '{rec.relative_path or rec.filename}': {exc}",
                                }
                            )
                else:
                    shutil.copy2(src_img_path, dest_img_path)
            elif row_img_transforms:
                for ts in row_img_transforms:
                    processing_failures.append(
                        {
                            "suggestion_id": ts["id"],
                            "record_id": rec.record_id,
                            "image_path": rec.relative_path or rec.filename,
                            "action": ts["recommended_action"],
                            "error": f"Source image file for '{rec.relative_path or rec.filename}' is missing or unreadable on disk.",
                        }
                    )

            if dest_img_path is not None and dest_img_path.is_file():
                decl_ext = (
                    (Path(urlsplit(new_source_url).path).suffix.lstrip(".").lower() or None)
                    if new_source_url is not None
                    else dest_img_path.suffix.lstrip(".").lower()
                )
                meta = inspect_single_image_file(
                    dest_img_path,
                    bundle_id=dataset.stored_bundle_id,
                    thumb_key=f"eval_tmp_{idx_rec}",
                    declared_extension=decl_ext or "",
                )
                final_w = meta.get("width")
                final_h = meta.get("height")
                final_dims_str = f"{final_w}x{final_h}" if final_w and final_h else None
                final_qm = dict(meta.get("quality_metrics") or {})
                cleaned_img_url = (
                    f"/api/image-analysis/{run_id}/cleaned/records/{rec.record_id}/image"
                    if run_id is not None
                    else None
                )
                orig_img_url = f"/api/image-datasets/{dataset.id}/records/{rec.record_id}/thumbnail?full=true"

                if rep_sugg is not None:
                    processing_results_by_sugg[rep_sugg["id"]] = {
                        "processing_status": "applied",
                        "processing_error": None,
                        "correction_method": "Replacement image upload",
                        "before_dimensions": orig_dims_str,
                        "after_dimensions": final_dims_str,
                        "before_metrics": orig_qm,
                        "after_metrics": final_qm,
                        "original_image_path": rec.relative_path or rec.filename,
                        "cleaned_image_path": new_rel_path,
                        "original_image_url": orig_img_url,
                        "cleaned_image_url": cleaned_img_url,
                    }

                for sr in step_records:
                    ts = sr["suggestion"]
                    t_act = sr["action"]
                    after_display = final_dims_str or ts.get("edited_value") or ts.get("suggested_value") or sr["step_after_dimensions"]
                    proc_info = {
                        "processing_status": "applied",
                        "processing_error": None,
                        "correction_method": sr["correction_method"],
                        "before_dimensions": sr["before_dimensions"],
                        "after_dimensions": final_dims_str or sr["step_after_dimensions"],
                        "before_metrics": orig_qm,
                        "after_metrics": final_qm,
                        "original_image_path": rec.relative_path or rec.filename,
                        "cleaned_image_path": new_rel_path,
                        "original_image_url": orig_img_url,
                        "cleaned_image_url": cleaned_img_url,
                    }
                    processing_results_by_sugg[ts["id"]] = proc_info
                    changes_summary.append(
                        {
                            "suggestion_id": ts["id"],
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "action": t_act,
                            "correction_method": sr["correction_method"],
                            "before": ts.get("original_value") or sr["before_dimensions"],
                            "after": after_display,
                            "before_dimensions": sr["before_dimensions"],
                            "after_dimensions": proc_info["after_dimensions"],
                            "processing_status": "applied",
                        }
                    )

                cleaned_manifest_records.append(
                    {
                        "record_id": rec.record_id,
                        "row_number": len(kept_records) + 1,
                        "relative_path": new_rel_path,
                        "filename": new_filename,
                        "width": final_w,
                        "height": final_h,
                        "dimensions": final_dims_str,
                        "detected_format": meta.get("detected_format"),
                        "color_mode": meta.get("color_mode"),
                        "file_size": int(meta.get("file_size", 0)),
                        "quality_metrics": final_qm,
                    }
                )
                kept_records.append(
                    PreprocessedImageRecord(
                        record_id=rec.record_id,
                        row_number=len(kept_records) + 1,
                        relative_path=new_rel_path,
                        source_url=new_source_url,
                        fetch_status="fetched" if new_source_url is not None else new_fetch_status,
                        filename=new_filename,
                        image_exists=bool(meta["image_exists"]),
                        is_readable=bool(meta["is_readable"]),
                        is_corrupted=bool(meta["is_corrupted"]),
                        file_size=int(meta.get("file_size", 0)),
                        sha256_hash=meta.get("sha256_hash"),
                        phash=meta.get("phash"),
                        width=final_w,
                        height=final_h,
                        aspect_ratio=meta.get("aspect_ratio"),
                        detected_format=meta.get("detected_format"),
                        declared_extension=decl_ext,
                        color_mode=meta.get("color_mode"),
                        label=new_label,
                        has_label_field=rec.has_label_field,
                        text_value=new_text,
                        error_reason=meta.get("error_reason"),
                        raw_record=row_meta,
                        quality_metrics=final_qm,
                    )
                )
            else:
                kept_records.append(
                    PreprocessedImageRecord(
                        record_id=rec.record_id,
                        row_number=len(kept_records) + 1,
                        relative_path=new_rel_path,
                        source_url=new_source_url,
                        fetch_status=new_fetch_status,
                        filename=new_filename,
                        image_exists=False,
                        is_readable=False,
                        is_corrupted=False,
                        label=new_label,
                        has_label_field=rec.has_label_field,
                        text_value=new_text,
                        error_reason=new_error_reason,
                        raw_record=row_meta,
                    )
                )
            if dataset.metadata_filename and (dataset.dataset_mode == "multimodal" or str(dataset.source_type or "").startswith("url_")):
                cleaned_metadata_rows.append(row_meta)

        # Write cleaned multimodal / URL metadata file & manifest inside cleaned ZIP
        if dataset.metadata_filename and (dataset.dataset_mode == "multimodal" or str(dataset.source_type or "").startswith("url_")):
            cols = list(dataset.available_columns or (list(cleaned_metadata_rows[0].keys()) if cleaned_metadata_rows else []))
            meta_out_path = cleaned_images_dir / dataset.metadata_filename
            m_ext = (dataset.metadata_file_type or "csv").lower()
            if m_ext == "json":
                meta_out_path.write_text(
                    json.dumps(cleaned_metadata_rows, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            elif m_ext == "jsonl":
                meta_out_path.write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in cleaned_metadata_rows) + ("\n" if cleaned_metadata_rows else ""),
                    encoding="utf-8",
                )
            else:
                if m_ext in {"xlsx", "xls"}:
                    meta_out_path = cleaned_images_dir / f"{Path(dataset.metadata_filename).stem}.csv"
                buf = io.StringIO(newline="")
                writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
                writer.writeheader()
                for row in cleaned_metadata_rows:
                    writer.writerow(row)
                meta_out_path.write_text(buf.getvalue(), encoding="utf-8")

        if processing_failures:
            return (
                b"",
                len(kept_records),
                0,
                removed_count,
                replaced_count,
                changes_summary,
                {"processing_failures": processing_failures},
                processing_results_by_sugg,
            )

        manifest_path = cleaned_images_dir / "cleaned_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "dataset": dataset.filename,
                    "dataset_mode": dataset.dataset_mode,
                    "dataset_version": dataset_version,
                    "cleaned_dir_name": cleaned_dir_name,
                    "total_records": len(kept_records),
                    "removed_count": removed_count,
                    "replaced_count": replaced_count,
                    "processed_count": processed_count,
                    "changes_count": len(changes_summary),
                    "changes_summary": changes_summary,
                    "records": cleaned_manifest_records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Persist separated cleaned image files on disk (without touching originals) for before/after serving
        if cleaned_dir_name:
            persistent_dir = resolve_safe_cleaned_image_dir(cleaned_dir_name)
            if persistent_dir.exists():
                shutil.rmtree(persistent_dir, ignore_errors=True)
            shutil.copytree(cleaned_images_dir, persistent_dir)

        # Re-evaluate using exact same pipeline rules & thresholds
        eval_ds = PreprocessedImageDataset(
            dataset_mode=dataset.dataset_mode,
            source_type=dataset.source_type,
            bundle_id=dataset.stored_bundle_id,
            extracted_dir=cleaned_images_dir,
            records=kept_records,
            available_columns=list(dataset.available_columns or []),
            selected_image_column=dataset.selected_image_column,
            selected_text_column=dataset.selected_text_column,
            selected_label_column=dataset.selected_label_column,
            metadata_filename=dataset.metadata_filename,
            metadata_file_type=dataset.metadata_file_type,
        )
        if dataset.dataset_mode == "multimodal":
            eval_out = run_multimodal_detection_pipeline(
                preprocessed=eval_ds,
                config=run_config,
                skip_correction_agent=True,
            )
        else:
            eval_out = run_image_detection_pipeline(
                preprocessed=eval_ds,
                config=run_config,
                skip_correction_agent=True,
            )

        kept_pairs = _extract_keep_both_pairs(active_snaps)
        readable_after = sum(1 for r in kept_records if r.image_exists and r.is_readable and not r.is_corrupted)
        after_eval = compute_image_quality_scores(
            total_records=len(kept_records),
            readable_images=readable_after,
            issues=eval_out.get("issues", []),
            dataset_mode=dataset.dataset_mode,
            stage="after_correction",
            dataset_version=dataset_version,
            policy_kept_pairs=kept_pairs,
            export_filename=export_filename,
            removed_count=removed_count,
            replaced_count=replaced_count,
        )
        if cleaned_dir_name:
            after_eval["cleaned_dir_name"] = cleaned_dir_name

        # Package cleaned_images_dir into ZIP bytes
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(cleaned_images_dir.rglob("*")):
                if file_path.is_file():
                    rel = file_path.relative_to(cleaned_images_dir).as_posix()
                    zf.write(file_path, arcname=rel)

        total_images_after = sum(1 for r in kept_records if r.image_exists)
        return (
            zip_buf.getvalue(),
            len(kept_records),
            total_images_after,
            removed_count,
            replaced_count,
            changes_summary,
            after_eval,
            processing_results_by_sugg,
        )


def apply_approved_image_corrections(
    run_id: int,
    current_user: User,
    db: Session,
) -> Tuple[ImageCleanedExport, List[ImageCorrectionSuggestion], Dict[str, Any]]:
    """Apply approved Image/Multimodal corrections onto a separate cleaned ZIP export without modifying originals."""
    session_factory = make_image_session_factory(db)
    user_id = current_user.id

    approved = (
        db.query(ImageCorrectionSuggestion)
        .filter(
            ImageCorrectionSuggestion.image_analysis_run_id == run_id,
            ImageCorrectionSuggestion.status == "approved",
        )
        .order_by(ImageCorrectionSuggestion.id.asc())
        .all()
    )
    if not approved:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No approved corrections ready to apply. Approve one or more suggestions first.",
        )

    run = db.query(ImageAnalysisRun).filter(ImageAnalysisRun.id == run_id, ImageAnalysisRun.user_id == user_id).first()
    dataset = db.query(ImageDataset).filter(ImageDataset.id == run.image_dataset_id).first() if run else None
    if not run or not dataset:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image run or dataset not found.")

    db_records = (
        db.query(ImageRecord)
        .filter(ImageRecord.image_dataset_id == dataset.id)
        .order_by(ImageRecord.row_number.asc(), ImageRecord.id.asc())
        .all()
    )
    already_applied = (
        db.query(ImageCorrectionSuggestion)
        .filter(
            ImageCorrectionSuggestion.image_analysis_run_id == run_id,
            ImageCorrectionSuggestion.status == "applied",
        )
        .order_by(ImageCorrectionSuggestion.id.asc())
        .all()
    )
    existing_export_count = (
        db.query(ImageCleanedExport)
        .filter(ImageCleanedExport.image_analysis_run_id == run_id)
        .count()
    )

    approved_ids = [s.id for s in approved]
    all_active_snaps = [_suggestion_snapshot(s) for s in already_applied] + [_suggestion_snapshot(s) for s in approved]
    run_config = dict(run.config or {})
    summary_report = dict(run.summary_report or {})
    dataset_snapshot = dataset
    db.expunge(dataset_snapshot)
    for r in db_records:
        db.expunge(r)
    db.rollback()

    version_num = existing_export_count + 1
    stem = Path(dataset_snapshot.filename).stem
    clean_display_name = f"cleaned_v{version_num}_{stem}.zip"[:255]
    cleaned_dir_name = f"img_run_{run_id}_v{version_num}"

    (
        zip_bytes,
        total_records_after,
        total_images_after,
        removed_count,
        replaced_count,
        changes_summary,
        after_eval,
        processing_results_by_sugg,
    ) = _materialize_and_evaluate_cleaned_zip(
        dataset=dataset_snapshot,
        db_records=db_records,
        active_snaps=all_active_snaps,
        run_config=run_config,
        dataset_version=f"v{version_num}",
        export_filename=clean_display_name,
        run_id=run_id,
        cleaned_dir_name=cleaned_dir_name,
    )

    if isinstance(after_eval, dict) and after_eval.get("processing_failures"):
        failures = after_eval["processing_failures"]
        fail_db = session_factory()
        try:
            for fail in failures:
                fsugg = (
                    fail_db.query(ImageCorrectionSuggestion)
                    .filter(
                        ImageCorrectionSuggestion.id == fail["suggestion_id"],
                        ImageCorrectionSuggestion.image_analysis_run_id == run_id,
                    )
                    .first()
                )
                if fsugg is not None:
                    ev = dict(fsugg.evidence or {})
                    ev["processing_result"] = {
                        "processing_status": "failed",
                        "processing_error": fail["error"],
                    }
                    fsugg.evidence = ev
                    fail_db.add(
                        ImageCorrectionDecision(
                            suggestion_id=fsugg.id,
                            image_analysis_run_id=run_id,
                            user_id=user_id,
                            decision="processing_failed",
                            before_value=fsugg.original_value or fsugg.image_path,
                            after_value="failed",
                            notes=fail["error"],
                        )
                    )
            fail_db.commit()
        finally:
            fail_db.close()
        err_msg = "; ".join(f["error"] for f in failures[:3])
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Image correction processing failed (statuses kept non-applied): {err_msg}",
        )

    stored_cleaned_name, _ = save_cleaned_file(zip_bytes, "zip")

    write_db = session_factory()
    try:
        db_run = write_db.query(ImageAnalysisRun).filter(ImageAnalysisRun.id == run_id).first()
        if not db_run:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image analysis run not found.")

        fresh_approved = (
            write_db.query(ImageCorrectionSuggestion)
            .filter(
                ImageCorrectionSuggestion.id.in_(approved_ids),
                ImageCorrectionSuggestion.image_analysis_run_id == run_id,
                ImageCorrectionSuggestion.status == "approved",
            )
            .order_by(ImageCorrectionSuggestion.id.asc())
            .all()
        )
        if len(fresh_approved) != len(approved_ids):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="One or more corrections were already applied or modified.",
            )

        export_record = ImageCleanedExport(
            image_analysis_run_id=run_id,
            image_dataset_id=dataset_snapshot.id,
            user_id=user_id,
            filename=clean_display_name,
            stored_filename=stored_cleaned_name,
            file_type="zip",
            file_size=len(zip_bytes),
            total_records=total_records_after,
            total_images=total_images_after,
            removed_count=removed_count,
            replaced_count=replaced_count,
            applied_corrections_count=len(fresh_approved),
            applied_suggestion_ids=approved_ids,
            changes_summary=changes_summary[-100:],
            is_reverted=False,
        )
        write_db.add(export_record)
        write_db.flush()

        now = datetime.now(timezone.utc)
        for sugg in fresh_approved:
            proc_res = processing_results_by_sugg.get(sugg.id)
            if proc_res is not None:
                ev = dict(sugg.evidence or {})
                proc_res_copy = dict(proc_res)
                proc_res_copy["export_id"] = export_record.id
                proc_res_copy["applied_at"] = now.isoformat()
                if proc_res_copy.get("cleaned_image_url"):
                    proc_res_copy["cleaned_image_url"] = f"{proc_res_copy['cleaned_image_url']}?export_id={export_record.id}"
                ev["processing_result"] = proc_res_copy
                sugg.evidence = ev
            sugg.status = "applied"
            sugg.applied_at = now
            write_db.add(
                ImageCorrectionDecision(
                    suggestion_id=sugg.id,
                    image_analysis_run_id=run_id,
                    user_id=user_id,
                    decision="applied",
                    before_value=sugg.original_value or sugg.image_path,
                    after_value=(
                        (proc_res or {}).get("after_dimensions")
                        or sugg.replacement_filename
                        or sugg.edited_value
                        or sugg.suggested_value
                        or sugg.recommended_action
                    ),
                    notes=(
                        f"Applied via {(proc_res or {}).get('correction_method') or sugg.recommended_action} "
                        f"in export '{clean_display_name}'"
                    ),
                )
            )

        quality_eval = dict(summary_report.get("quality_evaluation") or {})
        before_eval = quality_eval.get("before")
        after_eval["export_id"] = export_record.id
        comparison_eval = build_image_quality_comparison(before_eval, after_eval)
        exports_eval_map = dict(quality_eval.get("exports") or {})
        exports_eval_map[str(export_record.id)] = {
            "after": after_eval,
            "comparison": comparison_eval,
        }
        summary_report["quality_evaluation"] = {
            "before": before_eval,
            "after": after_eval,
            "comparison": comparison_eval,
            "exports": exports_eval_map,
        }

        history = list(summary_report.get("correction_history") or [])
        history.append(
            {
                "export_id": export_record.id,
                "filename": clean_display_name,
                "applied_count": len(fresh_approved),
                "suggestion_ids": approved_ids,
                "removed_count": removed_count,
                "replaced_count": replaced_count,
                "status": "applied",
                "applied_at": now.isoformat(),
                "changes_preview": changes_summary[-20:],
                "quality_score_after": after_eval.get("overall_score"),
                "quality_delta": comparison_eval.get("overall_delta") if comparison_eval else None,
            }
        )
        summary_report["correction_history"] = history
        db_run.summary_report = summary_report

        write_db.commit()
        write_db.refresh(export_record)
        for s in fresh_approved:
            write_db.refresh(s)
            write_db.expunge(s)
        write_db.expunge(export_record)
        return export_record, fresh_approved, summary_report["quality_evaluation"]
    except Exception:
        write_db.rollback()
        delete_cleaned_file(stored_cleaned_name)
        delete_cleaned_image_dir(cleaned_dir_name)
        raise
    finally:
        write_db.close()


def undo_image_corrections(
    run_id: int,
    current_user: User,
    db: Session,
    export_id: Optional[int] = None,
    suggestion_id: Optional[int] = None,
    target_status: str = "pending",
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    session_factory = make_image_session_factory(db)
    user_id = current_user.id

    run = db.query(ImageAnalysisRun).filter(ImageAnalysisRun.id == run_id, ImageAnalysisRun.user_id == user_id).first()
    dataset = db.query(ImageDataset).filter(ImageDataset.id == run.image_dataset_id).first() if run else None
    if not run or not dataset:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image analysis run not found.")

    target_export: Optional[ImageCleanedExport] = None
    target_ids: List[int] = []

    if suggestion_id is not None:
        sugg = (
            db.query(ImageCorrectionSuggestion)
            .filter(
                ImageCorrectionSuggestion.id == suggestion_id,
                ImageCorrectionSuggestion.image_analysis_run_id == run_id,
                ImageCorrectionSuggestion.status == "applied",
            )
            .first()
        )
        if not sugg:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Applied suggestion not found to undo.")
        target_ids = [sugg.id]
    else:
        q = db.query(ImageCleanedExport).filter(
            ImageCleanedExport.image_analysis_run_id == run_id,
            ImageCleanedExport.is_reverted.is_(False),
        )
        if export_id is not None:
            q = q.filter(ImageCleanedExport.id == export_id)
        target_export = q.order_by(desc(ImageCleanedExport.created_at), desc(ImageCleanedExport.id)).first()
        if not target_export:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No active correction batch found to undo.")
        target_ids = [int(sid) for sid in (target_export.applied_suggestion_ids or [])]

    all_applied = (
        db.query(ImageCorrectionSuggestion)
        .filter(
            ImageCorrectionSuggestion.image_analysis_run_id == run_id,
            ImageCorrectionSuggestion.status == "applied",
        )
        .order_by(ImageCorrectionSuggestion.id.asc())
        .all()
    )
    remaining_snaps = [_suggestion_snapshot(s) for s in all_applied if s.id not in set(target_ids)]
    db_records = (
        db.query(ImageRecord)
        .filter(ImageRecord.image_dataset_id == dataset.id)
        .order_by(ImageRecord.row_number.asc(), ImageRecord.id.asc())
        .all()
    )
    existing_export_count = db.query(ImageCleanedExport).filter(ImageCleanedExport.image_analysis_run_id == run_id).count()
    target_export_id = target_export.id if target_export else None
    run_config = dict(run.config or {})
    summary_report = dict(run.summary_report or {})
    dataset_snap = dataset
    db.expunge(dataset_snap)
    for r in db_records:
        db.expunge(r)
    db.rollback()

    new_stored_cleaned: Optional[str] = None
    rebuilt_tuple: Optional[Tuple[Any, ...]] = None
    rebuilt_name: Optional[str] = None
    rebuilt_dir_name: Optional[str] = None
    if remaining_snaps:
        rebuilt_name = f"cleaned_v{existing_export_count + 1}_{Path(dataset_snap.filename).stem}.zip"[:255]
        rebuilt_dir_name = f"img_run_{run_id}_v{existing_export_count + 1}"
        rebuilt_tuple = _materialize_and_evaluate_cleaned_zip(
            dataset=dataset_snap,
            db_records=db_records,
            active_snaps=remaining_snaps,
            run_config=run_config,
            dataset_version=f"v{existing_export_count + 1}",
            export_filename=rebuilt_name,
            run_id=run_id,
            cleaned_dir_name=rebuilt_dir_name,
        )
        new_stored_cleaned, _ = save_cleaned_file(rebuilt_tuple[0], "zip")

    write_db = session_factory()
    try:
        db_run = write_db.query(ImageAnalysisRun).filter(ImageAnalysisRun.id == run_id).first()
        if not db_run:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image analysis run not found.")

        reverted_rows = (
            write_db.query(ImageCorrectionSuggestion)
            .filter(
                ImageCorrectionSuggestion.image_analysis_run_id == run_id,
                ImageCorrectionSuggestion.id.in_(target_ids),
                ImageCorrectionSuggestion.status == "applied",
            )
            .all()
        )
        now = datetime.now(timezone.utc)
        for s in reverted_rows:
            s.status = target_status
            s.applied_at = None
            ev_rev = dict(s.evidence or {})
            ev_rev.pop("processing_result", None)
            s.evidence = ev_rev
            write_db.add(
                ImageCorrectionDecision(
                    suggestion_id=s.id,
                    image_analysis_run_id=run_id,
                    user_id=user_id,
                    decision="reverted",
                    before_value=s.replacement_filename or s.edited_value or s.suggested_value,
                    after_value=s.original_value or s.image_path,
                    notes=notes or f"Reverted to {target_status}",
                )
            )

        active_exports = (
            write_db.query(ImageCleanedExport)
            .filter(ImageCleanedExport.image_analysis_run_id == run_id, ImageCleanedExport.is_reverted.is_(False))
            .all()
        )
        target_set = set(target_ids)
        for exp in active_exports:
            exp_ids = set(exp.applied_suggestion_ids or [])
            if (target_export_id and exp.id == target_export_id) or bool(exp_ids & target_set):
                exp.is_reverted = True

        new_export_obj: Optional[ImageCleanedExport] = None
        quality_eval = dict(summary_report.get("quality_evaluation") or {})
        before_eval = quality_eval.get("before")
        exports_eval_map = dict(quality_eval.get("exports") or {})

        if remaining_snaps and new_stored_cleaned and rebuilt_tuple is not None:
            zip_bytes, tot_rec, tot_img, rem_c, rep_c, chg_sum, rebuilt_after, _rebuilt_proc = rebuilt_tuple
            new_export_obj = ImageCleanedExport(
                image_analysis_run_id=run_id,
                image_dataset_id=dataset_snap.id,
                user_id=user_id,
                filename=rebuilt_name or "cleaned.zip",
                stored_filename=new_stored_cleaned,
                file_type="zip",
                file_size=len(zip_bytes),
                total_records=tot_rec,
                total_images=tot_img,
                removed_count=rem_c,
                replaced_count=rep_c,
                applied_corrections_count=len(remaining_snaps),
                applied_suggestion_ids=[s["id"] for s in remaining_snaps],
                changes_summary=chg_sum[-100:],
                is_reverted=False,
            )
            write_db.add(new_export_obj)
            write_db.flush()
            rebuilt_after["export_id"] = new_export_obj.id
            rebuilt_cmp = build_image_quality_comparison(before_eval, rebuilt_after)
            exports_eval_map[str(new_export_obj.id)] = {
                "after": rebuilt_after,
                "comparison": rebuilt_cmp,
            }
            summary_report["quality_evaluation"] = {
                "before": before_eval,
                "after": rebuilt_after,
                "comparison": rebuilt_cmp,
                "exports": exports_eval_map,
            }
        else:
            summary_report["quality_evaluation"] = {
                "before": before_eval,
                "after": None,
                "comparison": None,
                "exports": exports_eval_map,
            }

        history = list(summary_report.get("correction_history") or [])
        for entry in history:
            entry_ids = set(entry.get("suggestion_ids") or [])
            if (target_export_id and entry.get("export_id") == target_export_id) or bool(entry_ids & target_set):
                entry["status"] = "undone"
                entry["undone_at"] = now.isoformat()
        summary_report["correction_history"] = history
        db_run.summary_report = summary_report

        write_db.commit()
        for s in reverted_rows:
            write_db.refresh(s)
            write_db.expunge(s)
        if new_export_obj:
            write_db.refresh(new_export_obj)
            write_db.expunge(new_export_obj)

        return {
            "reverted_count": len(reverted_rows),
            "reverted_suggestion_ids": [s.id for s in reverted_rows],
            "active_export": new_export_obj,
            "suggestions": reverted_rows,
            "quality_evaluation": summary_report.get("quality_evaluation"),
        }
    except Exception:
        write_db.rollback()
        if new_stored_cleaned:
            delete_cleaned_file(new_stored_cleaned)
        if rebuilt_dir_name:
            delete_cleaned_image_dir(rebuilt_dir_name)
        raise
    finally:
        write_db.close()
