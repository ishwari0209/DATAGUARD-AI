"""Audio & Audio-Multimodal Analysis, Correction Lifecycle, DSP Export & Before/After DQS Service."""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import posixpath
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from fractions import Fraction
import math as _math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from urllib.parse import urlsplit

import av
import numpy as np
import soundfile as sf
from fastapi import HTTPException, status
from scipy.signal import butter, lfilter, resample_poly, sosfiltfilt, stft, istft
from sqlalchemy import desc
from sqlalchemy.orm import Session, sessionmaker

from app.agents.audio.audio_supervisor import (
    initial_audio_agent_states,
    initial_audio_multimodal_agent_states,
    run_audio_detection_pipeline,
    run_audio_multimodal_detection_pipeline,
)
from app.evaluation.efficiency_metrics import track_pipeline_resources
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
from app.services.audio_evaluation_service import (
    build_audio_quality_comparison,
    compute_audio_quality_scores,
)
from app.services.audio_preprocessing import (
    PreprocessedAudioDataset,
    PreprocessedAudioRecord,
    inspect_single_audio_file,
)
from app.services.audio_url_service import (
    SUPPORTED_AUDIO_EXTENSIONS,
    fetch_and_cache_audio_url,
    validate_url_and_resolve,
)
from app.services.file_service import (
    delete_cleaned_audio_dir,
    delete_cleaned_file,
    resolve_record_audio_disk_path,
    resolve_safe_audio_bundle_dir,
    resolve_safe_audio_member_path,
    resolve_safe_cleaned_audio_dir,
    save_cleaned_file,
)
from app.utils.validators import DatasetValidationError, sanitize_display_filename

logger = logging.getLogger(__name__)
_AUD_PROGRESS_LOCK = threading.Lock()

_DELETE_ACTIONS = {"remove_row", "keep_original_delete_copy", "delete_copies"}
_DISMISS_ACTIONS = {"dismiss_issue", "mark_false_positive"}
_RESTRICTED_MANUAL_TYPES = {
    "near_audio_duplicate",
    "audio_label_conflict",
    "potential_key_conflict",
}
_SIGNAL_TRANSFORM_ACTIONS = {
    "normalize_volume",
    "trim_silence",
    "declip_normalize",
    "denoise_and_normalize",
    "enhance_clarity",
    "resample_audio",
    "convert_channels",
    "convert_format",
}


def make_audio_session_factory(db: Session) -> Callable[[], Session]:
    bind = db.get_bind()
    return sessionmaker(autocommit=False, autoflush=False, bind=bind)


def compute_audio_suggestion_counts(suggestions: List[AudioCorrectionSuggestion]) -> Dict[str, int]:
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
                and s.recommended_action not in {"replace_audio", "edit_url", "replace_url"}
            ):
                counts["safe_bulk_pending"] += 1
            else:
                counts["manual_review_pending"] += 1
    return counts


def persist_audio_records(
    db: Session,
    audio_dataset_id: int,
    records: List[PreprocessedAudioRecord],
) -> None:
    objs = [
        AudioRecord(
            audio_dataset_id=audio_dataset_id,
            record_id=rec.record_id[:128],
            row_number=rec.row_number,
            relative_path=rec.relative_path[:512] if rec.relative_path else None,
            source_url=rec.source_url,
            fetch_status=rec.fetch_status[:48] if rec.fetch_status else None,
            filename=rec.filename[:255],
            audio_exists=rec.audio_exists,
            is_readable=rec.is_readable,
            is_corrupted=rec.is_corrupted,
            file_size=int(rec.file_size or 0),
            sha256_hash=rec.sha256_hash,
            audio_fingerprint=rec.audio_fingerprint,
            duration_seconds=rec.duration_seconds,
            sample_rate=rec.sample_rate,
            channels=rec.channels,
            bit_depth=rec.bit_depth,
            detected_format=rec.detected_format,
            declared_extension=rec.declared_extension,
            codec_info=rec.codec_info,
            peak_amplitude=rec.peak_amplitude,
            rms_volume_db=rec.rms_volume_db,
            silence_pct=rec.silence_pct,
            clipping_pct=rec.clipping_pct,
            noise_floor_db=rec.noise_floor_db,
            waveform_peaks=rec.waveform_peaks or [],
            transcript=rec.transcript,
            has_transcript_field=rec.has_transcript_field,
            speaker_id=rec.speaker_id[:255] if rec.speaker_id else None,
            label=rec.label[:255] if rec.label else None,
            has_label_field=rec.has_label_field,
            error_reason=rec.error_reason,
            raw_record=rec.raw_record or {},
            quality_metrics=rec.quality_metrics or {},
            folder_label=rec.folder_label[:255] if rec.folder_label else None,
        )
        for rec in records
    ]
    if objs:
        db.bulk_save_objects(objs)


def reconstruct_preprocessed_audio_dataset(
    dataset: AudioDataset,
    db_records: List[AudioRecord],
) -> PreprocessedAudioDataset:
    bundle_dir = resolve_safe_audio_bundle_dir(dataset.stored_bundle_id)
    extracted_dir = bundle_dir / "extracted"
    recs = [
        PreprocessedAudioRecord(
            record_id=r.record_id,
            row_number=r.row_number,
            relative_path=r.relative_path,
            source_url=r.source_url,
            fetch_status=r.fetch_status,
            filename=r.filename,
            audio_exists=r.audio_exists,
            is_readable=r.is_readable,
            is_corrupted=r.is_corrupted,
            file_size=int(r.file_size or 0),
            sha256_hash=r.sha256_hash,
            audio_fingerprint=r.audio_fingerprint,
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
            waveform_peaks=list(r.waveform_peaks or []),
            transcript=r.transcript,
            has_transcript_field=r.has_transcript_field,
            speaker_id=r.speaker_id,
            label=r.label,
            has_label_field=r.has_label_field,
            error_reason=r.error_reason,
            raw_record=dict(r.raw_record or {}),
            quality_metrics=dict(r.quality_metrics or {}),
            folder_label=r.folder_label,
        )
        for r in db_records
    ]
    return PreprocessedAudioDataset(
        dataset_mode=dataset.dataset_mode,
        source_type=dataset.source_type,
        bundle_id=dataset.stored_bundle_id,
        extracted_dir=extracted_dir,
        records=recs,
        available_columns=list(dataset.available_columns or []),
        selected_audio_column=dataset.selected_audio_column,
        selected_transcript_column=dataset.selected_transcript_column,
        selected_speaker_column=dataset.selected_speaker_column,
        selected_label_column=dataset.selected_label_column,
        metadata_filename=dataset.metadata_filename,
        metadata_file_type=dataset.metadata_file_type,
        audio_stats=dict(dataset.audio_stats or {}),
    )


def execute_audio_analysis_run(
    run_id: int,
    session_factory: Callable[[], Session],
) -> None:
    """Execute Audio or Audio-Multimodal LangGraph pipeline using short-lived DB sessions."""
    with session_factory() as db:
        run = db.query(AudioAnalysisRun).filter(AudioAnalysisRun.id == run_id).first()
        if not run:
            return
        dataset = db.query(AudioDataset).filter(AudioDataset.id == run.audio_dataset_id).first()
        if not dataset:
            run.status = "failed"
            run.current_stage = "failed"
            run.error_message = "Associated audio dataset not found."
            run.completed_at = datetime.now(timezone.utc)
            db.commit()
            return

        db_records = (
            db.query(AudioRecord)
            .filter(AudioRecord.audio_dataset_id == dataset.id)
            .order_by(AudioRecord.row_number.asc(), AudioRecord.id.asc())
            .all()
        )
        preprocessed = reconstruct_preprocessed_audio_dataset(dataset, db_records)
        if run.audio_column:
            preprocessed.selected_audio_column = run.audio_column
        if run.transcript_column is not None:
            preprocessed.selected_transcript_column = run.transcript_column or None
            if preprocessed.selected_transcript_column:
                for rec in preprocessed.records:
                    if rec.raw_record and preprocessed.selected_transcript_column in rec.raw_record:
                        raw_t = rec.raw_record.get(preprocessed.selected_transcript_column)
                        rec.has_transcript_field = True
                        rec.transcript = None if raw_t is None else str(raw_t)
        if run.speaker_column is not None:
            preprocessed.selected_speaker_column = run.speaker_column or None
            if preprocessed.selected_speaker_column:
                for rec in preprocessed.records:
                    if rec.raw_record and preprocessed.selected_speaker_column in rec.raw_record:
                        raw_s = rec.raw_record.get(preprocessed.selected_speaker_column)
                        rec.speaker_id = None if raw_s is None else (str(raw_s).strip() or None)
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
        run.current_stage = "running_audio_agents"
        run.agent_states = (
            initial_audio_multimodal_agent_states()
            if dataset_mode == "multimodal"
            else initial_audio_agent_states()
        )
        db.commit()

    def _on_progress(stage: str, agent_updates: Dict[str, Any]) -> None:
        with _AUD_PROGRESS_LOCK:
            with session_factory() as progress_db:
                prun = progress_db.query(AudioAnalysisRun).filter(AudioAnalysisRun.id == run_id).first()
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
                pipeline_res = run_audio_multimodal_detection_pipeline(
                    preprocessed=preprocessed,
                    config=config,
                    progress_callback=_on_progress,
                )
            else:
                pipeline_res = run_audio_detection_pipeline(
                    preprocessed=preprocessed,
                    config=config,
                    progress_callback=_on_progress,
                )

        issues_payload: List[Dict[str, Any]] = pipeline_res.get("issues", [])
        suggestions_payload: List[Dict[str, Any]] = pipeline_res.get("correction_suggestions", [])
        final_agent_states: Dict[str, Any] = pipeline_res.get("agent_states", {})
        summary_report: Dict[str, Any] = pipeline_res.get("summary_report", {})

        readable_count = sum(
            1 for r in preprocessed.records if r.audio_exists and r.is_readable and not r.is_corrupted
        )
        before_eval = compute_audio_quality_scores(
            total_records=len(preprocessed.records),
            readable_audio_files=readable_count,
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
            run = db.query(AudioAnalysisRun).filter(AudioAnalysisRun.id == run_id).first()
            if not run:
                return

            db.query(AudioCorrectionSuggestion).filter(
                AudioCorrectionSuggestion.audio_analysis_run_id == run.id
            ).delete(synchronize_session=False)
            db.query(AudioQualityIssue).filter(
                AudioQualityIssue.audio_analysis_run_id == run.id
            ).delete(synchronize_session=False)

            issue_objs = [
                AudioQualityIssue(
                    audio_analysis_run_id=run.id,
                    audio_dataset_id=run.audio_dataset_id,
                    agent_name=str(item.get("agent_name", "Audio Agent"))[:64],
                    issue_category=str(item.get("issue_category", "audio_signal"))[:64],
                    issue_type=str(item.get("issue_type", "unknown"))[:64],
                    severity=str(item.get("severity", "medium"))[:24],
                    record_id=str(item.get("record_id", "aud_0"))[:128],
                    row_number=item.get("row_number"),
                    audio_path=str(item["audio_path"])[:512] if item.get("audio_path") else None,
                    field_name=str(item["field_name"])[:255] if item.get("field_name") else None,
                    observed_value=(
                        None if item.get("observed_value") is None else str(item.get("observed_value"))
                    ),
                    matched_record_id=(
                        str(item["matched_record_id"])[:128] if item.get("matched_record_id") else None
                    ),
                    matched_audio_path=(
                        str(item["matched_audio_path"])[:512] if item.get("matched_audio_path") else None
                    ),
                    similarity_score=item.get("similarity_score"),
                    suggested_action=(
                        str(item["suggested_action"])[:64] if item.get("suggested_action") else None
                    ),
                    explanation=str(item.get("explanation", "Audio quality issue detected.")),
                    details=item.get("details") or {},
                )
                for item in issues_payload
            ]
            if issue_objs:
                db.add_all(issue_objs)
                db.flush()

            issue_id_by_idx = {idx: obj.id for idx, obj in enumerate(issue_objs)}
            sugg_objs = [
                AudioCorrectionSuggestion(
                    audio_analysis_run_id=run.id,
                    audio_dataset_id=run.audio_dataset_id,
                    issue_id=issue_id_by_idx.get(s.get("issue_index")),
                    agent_name=str(s.get("agent_name", "Audio Correction Agent"))[:64],
                    issue_category=str(s.get("issue_category", "audio_signal"))[:64],
                    issue_type=str(s.get("issue_type", "unknown"))[:64],
                    severity=str(s.get("severity", "medium"))[:24],
                    record_id=str(s.get("record_id", "aud_0"))[:128],
                    row_number=s.get("row_number"),
                    audio_path=str(s["audio_path"])[:512] if s.get("audio_path") else None,
                    field_name=str(s["field_name"])[:255] if s.get("field_name") else None,
                    original_value=s.get("original_value"),
                    suggested_value=s.get("suggested_value"),
                    matched_record_id=(
                        str(s["matched_record_id"])[:128] if s.get("matched_record_id") else None
                    ),
                    matched_audio_path=(
                        str(s["matched_audio_path"])[:512] if s.get("matched_audio_path") else None
                    ),
                    recommended_action=str(s.get("recommended_action", "manual_review"))[:64],
                    reasoning=str(s.get("reasoning", "")),
                    evidence=s.get("evidence") or {},
                    expected_impact=s.get("expected_impact"),
                    confidence=float(s.get("confidence", 0.75)),
                    requires_manual_review=bool(s.get("requires_manual_review", True)),
                    status="pending",
                )
                for s in suggestions_payload
            ]
            if sugg_objs:
                db.add_all(sugg_objs)

            run.status = "completed"
            run.current_stage = "completed"
            run.agent_states = final_agent_states
            run.summary_report = summary_report
            run.total_records = len(preprocessed.records)
            run.total_audio_files = sum(1 for r in preprocessed.records if r.audio_exists)
            run.total_issues = len(issue_objs)
            run.error_message = None
            run.completed_at = datetime.now(timezone.utc)
            db.commit()
    except Exception as exc:
        logger.exception("audio_analysis_run_failed run_id=%s error=%s", run_id, exc)
        with session_factory() as err_db:
            run = err_db.query(AudioAnalysisRun).filter(AudioAnalysisRun.id == run_id).first()
            if run:
                run.status = "failed"
                run.current_stage = "failed"
                run.error_message = str(exc)[:2000]
                run.completed_at = datetime.now(timezone.utc)
                err_db.commit()


def decide_audio_suggestion(
    suggestion: AudioCorrectionSuggestion,
    current_user: User,
    decision: str,
    edited_value: Optional[str],
    selected_action: Optional[str],
    confirm_destructive: bool,
    notes: Optional[str],
    db: Session,
    retained_record_id: Optional[str] = None,
    retained_row_number: Optional[int] = None,
) -> AudioCorrectionSuggestion:
    if suggestion.status == "applied":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Already-applied corrections cannot be modified directly. Use Undo first.",
        )

    action = (selected_action or suggestion.recommended_action or "").strip()

    if decision == "approved":
        if action in {"delete_both", "remove_row"} and suggestion.issue_type in _RESTRICTED_MANUAL_TYPES and not confirm_destructive:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Destructive removal on near-duplicates or conflicts requires explicit confirmation (confirm_destructive=true).",
            )
        if action == "replace_audio" and not suggestion.replacement_stored_filename:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Upload a replacement audio file first before approving 'replace_audio'.",
            )
        if action in {"edit_url", "replace_url"}:
            candidate_url = (edited_value if edited_value is not None else suggestion.edited_value or "").strip()
            if not candidate_url:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Please provide a valid HTTP/HTTPS audio URL before approving URL replacement.",
                )
            ok, _, err_msg, _ = validate_url_and_resolve(candidate_url)
            if not ok:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid replacement audio URL: {err_msg}",
                )
            edited_value = candidate_url
        if action in {"edit_label", "edit_transcript", "edit_metadata"}:
            final_val = edited_value if edited_value is not None else (suggestion.edited_value or suggestion.suggested_value)
            if final_val is None or str(final_val).strip() == "":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Please supply a non-empty edited value before approving this correction.",
                )

    before_val = suggestion.edited_value or suggestion.suggested_value or suggestion.original_value or suggestion.audio_path
    if selected_action:
        suggestion.recommended_action = action
    if edited_value is not None:
        suggestion.edited_value = edited_value
    suggestion.status = decision

    ev = dict(suggestion.evidence or {})
    if selected_action:
        ev["selected_action"] = action
    if action == "keep_one":
        ev["retained_record_id"] = retained_record_id or suggestion.matched_record_id
        if retained_row_number is not None:
            ev["retained_row_number"] = retained_row_number
    if action in _DISMISS_ACTIONS:
        ev["dismissed_false_positive"] = True
    elif decision == "approved" and ev.get("dismissed_false_positive"):
        ev.pop("dismissed_false_positive", None)
    suggestion.evidence = ev

    decision_log = (
        action
        if action in _DISMISS_ACTIONS
        else "edit_url"
        if (edited_value is not None and action in {"edit_url", "replace_url"})
        else "edit"
        if edited_value is not None
        else decision
    )
    db.add(
        AudioCorrectionDecision(
            suggestion_id=suggestion.id,
            audio_analysis_run_id=suggestion.audio_analysis_run_id,
            user_id=current_user.id,
            decision=decision_log,
            before_value=before_val,
            after_value=suggestion.edited_value or suggestion.suggested_value or action,
            notes=notes,
        )
    )
    db.commit()
    db.refresh(suggestion)
    return suggestion


def upload_replacement_audio(
    suggestion: AudioCorrectionSuggestion,
    dataset: AudioDataset,
    raw_filename: str,
    content: bytes,
    current_user: User,
    db: Session,
) -> AudioCorrectionSuggestion:
    """Validate and stage replacement audio inside bundle/replacements without modifying originals."""
    if suggestion.status == "applied":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Already-applied corrections cannot be replaced directly. Use Undo first.",
        )
    clean_name = sanitize_display_filename(raw_filename)
    ext = Path(clean_name).suffix.lower().lstrip(".")
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported replacement audio format '.{ext}'.",
        )
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Replacement audio is empty.")

    bundle_dir = resolve_safe_audio_bundle_dir(dataset.stored_bundle_id)
    rep_dir = bundle_dir / "replacements"
    rep_dir.mkdir(parents=True, exist_ok=True)
    stored_rep_name = f"rep_{suggestion.id}_{uuid.uuid4().hex[:10]}.{ext}"
    rep_path = resolve_safe_audio_member_path(rep_dir, stored_rep_name)
    rep_path.write_bytes(content)

    probe = inspect_single_audio_file(rep_path, declared_extension=ext)
    if not probe.get("is_readable") or probe.get("is_corrupted"):
        rep_path.unlink(missing_ok=True)
        raise DatasetValidationError(
            f"Uploaded replacement audio '{clean_name}' is corrupted or unreadable: {probe.get('error_reason')}"
        )

    suggestion.replacement_stored_filename = stored_rep_name
    suggestion.replacement_filename = clean_name
    suggestion.recommended_action = "replace_audio"
    suggestion.status = "approved"
    ev = dict(suggestion.evidence or {})
    ev["selected_action"] = "replace_audio"
    ev["replacement_meta"] = {
        "filename": clean_name,
        "format": probe.get("detected_format"),
        "sample_rate": probe.get("sample_rate"),
        "channels": probe.get("channels"),
        "duration_seconds": probe.get("duration_seconds"),
    }
    suggestion.evidence = ev

    db.add(
        AudioCorrectionDecision(
            suggestion_id=suggestion.id,
            audio_analysis_run_id=suggestion.audio_analysis_run_id,
            user_id=current_user.id,
            decision="replace_audio",
            before_value=suggestion.audio_path or suggestion.original_value,
            after_value=clean_name,
            notes=f"Uploaded validated replacement audio '{clean_name}'",
        )
    )
    db.commit()
    db.refresh(suggestion)
    return suggestion


def bulk_decide_audio_suggestions(
    run: AudioAnalysisRun,
    suggestion_ids: List[int],
    decision: str,
    notes: Optional[str],
    current_user: User,
    db: Session,
) -> Dict[str, Any]:
    suggestions = (
        db.query(AudioCorrectionSuggestion)
        .filter(
            AudioCorrectionSuggestion.audio_analysis_run_id == run.id,
            AudioCorrectionSuggestion.id.in_(suggestion_ids),
            AudioCorrectionSuggestion.status != "applied",
        )
        .order_by(AudioCorrectionSuggestion.id.asc())
        .all()
    )

    updated: List[AudioCorrectionSuggestion] = []
    skipped_manual: List[int] = []

    for sugg in suggestions:
        is_restricted = (
            sugg.requires_manual_review
            or float(sugg.confidence or 0.0) < 0.85
            or sugg.issue_type in _RESTRICTED_MANUAL_TYPES
            or (sugg.recommended_action == "replace_audio" and not sugg.replacement_stored_filename)
            or (sugg.recommended_action in {"edit_url", "replace_url"} and not sugg.edited_value)
        )
        if decision == "approved" and is_restricted:
            skipped_manual.append(sugg.id)
            continue

        sugg.status = decision
        db.add(
            AudioCorrectionDecision(
                suggestion_id=sugg.id,
                audio_analysis_run_id=run.id,
                user_id=current_user.id,
                decision=decision,
                before_value=sugg.original_value or sugg.audio_path,
                after_value=sugg.edited_value or sugg.suggested_value or sugg.recommended_action,
                notes=notes or f"Bulk {decision}",
            )
        )
        updated.append(sugg)

    if decision == "approved" and suggestions and not updated and skipped_manual:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Selected suggestion(s) require manual review (such as near duplicates, label conflicts, "
                "or replacement audio/URL edits) and cannot be bulk-approved."
            ),
        )

    db.commit()
    for item in updated:
        db.refresh(item)
    return {"updated": updated, "skipped_manual_review_ids": skipped_manual}


def _load_pcm_float32(src_path: Path) -> Tuple[np.ndarray, int]:
    """Load audio PCM samples as float32 shape (N, C) using soundfile or PyAV."""
    try:
        data, sr = sf.read(str(src_path), dtype="float32", always_2d=True)
        return data, int(sr)
    except Exception:
        with av.open(str(src_path), mode="r") as container:
            streams = [s for s in container.streams if s.type == "audio"]
            if not streams:
                raise ValueError("No audio stream found.")
            stream = streams[0]
            sr = int(stream.cctx.sample_rate or 16000)
            ch = int(stream.cctx.channels or 1)
            resampler = av.AudioResampler(format="flt", layout="mono" if ch == 1 else "stereo", rate=sr)
            chunks: List[np.ndarray] = []
            for frame in container.decode(stream):
                for out_f in resampler.resample(frame):
                    arr = out_f.to_ndarray()
                    if arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
                        arr = arr.T
                    elif arr.ndim == 1:
                        arr = arr.reshape(-1, ch)
                    chunks.append(arr.astype(np.float32, copy=False))
            for out_f in resampler.resample(None):
                arr = out_f.to_ndarray()
                if arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
                    arr = arr.T
                elif arr.ndim == 1:
                    arr = arr.reshape(-1, ch)
                chunks.append(arr.astype(np.float32, copy=False))
            if not chunks:
                raise ValueError("Empty decoded audio stream.")
            return np.vstack(chunks), sr


def _write_audio_output(dest_path: Path, pcm: np.ndarray, sr: int, target_fmt: str) -> None:
    fmt = (target_fmt or "WAV").upper()
    if fmt == "AIF":
        fmt = "AIFF"
    pcm_clean = np.nan_to_num(pcm, nan=0.0, posinf=1.0, neginf=-1.0)
    pcm_clean = np.clip(pcm_clean, -1.0, 1.0).astype(np.float32, copy=False)

    if fmt in {"WAV", "FLAC", "OGG", "AIFF"}:
        sf_kwargs: Dict[str, Any] = {"format": fmt}
        if fmt == "WAV":
            sf_kwargs["subtype"] = "PCM_16"
        elif fmt == "OGG":
            sf_kwargs["subtype"] = "VORBIS"
        sf.write(str(dest_path), pcm_clean, sr, **sf_kwargs)
        return

    # PyAV fallback for MP3/AAC/etc.
    out_ch = pcm_clean.shape[1] if pcm_clean.ndim == 2 else 1
    layout = "mono" if out_ch == 1 else "stereo"
    codec = "libmp3lame" if fmt == "MP3" else ("aac" if fmt in {"M4A", "AAC"} else "pcm_s16le")
    with av.open(str(dest_path), mode="w") as out_c:
        stream = out_c.add_stream(codec, rate=sr)
        stream.layout = layout
        # Encode in chunks
        step = 1152
        for start in range(0, len(pcm_clean), step):
            block = pcm_clean[start : start + step]
            arr_t = block.T if block.ndim == 2 else block.reshape(1, -1)
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(arr_t), format="fltp", layout=layout)
            frame.sample_rate = sr
            for pkt in stream.encode(frame):
                out_c.mux(pkt)
        for pkt in stream.encode(None):
            out_c.mux(pkt)


def _measure_lufs(pcm: np.ndarray, sr: int) -> float:
    """Measure integrated ITU-R BS.1770 K-weighted loudness in LUFS."""
    if pcm.size == 0:
        return -120.0
    mono = np.mean(pcm.astype(np.float64), axis=1) if pcm.ndim == 2 and pcm.shape[1] > 1 else pcm.reshape(-1).astype(np.float64)
    fs = max(4000.0, float(sr))
    k1 = _math.tan(_math.pi * min(1681.974450955533, fs * 0.45) / fs)
    vh = 10.0 ** (3.999843853973347 / 20.0)
    vb = vh ** 0.4996667741545416
    q1 = 0.7071752369554196
    a0_1 = 1.0 + k1 / q1 + k1 * k1
    b1 = np.array([(vh + vb * k1 / q1 + k1 * k1) / a0_1, 2.0 * (k1 * k1 - vh) / a0_1, (vh - vb * k1 / q1 + k1 * k1) / a0_1])
    a1 = np.array([1.0, 2.0 * (k1 * k1 - 1.0) / a0_1, (1.0 - k1 / q1 + k1 * k1) / a0_1])

    k2 = _math.tan(_math.pi * min(38.13547087602444, fs * 0.25) / fs)
    q2 = 0.5003270373238773
    a0_2 = 1.0 + k2 / q2 + k2 * k2
    b2 = np.array([1.0 / a0_2, -2.0 / a0_2, 1.0 / a0_2])
    a2 = np.array([1.0, 2.0 * (k2 * k2 - 1.0) / a0_2, (1.0 - k2 / q2 + k2 * k2) / a0_2])

    kw = lfilter(b2, a2, lfilter(b1, a1, mono))
    mean_sq = max(float(np.mean(kw ** 2)), 1e-12)
    return round(max(-120.0, -0.691 + 10.0 * _math.log10(mean_sq)), 2)


def _apply_safe_gain_with_ceiling(pcm: np.ndarray, desired_gain: float, ceiling_db: float = -1.0) -> np.ndarray:
    """Apply gain while preventing clipping via peak ceiling & smooth soft-knee peak limiting."""
    ceiling_amp = 10.0 ** (ceiling_db / 20.0)
    scaled = pcm.astype(np.float64) * float(desired_gain)
    peak = float(np.max(np.abs(scaled))) if scaled.size else 0.0
    if peak > ceiling_amp and peak > 1e-9:
        knee = 0.78 * ceiling_amp
        over = np.maximum(0.0, np.abs(scaled) - knee)
        headroom = ceiling_amp - knee
        compressed = np.where(
            np.abs(scaled) > knee,
            np.sign(scaled) * (knee + headroom * np.tanh(over / max(headroom, 1e-6))),
            scaled,
        )
        new_peak = float(np.max(np.abs(compressed)))
        if new_peak > ceiling_amp:
            compressed = compressed * (ceiling_amp / new_peak)
        scaled = compressed
    return np.clip(scaled, -ceiling_amp, ceiling_amp).astype(np.float32)


def _apply_signal_and_format_transforms(
    src_path: Path,
    dest_path: Path,
    transforms: List[Dict[str, Any]],
    default_format: str,
) -> Tuple[Path, str, List[Tuple[Dict[str, Any], str, str, str]]]:
    """Apply safe DSP/format transformations to a separate cleaned audio file copy."""
    pcm, sr = _load_pcm_float32(src_path)
    target_fmt = default_format.upper()
    out_path = dest_path
    applied_notes: List[Tuple[Dict[str, Any], str, str, str]] = []

    # Sort so structural/DSP adjustments happen before format encoding
    order_rank = {
        "denoise_and_normalize": 0,
        "enhance_clarity": 1,
        "trim_silence": 2,
        "declip_normalize": 3,
        "normalize_volume": 4,
        "convert_channels": 5,
        "resample_audio": 6,
        "convert_format": 7,
    }
    sorted_t = sorted(transforms, key=lambda x: order_rank.get(x["recommended_action"], 9))

    for ts in sorted_t:
        act = ts["recommended_action"]
        ref = (ts.get("evidence") or {}).get("reference_values", {})
        val_override = ts.get("edited_value") or ts.get("suggested_value")

        if act == "denoise_and_normalize":
            # DC removal + Butterworth 80Hz high-pass + STFT spectral noise reduction + safe -20 LUFS normalization
            pcm = pcm - np.mean(pcm, axis=0, keepdims=True)
            if sr >= 600 and len(pcm) > 18:
                sos_hp = butter(2, min(80.0, sr * 0.25), btype="high", fs=sr, output="sos")
                for c in range(pcm.shape[1]):
                    pcm[:, c] = sosfiltfilt(sos_hp, pcm[:, c].astype(np.float64)).astype(np.float32)

            if len(pcm) >= 128:
                nperseg = min(512, max(64, len(pcm) // 4))
                noverlap = nperseg // 2
                cleaned_cols: List[np.ndarray] = []
                for c in range(pcm.shape[1]):
                    sig_c = pcm[:, c].astype(np.float64)
                    _, _, Zxx = stft(sig_c, fs=sr, nperseg=nperseg, noverlap=noverlap)
                    mag = np.abs(Zxx)
                    # Estimate noise profile from 15th-percentile magnitude per frequency bin
                    noise_floor = np.percentile(mag, 15, axis=1, keepdims=True)
                    gain_mask = np.clip(1.0 - 1.55 * (noise_floor / (mag + 1e-9)), 0.10, 1.0)
                    # Temporal smoothing across adjacent frames to suppress musical noise
                    if gain_mask.shape[1] >= 3:
                        padded = np.pad(gain_mask, ((0, 0), (1, 1)), mode="edge")
                        gain_mask = 0.25 * padded[:, :-2] + 0.50 * padded[:, 1:-1] + 0.25 * padded[:, 2:]
                    _, rec_c = istft(Zxx * gain_mask, fs=sr, nperseg=nperseg, noverlap=noverlap)
                    if len(rec_c) >= len(sig_c):
                        cleaned_cols.append(rec_c[: len(sig_c)].astype(np.float32))
                    else:
                        padded_rec = np.zeros(len(sig_c), dtype=np.float32)
                        padded_rec[: len(rec_c)] = rec_c.astype(np.float32)
                        cleaned_cols.append(padded_rec)
                pcm = np.column_stack(cleaned_cols).astype(np.float32)

            cur_lufs = _measure_lufs(pcm, sr)
            if cur_lufs > -110.0:
                gain = 10.0 ** ((-20.0 - cur_lufs) / 20.0)
                pcm = _apply_safe_gain_with_ceiling(pcm, gain, ceiling_db=-1.0)
            method_label = "Spectral Noise Reduction & Loudness Normalization (-20.0 LUFS)"
            applied_notes.append((ts, str(ts.get("original_value") or "noisy"), "denoised (-20.0 LUFS)", method_label))

        elif act == "enhance_clarity":
            # Conservative enhancement: 180Hz high-pass mud/rumble cleanup + gentle presence shelf above 1.1kHz
            pcm = pcm - np.mean(pcm, axis=0, keepdims=True)
            if sr >= 1000 and len(pcm) > 18:
                sos_hp = butter(2, min(180.0, sr * 0.25), btype="high", fs=sr, output="sos")
                for c in range(pcm.shape[1]):
                    pcm[:, c] = sosfiltfilt(sos_hp, pcm[:, c].astype(np.float64)).astype(np.float32)
            if sr >= 4000 and len(pcm) > 18:
                shelf_fc = min(1100.0, sr * 0.35)
                sos_pres = butter(1, shelf_fc, btype="high", fs=sr, output="sos")
                # Conservative +6 dB upper presence boost without sharp artifacts
                for c in range(pcm.shape[1]):
                    ch_f = pcm[:, c].astype(np.float64)
                    pres = sosfiltfilt(sos_pres, ch_f)
                    pcm[:, c] = (ch_f + 1.0 * pres).astype(np.float32)
            cur_lufs = _measure_lufs(pcm, sr)
            if cur_lufs > -110.0:
                gain = 10.0 ** ((-20.0 - cur_lufs) / 20.0)
                pcm = _apply_safe_gain_with_ceiling(pcm, gain, ceiling_db=-1.0)
            method_label = "Conservative High-Pass & Presence EQ Enhancement"
            applied_notes.append((ts, str(ts.get("original_value") or "low_clarity"), "clarity enhanced (-20.0 LUFS)", method_label))

        elif act == "trim_silence":
            thresh = 10.0 ** (-45.0 / 20.0)
            pad = max(16, int(0.06 * sr))
            abs_env = np.max(np.abs(pcm), axis=1)
            active = np.where(abs_env >= thresh)[0]
            if len(active) > 0:
                lo = max(0, int(active[0]) - pad)
                hi = min(len(pcm), int(active[-1]) + pad + 1)
                trimmed = pcm[lo:hi]
                # Optionally collapse long internal silent gaps (>0.65s) down to smooth 0.20s pause
                max_pause = int(0.65 * sr)
                keep_pause = int(0.20 * sr)
                if len(trimmed) > max_pause * 2:
                    frame_len = max(64, int(0.025 * sr))
                    keep_chunks: List[np.ndarray] = []
                    silent_run = 0
                    for pos in range(0, len(trimmed), frame_len):
                        blk = trimmed[pos : pos + frame_len]
                        if float(np.sqrt(np.mean(blk.astype(np.float64) ** 2))) < thresh:
                            silent_run += len(blk)
                            if silent_run <= keep_pause:
                                keep_chunks.append(blk)
                        else:
                            silent_run = 0
                            keep_chunks.append(blk)
                    if keep_chunks:
                        trimmed = np.vstack(keep_chunks)
                if len(trimmed) > 0:
                    pcm = trimmed
            method_label = "Silence Trimming (-45 dBFS gate with 60ms fade padding)"
            applied_notes.append((ts, str(ts.get("original_value") or "silence"), f"trimmed to {len(pcm)/sr:.2f}s", method_label))

        elif act == "declip_normalize":
            peak = max(float(np.max(np.abs(pcm))), 1e-6)
            pcm = np.tanh(pcm * 0.9) / float(np.tanh(0.9))
            new_peak = max(float(np.max(np.abs(pcm))), 1e-6)
            ceil_amp = 10.0 ** (-1.5 / 20.0)
            pcm = pcm * (ceil_amp / new_peak)
            method_label = "Manual Headroom Attenuation (-1.5 dBFS ceiling; lost peaks not recoverable)"
            applied_notes.append((ts, f"peak={peak:.3f}", "headroom attenuated (-1.5 dBFS)", method_label))

        elif act == "normalize_volume":
            target_lufs = -20.0
            if val_override:
                try:
                    cleaned_str = str(val_override).lower().replace("lufs", "").replace("dbfs", "").replace("db", "").strip()
                    target_lufs = float(cleaned_str)
                    target_lufs = max(-35.0, min(-3.0, target_lufs))
                except ValueError:
                    pass
            cur_lufs = _measure_lufs(pcm, sr)
            if cur_lufs > -110.0:
                gain = 10.0 ** ((target_lufs - cur_lufs) / 20.0)
                pcm = _apply_safe_gain_with_ceiling(pcm, gain, ceiling_db=-1.0)
                method_label = (
                    f"Safe Loudness Attenuation ({target_lufs:.1f} LUFS, no clipping)"
                    if gain < 1.0
                    else f"Loudness Normalization ({target_lufs:.1f} LUFS)"
                )
            else:
                method_label = f"Loudness Normalization ({target_lufs:.1f} LUFS)"
            applied_notes.append((ts, str(ts.get("original_value") or "raw"), f"normalized to {target_lufs:.1f} LUFS", method_label))

        elif act == "convert_channels":
            target_ch = 1
            if val_override:
                try:
                    target_ch = 2 if "2" in str(val_override) or "stereo" in str(val_override).lower() else 1
                except Exception:
                    target_ch = int(ref.get("target_channels") or 1)
            elif ref.get("target_channels"):
                target_ch = int(ref["target_channels"])
            cur_ch = pcm.shape[1]
            if cur_ch != target_ch:
                if target_ch == 1:
                    pcm = np.mean(pcm, axis=1, keepdims=True).astype(np.float32)
                elif target_ch == 2 and cur_ch == 1:
                    pcm = np.repeat(pcm, 2, axis=1).astype(np.float32)
            applied_notes.append((ts, f"{cur_ch}ch", f"{pcm.shape[1]}ch", f"Channel Conversion ({pcm.shape[1]}ch)"))

        elif act == "resample_audio":
            target_sr = int(ref.get("target_sample_rate") or 16000)
            if val_override:
                try:
                    target_sr = int(float(str(val_override).lower().replace("hz", "").strip()))
                except ValueError:
                    pass
            if target_sr != sr and target_sr >= 8000:
                frac = Fraction(target_sr, sr).limit_denominator(1000)
                pcm = resample_poly(pcm, frac.numerator, frac.denominator, axis=0).astype(np.float32)
                old_sr = sr
                sr = target_sr
                applied_notes.append((ts, f"{old_sr} Hz", f"{sr} Hz", f"Audio Resampling ({sr} Hz)"))

        elif act == "convert_format":
            target_fmt = str(val_override or ref.get("target_format") or "WAV").upper()
            ext_new = "aiff" if target_fmt == "AIFF" else target_fmt.lower()
            out_path = out_path.with_suffix(f".{ext_new}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            applied_notes.append((ts, str(ts.get("original_value") or default_format), target_fmt, f"Format Conversion ({target_fmt})"))

    _write_audio_output(out_path, pcm, sr, target_fmt)
    return out_path, target_fmt, applied_notes


def _suggestion_snapshot(s: AudioCorrectionSuggestion) -> Dict[str, Any]:
    return {
        "id": s.id,
        "record_id": s.record_id,
        "row_number": s.row_number,
        "audio_path": s.audio_path,
        "matched_record_id": s.matched_record_id,
        "matched_audio_path": s.matched_audio_path,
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
            "near_audio_duplicate",
            "normalized_duplicate",
            "semantic_duplicate",
        }:
            a = str(s.get("audio_path") or s.get("original_value") or "").strip()
            b = str(s.get("matched_audio_path") or (s.get("evidence") or {}).get("reference_values", {}).get("matched_text") or "").strip()
            if a or b:
                kept.add(tuple(sorted((a, b))))
    return kept


def _audio_metrics_snapshot(rec: Any, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Extract normalized before/after signal quality metrics for UI & evidence reporting."""
    qm = dict((meta or {}).get("quality_metrics") or getattr(rec, "quality_metrics", None) or {})
    rms_db = (meta or {}).get("rms_volume_db", getattr(rec, "rms_volume_db", qm.get("rms_volume_db")))
    nf_db = (meta or {}).get("noise_floor_db", getattr(rec, "noise_floor_db", qm.get("noise_floor_db")))
    snr_db = qm.get("estimated_snr_db")
    if snr_db is None and rms_db is not None and nf_db is not None:
        snr_db = round(float(rms_db) - float(nf_db), 2)
    return {
        "duration_seconds": (meta or {}).get("duration_seconds", getattr(rec, "duration_seconds", qm.get("duration_seconds"))),
        "sample_rate": (meta or {}).get("sample_rate", getattr(rec, "sample_rate", qm.get("sample_rate"))),
        "channels": (meta or {}).get("channels", getattr(rec, "channels", qm.get("channels"))),
        "loudness_lufs": qm.get("loudness_lufs", rms_db),
        "rms_volume_db": rms_db,
        "noise_floor_db": nf_db,
        "estimated_snr_db": snr_db,
        "clarity_score": qm.get("clarity_score"),
        "silence_pct": (meta or {}).get("silence_pct", getattr(rec, "silence_pct", qm.get("silence_pct"))),
        "clipping_pct": (meta or {}).get("clipping_pct", getattr(rec, "clipping_pct", qm.get("clipping_pct"))),
        "peak_amplitude": (meta or {}).get("peak_amplitude", getattr(rec, "peak_amplitude", qm.get("peak_amplitude"))),
    }


def _materialize_and_evaluate_cleaned_audio_zip(
    dataset: AudioDataset,
    db_records: List[AudioRecord],
    active_snaps: List[Dict[str, Any]],
    run_config: Dict[str, Any],
    dataset_version: str,
    export_filename: str,
    run_id: Optional[int] = None,
    cleaned_dir_name: Optional[str] = None,
) -> Tuple[bytes, int, int, int, int, int, List[Dict[str, Any]], Dict[str, Any], Dict[int, Dict[str, Any]]]:
    """Build separate cleaned audio directory + ZIP without modifying originals, then re-run detection & DQS."""
    bundle_dir = resolve_safe_audio_bundle_dir(dataset.stored_bundle_id)
    rep_dir = bundle_dir / "replacements"

    drop_rows: Set[int] = set()
    skipped_record_ids: Set[str] = set()
    dismissed_issue_keys: Set[Tuple[str, str]] = set()
    replacements_by_row: Dict[int, Dict[str, Any]] = {}
    url_edits_by_row: Dict[int, Dict[str, Any]] = {}
    transforms_by_row: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    metadata_edits_by_row: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    changes_summary: List[Dict[str, Any]] = []

    row_by_rec_id = {r.record_id: r.row_number for r in db_records}

    for s in active_snaps:
        act = s["recommended_action"]
        rnum = s.get("row_number")
        if act == "delete_both":
            for target_rn in (row_by_rec_id.get(s.get("matched_record_id") or ""), rnum):
                if target_rn is not None:
                    drop_rows.add(int(target_rn))
            changes_summary.append(
                {
                    "suggestion_id": s["id"],
                    "record_id": f"{s.get('matched_record_id') or 'anchor'} + {s['record_id']}",
                    "action": act,
                    "before": s.get("audio_path") or s.get("original_value"),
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
                    "before": s.get("audio_path") or s.get("original_value"),
                    "after": f"[retained occurrence; removed row {drop_rn}]",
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
                    "before": s.get("audio_path") or s.get("original_value"),
                    "after": "[record removed from cleaned dataset]",
                }
            )
            continue

        if act in {"keep_both", "skip_record"} or act in _DISMISS_ACTIONS:
            rec_str = str(s.get("record_id") or "")
            if act in _DISMISS_ACTIONS:
                dismissed_issue_keys.add((rec_str, str(s.get("issue_type") or "")))
            else:
                skipped_record_ids.add(rec_str)
            changes_summary.append(
                {
                    "suggestion_id": s["id"],
                    "record_id": s["record_id"],
                    "row_number": rnum,
                    "action": act,
                    "before": s.get("audio_path") or s.get("original_value"),
                    "after": "[dismissed as false positive]" if act in _DISMISS_ACTIONS else "[kept unchanged per reviewer decision]",
                }
            )
            continue

        if rnum is None:
            continue
        r_int = int(rnum)

        if act == "replace_audio" and s.get("replacement_stored_filename"):
            replacements_by_row[r_int] = s
            changes_summary.append(
                {
                    "suggestion_id": s["id"],
                    "record_id": s["record_id"],
                    "row_number": r_int,
                    "action": act,
                    "before": s.get("audio_path"),
                    "after": s.get("replacement_filename"),
                }
            )
        elif act in {"edit_url", "replace_url"}:
            url_edits_by_row[r_int] = s
        elif act in _SIGNAL_TRANSFORM_ACTIONS:
            transforms_by_row[r_int].append(s)
        elif act in {"normalize_label", "edit_label", "edit_transcript", "edit_metadata"}:
            metadata_edits_by_row[r_int].append(s)

    removed_count = 0
    replaced_count = 0
    transformed_count = 0
    kept_records: List[PreprocessedAudioRecord] = []
    cleaned_metadata_rows: List[Dict[str, Any]] = []
    processing_results_by_sugg: Dict[int, Dict[str, Any]] = {}
    processing_failures: List[Dict[str, Any]] = []
    manifest_records: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="dg_aud_clean_") as tmp_root:
        tmp_dir = Path(tmp_root)
        cleaned_audio_dir = tmp_dir / "files"
        cleaned_audio_dir.mkdir(parents=True, exist_ok=True)

        for rec in db_records:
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
            new_transcript = rec.transcript
            new_speaker = rec.speaker_id

            for ms in metadata_edits_by_row.get(rec.row_number, []):
                new_val = ms.get("edited_value") if ms.get("edited_value") is not None else ms.get("suggested_value")
                if new_val is None:
                    continue
                target_field = ms.get("field_name")
                if ms["recommended_action"] in {"edit_label", "normalize_label"} or target_field == dataset.selected_label_column:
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
                elif ms["recommended_action"] == "edit_transcript" or target_field == dataset.selected_transcript_column:
                    old_v = new_transcript
                    new_transcript = str(new_val)
                    if dataset.selected_transcript_column:
                        row_meta[dataset.selected_transcript_column] = new_transcript
                    changes_summary.append(
                        {
                            "suggestion_id": ms["id"],
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "action": ms["recommended_action"],
                            "before": old_v,
                            "after": new_transcript,
                        }
                    )
                elif target_field:
                    old_v = row_meta.get(target_field)
                    row_meta[target_field] = new_val
                    if target_field == dataset.selected_speaker_column:
                        new_speaker = str(new_val)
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

            rep_sugg = replacements_by_row.get(rec.row_number)
            url_sugg = url_edits_by_row.get(rec.row_number)
            src_aud_path: Optional[Path] = None
            url_transport_override = (run_config or {}).get("_url_transport")
            url_resolver_override = (run_config or {}).get("_url_resolver")

            if rep_sugg:
                cand = resolve_safe_audio_member_path(rep_dir, rep_sugg["replacement_stored_filename"])
                if cand.is_file():
                    src_aud_path = cand
                    replaced_count += 1
                    rep_ext = cand.suffix.lstrip(".")
                    base_dir_rel = posixpath.dirname(new_rel_path) if "/" in new_rel_path else ""
                    rep_name = rep_sugg.get("replacement_filename") or f"{Path(new_filename).stem}.{rep_ext}"
                    new_filename = sanitize_display_filename(rep_name)
                    new_rel_path = f"{base_dir_rel}/{new_filename}" if base_dir_rel else new_filename
                    if dataset.selected_audio_column:
                        row_meta[dataset.selected_audio_column] = new_rel_path
            elif url_sugg:
                updated_url = str(url_sugg.get("edited_value") or "").strip()
                old_url = new_source_url or rec.relative_path
                if updated_url:
                    url_col = dataset.selected_audio_column or url_sugg.get("field_name") or "audio_url"
                    if url_col in row_meta or dataset.selected_audio_column:
                        row_meta[url_col] = updated_url
                    new_source_url = updated_url
                    fres = fetch_and_cache_audio_url(
                        updated_url,
                        bundle_dir / "url_cache",
                        transport=url_transport_override,
                        resolver=url_resolver_override,
                    )
                    if fres.ok and fres.cached_disk_path is not None and fres.cached_disk_path.is_file():
                        src_aud_path = fres.cached_disk_path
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
            elif rec.audio_exists and rec.relative_path:
                cand = resolve_record_audio_disk_path(bundle_dir, rec.relative_path)
                if cand.is_file():
                    src_aud_path = cand

            dest_aud_path: Optional[Path] = None
            orig_metrics = _audio_metrics_snapshot(rec)
            step_records: List[Dict[str, Any]] = []
            aud_transforms = transforms_by_row.get(rec.row_number, [])
            if src_aud_path is not None:
                dest_aud_path = resolve_safe_audio_member_path(cleaned_audio_dir, new_rel_path)
                dest_aud_path.parent.mkdir(parents=True, exist_ok=True)
                if aud_transforms and rec.is_readable and not rec.is_corrupted:
                    try:
                        default_fmt = rec.detected_format or (src_aud_path.suffix.lstrip(".").upper() or "WAV")
                        out_written_path, _, t_notes = _apply_signal_and_format_transforms(
                            src_aud_path, dest_aud_path, aud_transforms, default_fmt
                        )
                        transformed_count += 1
                        if out_written_path != dest_aud_path:
                            dest_aud_path = out_written_path
                            new_rel_path = out_written_path.relative_to(cleaned_audio_dir).as_posix()
                            new_filename = out_written_path.name
                            if dataset.selected_audio_column:
                                row_meta[dataset.selected_audio_column] = new_rel_path
                        for ts_item, before_v, after_v, method_label in t_notes:
                            step_records.append(
                                {
                                    "suggestion": ts_item,
                                    "action": ts_item["recommended_action"],
                                    "correction_method": method_label,
                                    "before": before_v,
                                    "after": after_v,
                                }
                            )
                    except Exception as exc:
                        for ts_item in aud_transforms:
                            processing_failures.append(
                                {
                                    "suggestion_id": ts_item["id"],
                                    "record_id": rec.record_id,
                                    "audio_path": rec.relative_path or rec.filename,
                                    "action": ts_item["recommended_action"],
                                    "error": f"Failed to process audio '{rec.relative_path or rec.filename}': {exc}",
                                }
                            )
                else:
                    shutil.copy2(src_aud_path, dest_aud_path)
            elif aud_transforms:
                for ts_item in aud_transforms:
                    processing_failures.append(
                        {
                            "suggestion_id": ts_item["id"],
                            "record_id": rec.record_id,
                            "audio_path": rec.relative_path or rec.filename,
                            "action": ts_item["recommended_action"],
                            "error": f"Source audio file for '{rec.relative_path or rec.filename}' is missing or unreadable on disk.",
                        }
                    )

            if dest_aud_path is not None and dest_aud_path.is_file():
                decl_ext = (
                    (Path(urlsplit(new_source_url).path).suffix.lstrip(".").lower() or None)
                    if (new_source_url is not None and not transforms_by_row.get(rec.row_number))
                    else dest_aud_path.suffix.lstrip(".").lower()
                )
                meta = inspect_single_audio_file(dest_aud_path, declared_extension=decl_ext or "")
                after_metrics = _audio_metrics_snapshot(rec, meta)
                orig_audio_url = f"/api/audio-datasets/{dataset.id}/records/{rec.record_id}/audio"
                cleaned_audio_url = (
                    f"/api/audio-analysis/{run_id}/cleaned/records/{rec.record_id}/audio"
                    if run_id is not None
                    else None
                )
                if rep_sugg is not None:
                    processing_results_by_sugg[rep_sugg["id"]] = {
                        "processing_status": "applied",
                        "processing_error": None,
                        "correction_method": "Replacement audio upload",
                        "before_metrics": orig_metrics,
                        "after_metrics": after_metrics,
                        "original_audio_path": rec.relative_path or rec.filename,
                        "cleaned_audio_path": new_rel_path,
                        "original_audio_url": orig_audio_url,
                        "cleaned_audio_url": cleaned_audio_url,
                    }
                for sr_item in step_records:
                    ts_item = sr_item["suggestion"]
                    proc_info = {
                        "processing_status": "applied",
                        "processing_error": None,
                        "correction_method": sr_item["correction_method"],
                        "before_metrics": orig_metrics,
                        "after_metrics": after_metrics,
                        "original_audio_path": rec.relative_path or rec.filename,
                        "cleaned_audio_path": new_rel_path,
                        "original_audio_url": orig_audio_url,
                        "cleaned_audio_url": cleaned_audio_url,
                    }
                    processing_results_by_sugg[ts_item["id"]] = proc_info
                    changes_summary.append(
                        {
                            "suggestion_id": ts_item["id"],
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "action": sr_item["action"],
                            "correction_method": sr_item["correction_method"],
                            "before": sr_item["before"],
                            "after": sr_item["after"],
                            "processing_status": "applied",
                        }
                    )
                manifest_records.append(
                    {
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "relative_path": new_rel_path,
                        "filename": new_filename,
                    }
                )
                # Synchronize duration metadata column if it was flagged or transformed
                if transforms_by_row.get(rec.row_number) and meta.get("duration_seconds") is not None:
                    for dur_key in ("duration", "duration_seconds", "duration_sec"):
                        if dur_key in row_meta:
                            row_meta[dur_key] = round(float(meta["duration_seconds"]), 3)
                kept_records.append(
                    PreprocessedAudioRecord(
                        record_id=rec.record_id,
                        row_number=len(kept_records) + 1,
                        relative_path=new_rel_path,
                        source_url=new_source_url,
                        fetch_status="fetched" if new_source_url is not None else new_fetch_status,
                        filename=new_filename,
                        audio_exists=bool(meta["audio_exists"]),
                        is_readable=bool(meta["is_readable"]),
                        is_corrupted=bool(meta["is_corrupted"]),
                        file_size=int(meta.get("file_size", 0)),
                        sha256_hash=meta.get("sha256_hash"),
                        audio_fingerprint=meta.get("audio_fingerprint"),
                        duration_seconds=meta.get("duration_seconds"),
                        sample_rate=meta.get("sample_rate"),
                        channels=meta.get("channels"),
                        bit_depth=meta.get("bit_depth"),
                        detected_format=meta.get("detected_format"),
                        declared_extension=decl_ext,
                        codec_info=meta.get("codec_info"),
                        peak_amplitude=meta.get("peak_amplitude"),
                        rms_volume_db=meta.get("rms_volume_db"),
                        silence_pct=meta.get("silence_pct"),
                        clipping_pct=meta.get("clipping_pct"),
                        noise_floor_db=meta.get("noise_floor_db"),
                        waveform_peaks=list(meta.get("waveform_peaks") or []),
                        transcript=new_transcript,
                        has_transcript_field=rec.has_transcript_field,
                        speaker_id=new_speaker,
                        label=new_label,
                        has_label_field=rec.has_label_field,
                        error_reason=meta.get("error_reason"),
                        raw_record=row_meta,
                        quality_metrics=dict(meta.get("quality_metrics") or {}),
                    )
                )
            else:
                kept_records.append(
                    PreprocessedAudioRecord(
                        record_id=rec.record_id,
                        row_number=len(kept_records) + 1,
                        relative_path=new_rel_path,
                        source_url=new_source_url,
                        fetch_status=new_fetch_status,
                        filename=new_filename,
                        audio_exists=False,
                        is_readable=False,
                        is_corrupted=False,
                        transcript=new_transcript,
                        has_transcript_field=rec.has_transcript_field,
                        speaker_id=new_speaker,
                        label=new_label,
                        has_label_field=rec.has_label_field,
                        error_reason=new_error_reason,
                        raw_record=row_meta,
                    )
                )

            if dataset.metadata_filename and (dataset.dataset_mode == "multimodal" or str(dataset.source_type or "").startswith("url_")):
                cleaned_metadata_rows.append(row_meta)

        if dataset.metadata_filename and (dataset.dataset_mode == "multimodal" or str(dataset.source_type or "").startswith("url_")):
            cols = list(dataset.available_columns or (list(cleaned_metadata_rows[0].keys()) if cleaned_metadata_rows else []))
            meta_out_path = cleaned_audio_dir / dataset.metadata_filename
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
                    meta_out_path = cleaned_audio_dir / f"{Path(dataset.metadata_filename).stem}.csv"
                buf = io.StringIO(newline="")
                writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
                writer.writeheader()
                for row in cleaned_metadata_rows:
                    writer.writerow(row)
                meta_out_path.write_text(buf.getvalue(), encoding="utf-8")

        manifest_path = cleaned_audio_dir / "cleaned_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "dataset": dataset.filename,
                    "dataset_mode": dataset.dataset_mode,
                    "dataset_version": dataset_version,
                    "total_records": len(kept_records),
                    "removed_count": removed_count,
                    "replaced_count": replaced_count,
                    "transformed_count": transformed_count,
                    "changes_count": len(changes_summary),
                    "records": manifest_records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        if processing_failures:
            return (
                b"",
                len(kept_records),
                0,
                removed_count,
                replaced_count,
                transformed_count,
                changes_summary,
                {"processing_failures": processing_failures},
                processing_results_by_sugg,
            )

        if cleaned_dir_name:
            persistent_dir = resolve_safe_cleaned_audio_dir(cleaned_dir_name)
            if persistent_dir.exists():
                shutil.rmtree(persistent_dir, ignore_errors=True)
            shutil.copytree(cleaned_audio_dir, persistent_dir)

        eval_ds = PreprocessedAudioDataset(
            dataset_mode=dataset.dataset_mode,
            source_type=dataset.source_type,
            bundle_id=dataset.stored_bundle_id,
            extracted_dir=cleaned_audio_dir,
            records=kept_records,
            available_columns=list(dataset.available_columns or []),
            selected_audio_column=dataset.selected_audio_column,
            selected_transcript_column=dataset.selected_transcript_column,
            selected_speaker_column=dataset.selected_speaker_column,
            selected_label_column=dataset.selected_label_column,
            metadata_filename=dataset.metadata_filename,
            metadata_file_type=dataset.metadata_file_type,
        )
        if dataset.dataset_mode == "multimodal":
            eval_out = run_audio_multimodal_detection_pipeline(
                preprocessed=eval_ds,
                config=run_config,
                skip_correction_agent=True,
            )
        else:
            eval_out = run_audio_detection_pipeline(
                preprocessed=eval_ds,
                config=run_config,
                skip_correction_agent=True,
            )

        kept_pairs = _extract_keep_both_pairs(active_snaps)
        readable_after = sum(
            1 for r in kept_records if r.audio_exists and r.is_readable and not r.is_corrupted
        )
        after_eval = compute_audio_quality_scores(
            total_records=len(kept_records),
            readable_audio_files=readable_after,
            issues=eval_out.get("issues", []),
            dataset_mode=dataset.dataset_mode,
            stage="after_correction",
            dataset_version=dataset_version,
            policy_kept_pairs=kept_pairs,
            skipped_record_ids=skipped_record_ids,
            dismissed_issue_keys=dismissed_issue_keys,
            export_filename=export_filename,
            removed_count=removed_count,
            replaced_count=replaced_count,
            transformed_count=transformed_count,
        )

        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(cleaned_audio_dir.rglob("*")):
                if file_path.is_file():
                    rel = file_path.relative_to(cleaned_audio_dir).as_posix()
                    zf.write(file_path, arcname=rel)

        total_audio_after = sum(1 for r in kept_records if r.audio_exists)
        if cleaned_dir_name:
            after_eval["cleaned_dir_name"] = cleaned_dir_name
        return (
            zip_buf.getvalue(),
            len(kept_records),
            total_audio_after,
            removed_count,
            replaced_count,
            transformed_count,
            changes_summary,
            after_eval,
            processing_results_by_sugg,
        )


def apply_approved_audio_corrections(
    run_id: int,
    current_user: User,
    db: Session,
) -> Tuple[AudioCleanedExport, List[AudioCorrectionSuggestion], Dict[str, Any]]:
    """Apply ONLY approved Audio/Multimodal corrections onto a separate cleaned directory + ZIP export."""
    session_factory = make_audio_session_factory(db)
    user_id = current_user.id

    approved = (
        db.query(AudioCorrectionSuggestion)
        .filter(
            AudioCorrectionSuggestion.audio_analysis_run_id == run_id,
            AudioCorrectionSuggestion.status == "approved",
        )
        .order_by(AudioCorrectionSuggestion.id.asc())
        .all()
    )
    if not approved:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No approved corrections ready to apply. Approve one or more suggestions first.",
        )

    run = db.query(AudioAnalysisRun).filter(AudioAnalysisRun.id == run_id, AudioAnalysisRun.user_id == user_id).first()
    dataset = db.query(AudioDataset).filter(AudioDataset.id == run.audio_dataset_id).first() if run else None
    if not run or not dataset:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio analysis run or dataset not found.")

    db_records = (
        db.query(AudioRecord)
        .filter(AudioRecord.audio_dataset_id == dataset.id)
        .order_by(AudioRecord.row_number.asc(), AudioRecord.id.asc())
        .all()
    )
    already_applied = (
        db.query(AudioCorrectionSuggestion)
        .filter(
            AudioCorrectionSuggestion.audio_analysis_run_id == run_id,
            AudioCorrectionSuggestion.status == "applied",
        )
        .order_by(AudioCorrectionSuggestion.id.asc())
        .all()
    )
    existing_export_count = (
        db.query(AudioCleanedExport)
        .filter(AudioCleanedExport.audio_analysis_run_id == run_id)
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
    clean_display_name = f"cleaned_audio_v{version_num}_{stem}.zip"[:255]
    cleaned_dir_name = f"aud_run_{run_id}_v{version_num}"

    (
        zip_bytes,
        total_records_after,
        total_audio_after,
        removed_count,
        replaced_count,
        transformed_count,
        changes_summary,
        after_eval,
        processing_results_by_sugg,
    ) = _materialize_and_evaluate_cleaned_audio_zip(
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
                    fail_db.query(AudioCorrectionSuggestion)
                    .filter(
                        AudioCorrectionSuggestion.id == fail["suggestion_id"],
                        AudioCorrectionSuggestion.audio_analysis_run_id == run_id,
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
                        AudioCorrectionDecision(
                            suggestion_id=fsugg.id,
                            audio_analysis_run_id=run_id,
                            user_id=user_id,
                            decision="processing_failed",
                            before_value=fsugg.original_value or fsugg.audio_path,
                            after_value="failed",
                            notes=fail["error"],
                        )
                    )
            fail_db.commit()
        finally:
            fail_db.close()
        err_msg = "; ".join(f["error"] for f in failures[:3])
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Audio enhancement processing failed (statuses kept non-applied): {err_msg}",
        )

    stored_cleaned_name, _ = save_cleaned_file(zip_bytes, "zip")

    write_db = session_factory()
    try:
        db_run = write_db.query(AudioAnalysisRun).filter(AudioAnalysisRun.id == run_id).first()
        if not db_run:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio analysis run not found.")

        fresh_approved = (
            write_db.query(AudioCorrectionSuggestion)
            .filter(
                AudioCorrectionSuggestion.id.in_(approved_ids),
                AudioCorrectionSuggestion.audio_analysis_run_id == run_id,
                AudioCorrectionSuggestion.status == "approved",
            )
            .order_by(AudioCorrectionSuggestion.id.asc())
            .all()
        )
        if len(fresh_approved) != len(approved_ids):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="One or more corrections were already applied or modified.",
            )

        export_record = AudioCleanedExport(
            audio_analysis_run_id=run_id,
            audio_dataset_id=dataset_snapshot.id,
            user_id=user_id,
            filename=clean_display_name,
            stored_filename=stored_cleaned_name,
            file_type="zip",
            file_size=len(zip_bytes),
            total_records=total_records_after,
            total_audio_files=total_audio_after,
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
            sugg.status = "applied"
            sugg.applied_at = now
            proc_res = processing_results_by_sugg.get(sugg.id)
            if proc_res is not None:
                ev = dict(sugg.evidence or {})
                ev["processing_result"] = proc_res
                sugg.evidence = ev
            write_db.add(
                AudioCorrectionDecision(
                    suggestion_id=sugg.id,
                    audio_analysis_run_id=run_id,
                    user_id=user_id,
                    decision="applied",
                    before_value=sugg.original_value or sugg.audio_path,
                    after_value=sugg.replacement_filename or sugg.edited_value or sugg.suggested_value or sugg.recommended_action,
                    notes=f"Applied in export '{clean_display_name}'",
                )
            )

        quality_eval = dict(summary_report.get("quality_evaluation") or {})
        before_eval = quality_eval.get("before")
        after_eval["export_id"] = export_record.id
        comparison_eval = build_audio_quality_comparison(before_eval, after_eval)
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
                "transformed_count": transformed_count,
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
        raise
    finally:
        write_db.close()


def undo_audio_corrections(
    run_id: int,
    current_user: User,
    db: Session,
    export_id: Optional[int] = None,
    suggestion_id: Optional[int] = None,
    target_status: str = "pending",
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    session_factory = make_audio_session_factory(db)
    user_id = current_user.id

    run = db.query(AudioAnalysisRun).filter(AudioAnalysisRun.id == run_id, AudioAnalysisRun.user_id == user_id).first()
    dataset = db.query(AudioDataset).filter(AudioDataset.id == run.audio_dataset_id).first() if run else None
    if not run or not dataset:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio analysis run not found.")

    target_export: Optional[AudioCleanedExport] = None
    target_ids: List[int] = []

    if suggestion_id is not None:
        sugg = (
            db.query(AudioCorrectionSuggestion)
            .filter(
                AudioCorrectionSuggestion.id == suggestion_id,
                AudioCorrectionSuggestion.audio_analysis_run_id == run_id,
                AudioCorrectionSuggestion.status == "applied",
            )
            .first()
        )
        if not sugg:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Applied audio suggestion not found to undo.")
        target_ids = [sugg.id]
    else:
        q = db.query(AudioCleanedExport).filter(
            AudioCleanedExport.audio_analysis_run_id == run_id,
            AudioCleanedExport.is_reverted.is_(False),
        )
        if export_id is not None:
            q = q.filter(AudioCleanedExport.id == export_id)
        target_export = q.order_by(desc(AudioCleanedExport.created_at), desc(AudioCleanedExport.id)).first()
        if not target_export:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No active audio correction batch found to undo.")
        target_ids = [int(sid) for sid in (target_export.applied_suggestion_ids or [])]

    all_applied = (
        db.query(AudioCorrectionSuggestion)
        .filter(
            AudioCorrectionSuggestion.audio_analysis_run_id == run_id,
            AudioCorrectionSuggestion.status == "applied",
        )
        .order_by(AudioCorrectionSuggestion.id.asc())
        .all()
    )
    remaining_snaps = [_suggestion_snapshot(s) for s in all_applied if s.id not in set(target_ids)]
    db_records = (
        db.query(AudioRecord)
        .filter(AudioRecord.audio_dataset_id == dataset.id)
        .order_by(AudioRecord.row_number.asc(), AudioRecord.id.asc())
        .all()
    )
    existing_export_count = db.query(AudioCleanedExport).filter(AudioCleanedExport.audio_analysis_run_id == run_id).count()
    target_export_id = target_export.id if target_export else None
    run_config = dict(run.config or {})
    summary_report = dict(run.summary_report or {})
    dataset_snap = dataset
    db.expunge(dataset_snap)
    for r in db_records:
        db.expunge(r)
    db.rollback()

    new_stored_cleaned: Optional[str] = None
    rebuilt_dir_name: Optional[str] = None
    rebuilt_tuple: Optional[
        Tuple[bytes, int, int, int, int, int, List[Dict[str, Any]], Dict[str, Any], Dict[int, Dict[str, Any]]]
    ] = None
    rebuilt_name: Optional[str] = None
    if remaining_snaps:
        rebuilt_name = f"cleaned_audio_v{existing_export_count + 1}_{Path(dataset_snap.filename).stem}.zip"[:255]
        rebuilt_dir_name = f"aud_run_{run_id}_v{existing_export_count + 1}"
        rebuilt_tuple = _materialize_and_evaluate_cleaned_audio_zip(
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
        db_run = write_db.query(AudioAnalysisRun).filter(AudioAnalysisRun.id == run_id).first()
        if not db_run:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio analysis run not found.")

        reverted_rows = (
            write_db.query(AudioCorrectionSuggestion)
            .filter(
                AudioCorrectionSuggestion.audio_analysis_run_id == run_id,
                AudioCorrectionSuggestion.id.in_(target_ids),
                AudioCorrectionSuggestion.status == "applied",
            )
            .all()
        )
        now = datetime.now(timezone.utc)
        for s in reverted_rows:
            s.status = target_status
            s.applied_at = None
            ev = dict(s.evidence or {})
            ev.pop("processing_result", None)
            s.evidence = ev
            write_db.add(
                AudioCorrectionDecision(
                    suggestion_id=s.id,
                    audio_analysis_run_id=run_id,
                    user_id=user_id,
                    decision="reverted",
                    before_value=s.replacement_filename or s.edited_value or s.suggested_value,
                    after_value=s.original_value or s.audio_path,
                    notes=notes or f"Reverted to {target_status}",
                )
            )

        active_exports = (
            write_db.query(AudioCleanedExport)
            .filter(AudioCleanedExport.audio_analysis_run_id == run_id, AudioCleanedExport.is_reverted.is_(False))
            .all()
        )
        target_set = set(target_ids)
        for exp in active_exports:
            exp_ids = set(exp.applied_suggestion_ids or [])
            if (target_export_id and exp.id == target_export_id) or bool(exp_ids & target_set):
                exp.is_reverted = True

        new_export_obj: Optional[AudioCleanedExport] = None
        quality_eval = dict(summary_report.get("quality_evaluation") or {})
        before_eval = quality_eval.get("before")
        exports_eval_map = dict(quality_eval.get("exports") or {})

        if remaining_snaps and new_stored_cleaned and rebuilt_tuple is not None:
            zip_bytes, tot_rec, tot_aud, rem_c, rep_c, _trn_c, chg_sum, rebuilt_after, _rebuilt_proc = rebuilt_tuple
            new_export_obj = AudioCleanedExport(
                audio_analysis_run_id=run_id,
                audio_dataset_id=dataset_snap.id,
                user_id=user_id,
                filename=rebuilt_name or "cleaned_audio.zip",
                stored_filename=new_stored_cleaned,
                file_type="zip",
                file_size=len(zip_bytes),
                total_records=tot_rec,
                total_audio_files=tot_aud,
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
            rebuilt_cmp = build_audio_quality_comparison(before_eval, rebuilt_after)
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
            delete_cleaned_audio_dir(rebuilt_dir_name)
        raise
    finally:
        write_db.close()
