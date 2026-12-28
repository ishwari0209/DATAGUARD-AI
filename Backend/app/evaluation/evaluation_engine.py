from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from fastapi import BackgroundTasks, HTTPException, status
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.agents.rule_suggestion_engine import compile_approved_validation_rules
from app.agents.supervisor_agent import initial_agent_states
from app.evaluation.adapters import (
    AdapterExecutionResult,
    build_evaluation_progress_state,
    get_evaluation_adapter,
    initial_evaluation_stages,
    load_unified_items_from_artifact,
    normalize_agent_states_map,
    select_evaluation_pipeline,
)
from app.evaluation.completed_run_evaluator import load_completed_run_artifacts
from app.evaluation.benchmark_manager import (
    align_tabular_records,
    build_row_alignment,
    derive_annotations_for_benchmark,
    inspect_benchmark_bytes,
    parse_annotations_payload,
    summarize_annotations,
    validate_benchmark_compatibility,
)
from app.evaluation.correction_metrics import (
    _extract_dropped_orig_indices,
    evaluate_corrections,
    evaluate_unified_corrections,
)
from app.evaluation.detection_metrics import evaluate_detection, evaluate_unified_detection
from app.evaluation.efficiency_metrics import build_efficiency_result
from app.evaluation.model_evaluation import evaluate_downstream_ml
from app.evaluation.preservation_metrics import evaluate_preservation, evaluate_unified_preservation
from app.models.analysis import (
    AgentFinding,
    AnalysisRun,
    CleanedDatasetExport,
    CorrectionSuggestion,
    DataQualityScore,
    DatasetValidationRule,
)
from app.models.audio_dataset import AudioDataset
from app.models.conversation_dataset import ConversationDataset
from app.models.dataset import Dataset
from app.models.evaluation import EvaluationBenchmark, EvaluationRun
from app.models.image_dataset import ImageDataset
from app.models.text_dataset import TextDataset
from app.models.user import User
from app.services.analysis_service import (
    _apply_suggestions_core,
    _make_session_factory,
    _merge_validation_rules,
    read_full_dataset_from_disk,
)
from app.services.file_service import (
    delete_evaluation_file,
    delete_stored_file,
    resolve_safe_audio_bundle_dir,
    resolve_safe_cleaned_path,
    resolve_safe_conversation_path,
    resolve_safe_evaluation_path,
    resolve_safe_file_path,
    resolve_safe_image_bundle_dir,
    resolve_safe_text_path,
    save_evaluation_file,
    save_validated_file,
)

logger = logging.getLogger(__name__)
_EVAL_PROGRESS_LOCK = threading.Lock()


def create_benchmark_from_upload(
    name: str,
    description: Optional[str],
    corrupted_filename: Optional[str],
    corrupted_bytes: bytes,
    clean_filename: Optional[str],
    clean_bytes: Optional[bytes],
    annotations_json: Optional[str],
    max_bytes: int,
    max_mb: int,
    current_user: User,
    db: Session,
    dataset_type_hint: Optional[str] = None,
    cleaned_filename: Optional[str] = None,
    cleaned_bytes: Optional[bytes] = None,
) -> EvaluationBenchmark:
    """
    Validate, classify, check compatibility, and store an immutable benchmark dataset across
    all 6 DataGuard AI dataset types (Tabular, Text, Conversational, Image, Audio, Multimodal),
    clearly distinguishing `explicit_verified` vs `auto_derived` ground truth, and optionally
    persisting an explicit AI-Cleaned Output artifact for three-artifact evaluation.
    """
    user_id = current_user.id
    # Release DB read transaction before heavy file validation/classification
    db.rollback()

    corr_info = inspect_benchmark_bytes(
        raw_filename=corrupted_filename,
        content=corrupted_bytes,
        max_bytes=max_bytes,
        max_mb=max_mb,
        dataset_type_hint=dataset_type_hint,
    )

    clean_info: Optional[Dict[str, Any]] = None
    if clean_bytes is not None and len(clean_bytes) > 0:
        clean_info = inspect_benchmark_bytes(
            raw_filename=clean_filename,
            content=clean_bytes,
            max_bytes=max_bytes,
            max_mb=max_mb,
            dataset_type_hint=dataset_type_hint,
        )

    cleaned_info: Optional[Dict[str, Any]] = None
    if cleaned_bytes is not None and len(cleaned_bytes) > 0:
        cleaned_info = inspect_benchmark_bytes(
            raw_filename=cleaned_filename,
            content=cleaned_bytes,
            max_bytes=max_bytes,
            max_mb=max_mb,
            dataset_type_hint=dataset_type_hint,
        )

    explicit_annotations: List[Dict[str, Any]] = []
    if annotations_json and annotations_json.strip():
        try:
            explicit_annotations = parse_annotations_payload(
                annotations_json, default_source="explicit_verified"
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid ground-truth annotations JSON: {exc}",
            ) from exc

    # Validate clean/corrupted/cleaned compatibility & annotation references before persisting files
    validation_report = validate_benchmark_compatibility(
        corr_info=corr_info,
        clean_info=clean_info,
        cleaned_info=cleaned_info,
        annotations=explicit_annotations,
    )

    if explicit_annotations:
        annotations = list(explicit_annotations)
        annotation_source = "explicit_verified"
    elif clean_info is not None:
        annotations = derive_annotations_for_benchmark(
            clean_info=clean_info,
            corr_info=corr_info,
        )
        annotation_source = "auto_derived" if annotations else "none"
    else:
        annotations = []
        annotation_source = "none"

    corr_eval_stored, _corr_eval_path = save_evaluation_file(
        corrupted_bytes, corr_info["file_type"], prefix="corrupted"
    )
    corr_ds_stored: Optional[str] = None
    if corr_info["dataset_type"] == "tabular" and corr_info["file_type"] in {"csv", "xlsx", "xls"}:
        # Preserve native tabular Dataset registration for tabular compatibility
        corr_ds_stored, corr_ds_rel = save_validated_file(corrupted_bytes, corr_info["file_type"])
    else:
        corr_ds_rel = None

    clean_eval_stored: Optional[str] = None
    if clean_info is not None and clean_bytes is not None:
        clean_eval_stored, _clean_eval_path = save_evaluation_file(
            clean_bytes, clean_info["file_type"], prefix="clean"
        )

    cleaned_eval_stored: Optional[str] = None
    if cleaned_info is not None and cleaned_bytes is not None:
        cleaned_eval_stored, _cleaned_eval_path = save_evaluation_file(
            cleaned_bytes, cleaned_info["file_type"], prefix="cleaned"
        )

    try:
        has_gt = bool(annotations)
        ann_summary = summarize_annotations(annotations, annotation_source=annotation_source)

        ds_id: Optional[int] = None
        if corr_ds_stored is not None and corr_ds_rel is not None:
            ds_record = Dataset(
                user_id=user_id,
                filename=corr_info["display_filename"],
                stored_filename=corr_ds_stored,
                file_path=corr_ds_rel,
                file_type=corr_info["file_type"],
                file_size=corr_info["file_size"],
                total_rows=corr_info["total_rows"],
                total_columns=corr_info["total_columns"],
                upload_status="validated",
            )
            db.add(ds_record)
            db.flush()
            ds_id = ds_record.id

        bench = EvaluationBenchmark(
            user_id=user_id,
            name=(name or corr_info["display_filename"]).strip()[:255],
            description=description,
            clean_filename=clean_info["display_filename"] if clean_info else None,
            clean_stored_filename=clean_eval_stored,
            clean_file_type=clean_info["file_type"] if clean_info else None,
            cleaned_filename=cleaned_info["display_filename"] if cleaned_info else None,
            cleaned_stored_filename=cleaned_eval_stored,
            cleaned_file_type=cleaned_info["file_type"] if cleaned_info else None,
            corrupted_dataset_id=ds_id,
            corrupted_filename=corr_info["display_filename"],
            corrupted_stored_filename=corr_eval_stored,
            corrupted_file_type=corr_info["file_type"],
            total_rows=corr_info["total_rows"],
            total_columns=corr_info["total_columns"],
            dataset_type=corr_info["dataset_type"],
            detected_modalities=corr_info["detected_modalities"],
            annotation_source=annotation_source,
            has_ground_truth=has_gt,
            ground_truth_annotations=annotations,
            annotation_summary=ann_summary,
            validation_report=validation_report,
        )
        db.add(bench)
        db.commit()
        db.refresh(bench)
        return bench
    except Exception:
        db.rollback()
        delete_evaluation_file(corr_eval_stored)
        if corr_ds_stored:
            delete_stored_file(corr_ds_stored)
        if clean_eval_stored:
            delete_evaluation_file(clean_eval_stored)
        if cleaned_eval_stored:
            delete_evaluation_file(cleaned_eval_stored)
        raise


def _read_bundle_raw_files(bundle_dir: Path, preferred_filename: str) -> List[Tuple[str, bytes]]:
    raw_dir = bundle_dir / "raw"
    files: List[Tuple[str, bytes]] = []
    if raw_dir.is_dir():
        for p in sorted(raw_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(raw_dir).as_posix()
                files.append((rel, p.read_bytes()))
    if not files:
        extracted_dir = bundle_dir / "extracted"
        if extracted_dir.is_dir():
            for p in sorted(extracted_dir.rglob("*")):
                if p.is_file():
                    rel = p.relative_to(extracted_dir).as_posix()
                    files.append((rel, p.read_bytes()))
    if not files:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Raw uploaded bundle files for '{preferred_filename}' could not be located on disk.",
        )
    return files


def _resolve_evaluation_source(
    *,
    user_id: int,
    db: Session,
    benchmark_id: Optional[int],
    dataset_id: Optional[int],
    source_dataset_type: Optional[str],
    analysis_run_id: Optional[int],
    cleaned_export_id: Optional[int],
    modality_config: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    bench: Optional[EvaluationBenchmark] = None
    dataset: Optional[Dataset] = None
    existing_run: Optional[AnalysisRun] = None
    existing_export: Optional[CleanedDatasetExport] = None

    resolved_hint_type: Optional[str] = source_dataset_type.strip().lower() if source_dataset_type else None
    source_dataset_id_val: Optional[int] = None
    source_dataset_type_val: Optional[str] = None
    detected_modalities_hint: List[str] = []
    modality_cfg = dict(modality_config or {})

    raw_files: Optional[List[Tuple[str, bytes]]] = None
    source_path: Optional[Path] = None
    source_file_type: str = "csv"
    display_name: str = "Dataset"
    raw_bytes_for_cls: Optional[bytes] = None

    if benchmark_id is not None:
        bench = (
            db.query(EvaluationBenchmark)
            .filter(EvaluationBenchmark.id == benchmark_id, EvaluationBenchmark.user_id == user_id)
            .first()
        )
        if bench is None:
            raise HTTPException(status_code=404, detail="Benchmark not found.")
        display_name = bench.name or bench.corrupted_filename
        resolved_hint_type = resolved_hint_type or (bench.dataset_type or "tabular")
        detected_modalities_hint = list(bench.detected_modalities or [])
        source_path = resolve_safe_evaluation_path(bench.corrupted_stored_filename)
        source_file_type = bench.corrupted_file_type
        if source_path.is_file():
            raw_bytes_for_cls = source_path.read_bytes()
        if bench.corrupted_dataset_id:
            dataset = (
                db.query(Dataset)
                .filter(Dataset.id == bench.corrupted_dataset_id, Dataset.user_id == user_id)
                .first()
            )
            if dataset:
                source_dataset_id_val = dataset.id
                source_dataset_type_val = "tabular"
        elif dataset_id is not None and (resolved_hint_type or "tabular") == "tabular":
            # Allow loading approved DatasetValidationRules when caller pairs a tabular dataset_id with a benchmark
            dataset = (
                db.query(Dataset)
                .filter(Dataset.id == dataset_id, Dataset.user_id == user_id)
                .first()
            )
    elif analysis_run_id is not None:
        existing_run = (
            db.query(AnalysisRun)
            .filter(AnalysisRun.id == analysis_run_id, AnalysisRun.user_id == user_id)
            .first()
        )
        if existing_run is None:
            raise HTTPException(status_code=404, detail="Analysis run not found.")
        dataset = (
            db.query(Dataset)
            .filter(Dataset.id == existing_run.dataset_id, Dataset.user_id == user_id)
            .first()
        )
        if dataset is None:
            raise HTTPException(status_code=404, detail="Target tabular dataset not found.")
        display_name = dataset.filename
        resolved_hint_type = "tabular"
        source_dataset_id_val = dataset.id
        source_dataset_type_val = "tabular"
        source_path = resolve_safe_file_path(dataset.stored_filename)
        source_file_type = dataset.file_type
        raw_bytes_for_cls = source_path.read_bytes() if source_path.is_file() else None
    elif dataset_id is not None:
        eff_src_type = resolved_hint_type or "tabular"
        if eff_src_type == "tabular":
            dataset = (
                db.query(Dataset)
                .filter(Dataset.id == dataset_id, Dataset.user_id == user_id)
                .first()
            )
            if dataset is None:
                raise HTTPException(status_code=404, detail="Dataset not found.")
            display_name = dataset.filename
            source_dataset_id_val = dataset.id
            source_dataset_type_val = "tabular"
            source_path = resolve_safe_file_path(dataset.stored_filename)
            source_file_type = dataset.file_type
            raw_bytes_for_cls = source_path.read_bytes() if source_path.is_file() else None
        elif eff_src_type == "text":
            tds = db.query(TextDataset).filter(TextDataset.id == dataset_id, TextDataset.user_id == user_id).first()
            if tds is None:
                raise HTTPException(status_code=404, detail="Text dataset not found.")
            display_name = tds.filename
            source_dataset_id_val = tds.id
            source_dataset_type_val = "text"
            source_path = resolve_safe_text_path(tds.stored_filename)
            source_file_type = tds.file_type
            raw_bytes_for_cls = source_path.read_bytes() if source_path.is_file() else None
            modality_cfg.setdefault("text_column", tds.selected_text_column)
            modality_cfg.setdefault("label_column", tds.selected_label_column)
        elif eff_src_type == "conversational":
            cds = (
                db.query(ConversationDataset)
                .filter(ConversationDataset.id == dataset_id, ConversationDataset.user_id == user_id)
                .first()
            )
            if cds is None:
                raise HTTPException(status_code=404, detail="Conversational dataset not found.")
            display_name = cds.filename
            source_dataset_id_val = cds.id
            source_dataset_type_val = "conversational"
            source_path = resolve_safe_conversation_path(cds.stored_filename)
            source_file_type = cds.file_type
            raw_bytes_for_cls = source_path.read_bytes() if source_path.is_file() else None
            modality_cfg.setdefault("conversation_column", cds.selected_conversation_column)
            modality_cfg.setdefault("turn_column", cds.selected_turn_column)
            modality_cfg.setdefault("speaker_column", cds.selected_speaker_column)
            modality_cfg.setdefault("message_column", cds.selected_message_column)
            modality_cfg.setdefault("timestamp_column", cds.selected_timestamp_column)
        elif eff_src_type in {"image", "multimodal"}:
            ids = db.query(ImageDataset).filter(ImageDataset.id == dataset_id, ImageDataset.user_id == user_id).first()
            if ids is None and eff_src_type == "multimodal":
                # Also check Audio-Multimodal datasets
                ads = db.query(AudioDataset).filter(AudioDataset.id == dataset_id, AudioDataset.user_id == user_id).first()
                if ads is not None:
                    bdir = resolve_safe_audio_bundle_dir(ads.stored_bundle_id)
                    raw_files = _read_bundle_raw_files(bdir, ads.filename)
                    display_name = ads.filename
                    source_dataset_id_val = ads.id
                    source_dataset_type_val = "audio"
                    source_file_type = ads.file_type
                    source_path = Path(raw_files[0][0])
                    raw_bytes_for_cls = raw_files[0][1]
                    detected_modalities_hint = ["audio", "text"] if ads.selected_transcript_column else ["audio", "tabular"]
                    modality_cfg.setdefault("audio_column", ads.selected_audio_column)
                    modality_cfg.setdefault("text_column", ads.selected_transcript_column)
                    modality_cfg.setdefault("speaker_column", ads.selected_speaker_column)
                    modality_cfg.setdefault("label_column", ads.selected_label_column)
                else:
                    raise HTTPException(status_code=404, detail="Multimodal dataset not found.")
            elif ids is None:
                raise HTTPException(status_code=404, detail="Image dataset not found.")
            else:
                bdir = resolve_safe_image_bundle_dir(ids.stored_bundle_id)
                raw_files = _read_bundle_raw_files(bdir, ids.filename)
                display_name = ids.filename
                source_dataset_id_val = ids.id
                source_dataset_type_val = "image"
                source_file_type = ids.file_type
                source_path = Path(raw_files[0][0])
                raw_bytes_for_cls = raw_files[0][1]
                detected_modalities_hint = ["image", "text"] if ids.dataset_mode == "multimodal" else ["image"]
                modality_cfg.setdefault("image_column", ids.selected_image_column)
                modality_cfg.setdefault("text_column", ids.selected_text_column)
                modality_cfg.setdefault("label_column", ids.selected_label_column)
        elif eff_src_type == "audio":
            ads = db.query(AudioDataset).filter(AudioDataset.id == dataset_id, AudioDataset.user_id == user_id).first()
            if ads is None:
                raise HTTPException(status_code=404, detail="Audio dataset not found.")
            bdir = resolve_safe_audio_bundle_dir(ads.stored_bundle_id)
            raw_files = _read_bundle_raw_files(bdir, ads.filename)
            display_name = ads.filename
            source_dataset_id_val = ads.id
            source_dataset_type_val = "audio"
            source_file_type = ads.file_type
            source_path = Path(raw_files[0][0])
            raw_bytes_for_cls = raw_files[0][1]
            modality_cfg.setdefault("audio_column", ads.selected_audio_column)
            modality_cfg.setdefault("text_column", ads.selected_transcript_column)
            modality_cfg.setdefault("speaker_column", ads.selected_speaker_column)
            modality_cfg.setdefault("label_column", ads.selected_label_column)
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported source_dataset_type '{source_dataset_type}'.")
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide benchmark_id, dataset_id, or analysis_run_id to run evaluation.",
        )

    if cleaned_export_id is not None:
        existing_export = (
            db.query(CleanedDatasetExport)
            .filter(
                CleanedDatasetExport.id == cleaned_export_id,
                CleanedDatasetExport.user_id == user_id,
            )
            .first()
        )
        if existing_export is None:
            raise HTTPException(status_code=404, detail="Cleaned dataset export not found.")

    if source_path is None:
        raise HTTPException(status_code=404, detail="Target dataset file not found.")

    # Historical efficiency points for dataset size comparison
    prev_evals = (
        db.query(EvaluationRun)
        .filter(EvaluationRun.user_id == user_id, EvaluationRun.status == "completed")
        .order_by(desc(EvaluationRun.created_at))
        .limit(12)
        .all()
    )
    historical_points = [
        {
            "evaluation_id": e.id,
            "dataset_name": e.dataset_name,
            "dataset_rows": e.dataset_rows,
            "dataset_columns": e.dataset_columns,
            "total_processing_time_ms": (e.efficiency_metrics or {}).get("total_processing_time_ms", 0.0),
            "errors_detected": (e.efficiency_metrics or {}).get("errors_detected", 0),
        }
        for e in prev_evals
    ]

    rule_dataset_ids: List[int] = []
    if dataset is not None:
        rule_dataset_ids.append(dataset.id)
    if (
        dataset_id is not None
        and (resolved_hint_type or "tabular") == "tabular"
        and dataset_id not in rule_dataset_ids
    ):
        extra_ds = (
            db.query(Dataset)
            .filter(Dataset.id == dataset_id, Dataset.user_id == user_id)
            .first()
        )
        if extra_ds is not None:
            rule_dataset_ids.append(extra_ds.id)

    if rule_dataset_ids:
        approved_db_rules = (
            db.query(DatasetValidationRule)
            .filter(
                DatasetValidationRule.dataset_id.in_(rule_dataset_ids),
                DatasetValidationRule.status == "approved",
            )
            .order_by(DatasetValidationRule.id.asc())
            .all()
        )
        compiled_db_rules = compile_approved_validation_rules(approved_db_rules)
        if any(bool(compiled_db_rules.get(k)) for k in compiled_db_rules):
            modality_cfg["validation_rules"] = _merge_validation_rules(
                compiled_db_rules,
                modality_cfg.get("validation_rules"),
            )

    user_obj = db.query(User).filter(User.id == user_id).first()
    if user_obj is None:
        raise HTTPException(status_code=401, detail="Authenticated user not found.")

    return {
        "user_id": user_id,
        "bench_id": bench.id if bench else None,
        "bench_has_gt": bool(bench and bench.has_ground_truth and bench.ground_truth_annotations),
        "bench_annotations": list(bench.ground_truth_annotations or []) if bench else [],
        "bench_annotation_source": (bench.annotation_source or "none") if bench else "none",
        "dataset_id": dataset.id if dataset else None,
        "source_dataset_id": source_dataset_id_val,
        "source_dataset_type": source_dataset_type_val,
        "existing_run_id": existing_run.id if existing_run else None,
        "existing_export_stored": existing_export.stored_filename if existing_export else None,
        "existing_export_id": existing_export.id if existing_export else None,
        "existing_export_filename": existing_export.filename if existing_export else None,
        "display_name": display_name,
        "corrupted_filename": bench.corrupted_filename if bench is not None else (dataset.filename if dataset is not None else display_name),
        "resolved_hint_type": resolved_hint_type,
        "detected_modalities_hint": detected_modalities_hint,
        "source_path": source_path,
        "source_file_type": source_file_type,
        "raw_files": raw_files,
        "clean_ref_path": (
            resolve_safe_evaluation_path(bench.clean_stored_filename)
            if bench is not None and bench.clean_stored_filename
            else None
        ),
        "clean_ref_file_type": bench.clean_file_type if bench is not None else None,
        "clean_ref_filename": bench.clean_filename if bench is not None else None,
        "cleaned_output_path": (
            resolve_safe_evaluation_path(bench.cleaned_stored_filename)
            if bench is not None and bench.cleaned_stored_filename
            else None
        ),
        "cleaned_output_file_type": bench.cleaned_file_type if bench is not None else None,
        "cleaned_output_filename": bench.cleaned_filename if bench is not None else None,
        "raw_bytes_for_cls": raw_bytes_for_cls,
        "modality_config": modality_cfg,
        "historical_points": historical_points,
    }


def _execute_evaluation_core(
    *,
    eval_run_id: int,
    ctx: Dict[str, Any],
    session_factory: Any,
    auto_apply_mode: str,
    target_column: Optional[str],
    task_type: str,
    duplicate_columns: Optional[List[str]],
    composite_key_columns: Optional[List[str]],
    similarity_threshold: float,
) -> EvaluationRun:
    started_perf = time.perf_counter()
    stages = initial_evaluation_stages()
    current_stage_key = "benchmark_validation"
    agent_states: Dict[str, Any] = {}
    limitations: List[str] = []

    def _flush_progress(stage_key: str, stage_status: str, err: Optional[str] = None, extra_fields: Optional[Dict[str, Any]] = None) -> None:
        nonlocal current_stage_key
        current_stage_key = stage_key
        now_iso = datetime.now(timezone.utc).isoformat()
        entry = dict(stages.get(stage_key) or {})
        entry["status"] = stage_status
        if stage_status == "running" and not entry.get("started_at"):
            entry["started_at"] = now_iso
        if stage_status in {"completed", "failed"}:
            if not entry.get("started_at"):
                entry["started_at"] = now_iso
            entry["completed_at"] = now_iso
        if err:
            entry["error"] = err
        stages[stage_key] = entry
        prog = build_evaluation_progress_state(
            stages, current_stage_key=stage_key, started_perf=started_perf
        )
        with _EVAL_PROGRESS_LOCK:
            try:
                with session_factory() as pdb:
                    rec = pdb.query(EvaluationRun).filter(EvaluationRun.id == eval_run_id).first()
                    if rec:
                        rec.current_stage = stage_key
                        rec.progress_state = prog
                        rec.agent_states = dict(agent_states)
                        if extra_fields:
                            for fk, fv in extra_fields.items():
                                setattr(rec, fk, fv)
                        pdb.commit()
            except Exception:
                pass

    def _on_agent_progress(_stage: str, agent_updates: Dict[str, Any]) -> None:
        nonlocal agent_states
        norm_updates = normalize_agent_states_map(agent_updates)
        if not norm_updates:
            return
        agent_states.update(norm_updates)
        _flush_progress("agent_execution", "running")

    cleaned_out_path: Optional[Path] = ctx.get("cleaned_output_path")
    cleaned_out_type: Optional[str] = ctx.get("cleaned_output_file_type")
    has_explicit_cleaned_output = (
        cleaned_out_path is not None and ctx.get("existing_export_stored") is None
    )
    cleaned_output_source = "none"
    cleaned_output_filename: Optional[str] = None
    explicit_key_columns: Optional[List[str]] = (
        list(composite_key_columns)
        if composite_key_columns
        else (
            list((ctx.get("modality_config") or {}).get("record_key_columns"))
            if (ctx.get("modality_config") or {}).get("record_key_columns")
            else None
        )
    )

    try:
        # Stage 1: Benchmark Validation
        _flush_progress("benchmark_validation", "running")
        if ctx["raw_files"] is None and not ctx["source_path"].is_file():
            raise FileNotFoundError(f"Source file '{ctx['source_path'].name}' could not be read.")
        if has_explicit_cleaned_output:
            if not cleaned_out_path.is_file():
                raise FileNotFoundError(
                    f"AI-Cleaned Output file '{ctx.get('cleaned_output_filename') or cleaned_out_path.name}' could not be read."
                )
            if ctx["source_path"] is not None and ctx["source_path"].is_file():
                corr_raw = ctx["source_path"].read_bytes()
                cleaned_raw = cleaned_out_path.read_bytes()
                corr_val_info = inspect_benchmark_bytes(
                    raw_filename=ctx.get("corrupted_filename") or ctx["source_path"].name,
                    content=corr_raw,
                    max_bytes=max(len(corr_raw), 1),
                    max_mb=max(1, len(corr_raw) // (1024 * 1024) + 1),
                    dataset_type_hint=ctx.get("resolved_hint_type"),
                )
                cleaned_val_info = inspect_benchmark_bytes(
                    raw_filename=ctx.get("cleaned_output_filename") or cleaned_out_path.name,
                    content=cleaned_raw,
                    max_bytes=max(len(cleaned_raw), 1),
                    max_mb=max(1, len(cleaned_raw) // (1024 * 1024) + 1),
                    dataset_type_hint=ctx.get("resolved_hint_type"),
                )
                clean_val_info = None
                cref_val_p = ctx.get("clean_ref_path")
                if cref_val_p is not None and cref_val_p.is_file():
                    clean_raw = cref_val_p.read_bytes()
                    clean_val_info = inspect_benchmark_bytes(
                        raw_filename=ctx.get("clean_ref_filename") or cref_val_p.name,
                        content=clean_raw,
                        max_bytes=max(len(clean_raw), 1),
                        max_mb=max(1, len(clean_raw) // (1024 * 1024) + 1),
                        dataset_type_hint=ctx.get("resolved_hint_type"),
                    )
                validate_benchmark_compatibility(
                    corr_info=corr_val_info,
                    clean_info=clean_val_info,
                    cleaned_info=cleaned_val_info,
                    annotations=(
                        ctx.get("bench_annotations") or ()
                        if ctx.get("bench_annotation_source") == "explicit_verified"
                        else ()
                    ),
                )
                if (
                    corr_val_info.get("dataset_type") == "tabular"
                    and isinstance(corr_val_info.get("dataframe"), pd.DataFrame)
                    and isinstance(cleaned_val_info.get("dataframe"), pd.DataFrame)
                ):
                    align_tabular_records(
                        corr_val_info["dataframe"],
                        cleaned_val_info["dataframe"],
                        key_columns=explicit_key_columns,
                        annotations=ctx.get("bench_annotations") or (),
                        reference_df=(
                            clean_val_info.get("dataframe")
                            if isinstance(clean_val_info, dict)
                            else None
                        ),
                        require_key_when_unaligned=True,
                    )
        _flush_progress("benchmark_validation", "completed")

        # Stage 2: Dataset Classification
        _flush_progress("dataset_classification", "running")
        selection = select_evaluation_pipeline(
            raw_filename=ctx["display_name"],
            raw_bytes=ctx["raw_bytes_for_cls"],
            explicit_dataset_type=ctx["resolved_hint_type"],
            detected_modalities_hint=ctx["detected_modalities_hint"],
            modality_config=ctx["modality_config"],
        )
        agent_states = dict(selection.initial_agent_states)
        _flush_progress(
            "dataset_classification",
            "completed",
            extra_fields={
                "dataset_type": selection.dataset_type,
                "detected_modalities": selection.detected_modalities,
            },
        )

        # Stage 3: Pipeline Selection
        _flush_progress("pipeline_selection", "running")
        adapter = get_evaluation_adapter(selection.dataset_type)
        _flush_progress(
            "pipeline_selection",
            "completed",
            extra_fields={
                "pipeline_name": selection.pipeline_name,
                "pipeline_agents": selection.pipeline_agents,
            },
        )

        # Stage 4: Agent Execution (reusing actual modality supervisors)
        # Do not rerun or auto-apply cleaning transformations when an explicit AI-Cleaned Output is provided.
        effective_auto_apply = "none" if has_explicit_cleaned_output else auto_apply_mode
        _flush_progress("agent_execution", "running")
        exec_res: AdapterExecutionResult = adapter.execute(
            selection=selection,
            source_path=ctx["source_path"],
            source_file_type=ctx["source_file_type"],
            raw_files=ctx["raw_files"],
            clean_ref_path=ctx.get("clean_ref_path"),
            clean_ref_file_type=ctx.get("clean_ref_file_type"),
            auto_apply_mode=effective_auto_apply,
            duplicate_columns=duplicate_columns,
            composite_key_columns=composite_key_columns,
            similarity_threshold=similarity_threshold,
            modality_config=ctx["modality_config"],
            progress_callback=_on_agent_progress,
        )
        agent_states = dict(exec_res.agent_states)
        if exec_res.failed_agents:
            limitations.append(
                f"Failed agent(s) encountered during execution: {', '.join(exec_res.failed_agents)}."
            )
        _flush_progress("agent_execution", "completed")

        # Stage 5: Issue Consolidation (+ Tabular analysis/cleaned export lifecycle compatibility)
        _flush_progress("issue_consolidation", "running")
        has_ground_truth = ctx["bench_has_gt"]
        annotations = ctx["bench_annotations"]
        n_rows = exec_res.dataset_rows
        n_cols = exec_res.dataset_columns
        timings_ms = dict(exec_res.timings_ms)
        run_id_to_link: Optional[int] = ctx["existing_run_id"]
        cleaned_export_id_to_link: Optional[int] = ctx["existing_export_id"]
        persisted_suggestions: List[Any] = list(exec_res.correction_suggestions)
        cleaned_df: Optional[pd.DataFrame] = None
        corrupted_df: Optional[pd.DataFrame] = None

        if selection.dataset_type == "tabular" and exec_res.tabular_payload is not None:
            tpay = exec_res.tabular_payload
            corrupted_df = tpay["df"]
            missing_report = tpay["missing_report"]
            duplicate_report = tpay["duplicate_report"]
            anomaly_report = tpay["anomaly_report"]
            correction_out = tpay["correction_out"]
            combined_findings = tpay["combined_findings"]
            scored = tpay["scored"]
            dataset_id_val = ctx["dataset_id"]
            bench_id_val = ctx["bench_id"]
            user_id = ctx["user_id"]

            if run_id_to_link is None and dataset_id_val is not None:
                with session_factory() as write_db:
                    new_run = AnalysisRun(
                        dataset_id=dataset_id_val,
                        user_id=user_id,
                        status="completed",
                        current_stage="completed",
                        dataset_version="v1 (Original)",
                        run_mode="evaluation_benchmark" if bench_id_val else "initial_analysis",
                        agent_states={
                            k: {"status": "completed", "message": "Executed via Evaluation Engine", "summary": ""}
                            for k in initial_agent_states().keys()
                        },
                        summary_report={
                            "executive_summary": correction_out.get("executive_summary", ""),
                            "total_issues": len(combined_findings),
                        },
                        total_issues=len(combined_findings),
                        affected_rows=len(
                            set(missing_report.get("affected_rows", []))
                            | set(duplicate_report.get("affected_rows", []))
                            | set(anomaly_report.get("affected_rows", []))
                        ),
                        completed_at=datetime.now(timezone.utc),
                    )
                    write_db.add(new_run)
                    write_db.flush()

                    for item in combined_findings:
                        write_db.add(
                            AgentFinding(
                                analysis_run_id=new_run.id,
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

                    qs = scored.get("quality_score", {})
                    if qs:
                        write_db.add(
                            DataQualityScore(
                                analysis_run_id=new_run.id,
                                overall_score=float(qs["overall_score"]),
                                completeness_score=float(qs["completeness_score"]),
                                uniqueness_score=float(qs["uniqueness_score"]),
                                validity_score=float(qs["validity_score"]),
                                consistency_score=float(qs["consistency_score"]),
                                severity_breakdown=qs.get("severity_breakdown", {}),
                                formula_notes=qs.get("formula_notes", ""),
                            )
                        )

                    non_auto_actions = {
                        "manual_review",
                        "preserve_missing",
                        "keep_all",
                        "mark_not_duplicate",
                        "keep_both",
                        "skip",
                        "remove_record",
                    }
                    for sp in correction_out.get("suggestions", []):
                        ev_dict = sp.get("evidence") or {}
                        requires_review = bool(
                            sp.get("requires_manual_review") or ev_dict.get("requires_manual_review")
                        )
                        is_auto_eligible = (
                            not has_explicit_cleaned_output
                            and auto_apply_mode == "safe_auto"
                            and sp.get("action_type") not in non_auto_actions
                            and not requires_review
                        )
                        s_status = "approved" if is_auto_eligible else "pending"
                        write_db.add(
                            CorrectionSuggestion(
                                analysis_run_id=new_run.id,
                                dataset_id=dataset_id_val,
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
                                ai_generated=bool(sp.get("ai_generated", False)),
                                explanation_source=sp.get("explanation_source", "Python Rules"),
                                evidence=sp.get("evidence", {}),
                                status=s_status,
                            )
                        )
                    write_db.commit()
                    run_id_to_link = new_run.id

            if ctx["existing_export_stored"] is not None:
                cleaned_df = read_full_dataset_from_disk(
                    resolve_safe_cleaned_path(ctx["existing_export_stored"]),
                    ctx["source_file_type"],
                ).reset_index(drop=True)
                cleaned_output_source = "pipeline_export"
                cleaned_output_filename = (
                    ctx.get("existing_export_filename")
                    or f"cleaned_export_{cleaned_export_id_to_link}"
                )
            elif has_explicit_cleaned_output and cleaned_out_path is not None:
                cleaned_df = read_full_dataset_from_disk(
                    cleaned_out_path,
                    cleaned_out_type or ctx["source_file_type"],
                ).reset_index(drop=True)
                cleaned_output_source = "benchmark_upload"
                cleaned_output_filename = (
                    ctx.get("cleaned_output_filename") or cleaned_out_path.name
                )

            if run_id_to_link is not None:
                with session_factory() as run_db:
                    run_obj = run_db.query(AnalysisRun).filter(AnalysisRun.id == run_id_to_link).first()
                    ds_obj = run_db.query(Dataset).filter(Dataset.id == dataset_id_val).first() if dataset_id_val else None
                    usr_obj = run_db.query(User).filter(User.id == user_id).first()
                    all_suggs = (
                        run_db.query(CorrectionSuggestion)
                        .filter(CorrectionSuggestion.analysis_run_id == run_id_to_link)
                        .order_by(CorrectionSuggestion.id.asc())
                        .all()
                    )
                    if (
                        not has_explicit_cleaned_output
                        and cleaned_df is None
                        and auto_apply_mode in ("safe_auto", "approved")
                        and run_obj
                        and ds_obj
                        and usr_obj
                    ):
                        approved_suggs = [s for s in all_suggs if s.status == "approved"]
                        if approved_suggs:
                            t_apply = time.perf_counter()
                            export_rec, _ = _apply_suggestions_core(
                                run=run_obj,
                                dataset=ds_obj,
                                target_suggestions=approved_suggs,
                                current_user=usr_obj,
                                db=run_db,
                            )
                            timings_ms["correction_application"] = round((time.perf_counter() - t_apply) * 1000.0, 3)
                            cleaned_export_id_to_link = export_rec.id
                            cleaned_df = read_full_dataset_from_disk(
                                resolve_safe_cleaned_path(export_rec.stored_filename),
                                export_rec.file_type,
                            ).reset_index(drop=True)
                            cleaned_output_source = "auto_applied"
                            cleaned_output_filename = export_rec.filename
                        elif cleaned_export_id_to_link is None:
                            latest_exp = (
                                run_db.query(CleanedDatasetExport)
                                .filter(CleanedDatasetExport.analysis_run_id == run_id_to_link)
                                .order_by(desc(CleanedDatasetExport.id))
                                .first()
                            )
                            if latest_exp is not None:
                                cleaned_export_id_to_link = latest_exp.id
                                cleaned_df = read_full_dataset_from_disk(
                                    resolve_safe_cleaned_path(latest_exp.stored_filename),
                                    latest_exp.file_type,
                                ).reset_index(drop=True)
                                cleaned_output_source = "pipeline_export"
                                cleaned_output_filename = latest_exp.filename

                with session_factory() as snap_db:
                    rows = (
                        snap_db.query(CorrectionSuggestion)
                        .filter(CorrectionSuggestion.analysis_run_id == run_id_to_link)
                        .order_by(CorrectionSuggestion.id.asc())
                        .all()
                    )
                    persisted_suggestions = [
                        {
                            "id": s.id,
                            "agent_source": s.agent_source,
                            "issue_category": s.issue_category,
                            "target_column": s.target_column,
                            "row_number": s.row_number,
                            "action_type": s.action_type,
                            "original_value": s.original_value,
                            "proposed_value": s.proposed_value,
                            "status": s.status,
                            "evidence": dict(s.evidence or {}),
                        }
                        for s in rows
                    ]
        else:
            if has_explicit_cleaned_output and cleaned_out_path is not None:
                exec_res.cleaned_items = load_unified_items_from_artifact(
                    dataset_type=selection.dataset_type,
                    artifact_path=cleaned_out_path,
                    file_type=cleaned_out_type or ctx["source_file_type"],
                    sub_pipeline=selection.sub_pipeline,
                    selection=selection,
                    modality_config=ctx["modality_config"],
                )
                cleaned_output_source = "benchmark_upload"
                cleaned_output_filename = (
                    ctx.get("cleaned_output_filename") or cleaned_out_path.name
                )
            elif exec_res.cleaned_items is not None:
                cleaned_output_source = "auto_applied"
                cleaned_output_filename = f"Auto-applied ({effective_auto_apply})"
        _flush_progress("issue_consolidation", "completed")

        # Stage 6: Ground-Truth Comparison
        _flush_progress("ground_truth_comparison", "running")
        if selection.dataset_type == "tabular" and exec_res.tabular_payload is not None and corrupted_df is not None:
            tpay = exec_res.tabular_payload
            clean_ref_df: Optional[pd.DataFrame] = None
            cref_p = ctx.get("clean_ref_path")
            cref_t = ctx.get("clean_ref_file_type")
            if cref_p is not None and cref_p.is_file() and cref_t in {"csv", "xlsx", "xls"}:
                try:
                    clean_ref_df = read_full_dataset_from_disk(cref_p, cref_t).reset_index(drop=True)
                except Exception:
                    clean_ref_df = None
            detection_metrics = evaluate_detection(
                has_ground_truth=has_ground_truth,
                annotations=annotations,
                missing_report=tpay["missing_report"],
                duplicate_report=tpay["duplicate_report"],
                anomaly_report=tpay["anomaly_report"],
                annotation_source=ctx["bench_annotation_source"],
                invalid_report=tpay.get("invalid_report"),
                formatting_suggestions=tpay.get("correction_out", {}).get("suggestions"),
                formatting_findings=tpay.get("correction_out", {}).get("findings"),
                corrupted_df=corrupted_df,
                clean_ref_df=clean_ref_df,
                key_columns=explicit_key_columns,
            )
            correction_metrics = evaluate_corrections(
                has_ground_truth=has_ground_truth,
                annotations=annotations,
                suggestions=persisted_suggestions,
                corrupted_df=corrupted_df,
                cleaned_df=cleaned_df,
                clean_ref_df=clean_ref_df,
                explicit_cleaned_output=has_explicit_cleaned_output,
                key_columns=explicit_key_columns,
            )
            preservation_metrics = evaluate_preservation(
                original_df=corrupted_df,
                cleaned_df=cleaned_df,
                has_ground_truth=has_ground_truth,
                annotations=annotations,
                suggestions=persisted_suggestions,
                explicit_cleaned_output=has_explicit_cleaned_output,
                clean_ref_df=clean_ref_df,
                key_columns=explicit_key_columns,
            )
        else:
            detection_metrics = evaluate_unified_detection(
                dataset_type=selection.dataset_type,
                detected_modalities=selection.detected_modalities,
                has_ground_truth=has_ground_truth,
                annotations=annotations,
                detected_issues=exec_res.detected_issues,
                annotation_source=ctx["bench_annotation_source"],
            )
            correction_metrics = evaluate_unified_corrections(
                dataset_type=selection.dataset_type,
                has_ground_truth=has_ground_truth,
                annotations=annotations,
                suggestions=persisted_suggestions,
                corrupted_items=exec_res.corrupted_items,
                cleaned_items=exec_res.cleaned_items,
                clean_ref_items=exec_res.clean_ref_items,
                explicit_cleaned_output=has_explicit_cleaned_output,
            )
            preservation_metrics = evaluate_unified_preservation(
                dataset_type=selection.dataset_type,
                corrupted_items=exec_res.corrupted_items,
                cleaned_items=exec_res.cleaned_items,
                has_ground_truth=has_ground_truth,
                annotations=annotations,
                compare_fields=exec_res.compare_fields,
                composite_key_fields=explicit_key_columns,
            )

        for m in (detection_metrics, correction_metrics, preservation_metrics):
            if m.get("reason"):
                limitations.append(m["reason"])
        _flush_progress("ground_truth_comparison", "completed")

        # Stage 7: Metric Calculation (Efficiency + ML)
        _flush_progress("metric_calculation", "running")
        efficiency_metrics = build_efficiency_result(
            dataset_rows=n_rows,
            dataset_columns=n_cols,
            timings_ms=timings_ms,
            peak_memory_mb=exec_res.peak_memory_mb,
            errors_detected=len(exec_res.detected_issues),
            corrections_suggested=len(persisted_suggestions),
            corrections_applied=correction_metrics.get("total_applied_corrections", 0),
            measured_live=True,
            historical_points=ctx["historical_points"],
            process_memory_mb=exec_res.process_memory_mb,
            parallel_wall_time_ms=exec_res.parallel_wall_time_ms,
            dataset_size_bytes=exec_res.dataset_size_bytes,
            items_processed=exec_res.items_processed or n_rows,
            failed_agents=exec_res.failed_agents,
            execution_errors=exec_res.execution_errors,
        )

        if selection.dataset_type == "tabular" and corrupted_df is not None:
            if has_explicit_cleaned_output and cleaned_df is not None:
                row_align = build_row_alignment(
                    corrupted_df,
                    cleaned_df,
                    key_columns=explicit_key_columns,
                    annotations=annotations,
                    reference_df=clean_ref_df,
                )
                dropped_indices = {o_idx for o_idx, c_idx in row_align.items() if c_idx is None}
            else:
                dropped_indices = _extract_dropped_orig_indices(persisted_suggestions)
            model_metrics = evaluate_downstream_ml(
                original_df=corrupted_df,
                cleaned_df=cleaned_df,
                target_column=target_column,
                task_type=task_type,
                dropped_indices_0based=dropped_indices,
                dataset_type="tabular",
            )
        else:
            model_metrics = evaluate_downstream_ml(
                original_df=pd.DataFrame(),
                cleaned_df=None,
                target_column=target_column,
                task_type=task_type,
                dataset_type=selection.dataset_type,
            )
        if not model_metrics["available"] and model_metrics.get("reason"):
            limitations.append(f"ML Evaluation: {model_metrics['reason']}")
        _flush_progress("metric_calculation", "completed")

        # Stage 8: Report Generation & Persistence
        _flush_progress("report_generation", "running")
        unique_limitations = list(dict.fromkeys(limitations))

        # Mark report_generation completed right inside final progress snapshot
        now_iso = datetime.now(timezone.utc).isoformat()
        stages["report_generation"]["status"] = "completed"
        stages["report_generation"]["started_at"] = stages["report_generation"].get("started_at") or now_iso
        stages["report_generation"]["completed_at"] = now_iso
        final_prog = build_evaluation_progress_state(
            stages, current_stage_key="report_generation", started_perf=started_perf
        )

        with session_factory() as eval_db:
            eval_run = eval_db.query(EvaluationRun).filter(EvaluationRun.id == eval_run_id).first()
            if eval_run is None:
                raise RuntimeError("EvaluationRun record disappeared prior to final save.")

            eval_run.analysis_run_id = run_id_to_link
            eval_run.cleaned_export_id = cleaned_export_id_to_link
            eval_run.dataset_type = selection.dataset_type
            eval_run.detected_modalities = selection.detected_modalities
            eval_run.pipeline_name = selection.pipeline_name
            eval_run.pipeline_agents = selection.pipeline_agents
            eval_run.dataset_rows = n_rows
            eval_run.dataset_columns = n_cols
            eval_run.has_ground_truth = has_ground_truth
            eval_run.annotation_source = ctx["bench_annotation_source"]
            eval_run.status = "completed"
            eval_run.current_stage = "report_generation"
            eval_run.error_message = None
            eval_run.detection_metrics = detection_metrics
            eval_run.correction_metrics = correction_metrics
            eval_run.preservation_metrics = preservation_metrics
            eval_run.efficiency_metrics = efficiency_metrics
            eval_run.model_performance_metrics = model_metrics
            eval_run.modality_metrics = {
                "issue_counts_by_modality": exec_res.modality_breakdown,
                "detection_by_modality": detection_metrics.get("by_modality") or {},
                "partial_ground_truth": bool(detection_metrics.get("partial_ground_truth", False)),
                "inapplicable_issue_types": list(detection_metrics.get("inapplicable_issue_types") or []),
                "summary_report": exec_res.summary_report,
                "artifacts": {
                    "corrupted_input_filename": ctx.get("corrupted_filename") or eval_run.dataset_name,
                    "clean_reference_filename": ctx.get("clean_ref_filename"),
                    "cleaned_output_filename": cleaned_output_filename,
                    "cleaned_output_source": cleaned_output_source,
                },
            }
            eval_run.progress_state = final_prog
            eval_run.agent_states = agent_states
            eval_run.limitations = unique_limitations

            # Prepend current run into size_comparison history immediately
            eff_copy = dict(eval_run.efficiency_metrics or {})
            pts = list(eff_copy.get("size_comparison") or [])
            pts.insert(
                0,
                {
                    "evaluation_id": eval_run.id,
                    "dataset_name": eval_run.dataset_name,
                    "dataset_rows": eval_run.dataset_rows,
                    "dataset_columns": eval_run.dataset_columns,
                    "total_processing_time_ms": eff_copy.get("total_processing_time_ms", 0.0),
                    "errors_detected": eff_copy.get("errors_detected", 0),
                },
            )
            eff_copy["size_comparison"] = pts[:12]
            eval_run.efficiency_metrics = eff_copy

            eval_db.commit()
            eval_db.refresh(eval_run)
            eval_db.expunge(eval_run)
            return eval_run

    except Exception as exc:
        logger.exception("evaluation_run_failed eval_id=%s stage=%s error=%s", eval_run_id, current_stage_key, exc)
        _flush_progress(current_stage_key, "failed", err=str(exc)[:500])
        with session_factory() as err_db:
            eval_run = err_db.query(EvaluationRun).filter(EvaluationRun.id == eval_run_id).first()
            if eval_run is not None:
                eval_run.status = "failed"
                eval_run.current_stage = "failed"
                eval_run.error_message = str(exc)[:2000]
                err_db.commit()
                err_db.refresh(eval_run)
                err_db.expunge(eval_run)
                return eval_run
        raise


def _execute_completed_run_evaluation(
    *,
    eval_run_id: int,
    completed_ctx: Dict[str, Any],
    session_factory: Any,
    target_column: Optional[str],
    task_type: str,
) -> EvaluationRun:
    """
    Phase 3 read-only evaluator: measures an already completed AnalysisRun + actual CleanedExport
    without executing any detection agents, generating suggestions, or applying corrections.
    """
    started_perf = time.perf_counter()
    stages = initial_evaluation_stages()
    current_stage_key = "benchmark_validation"
    agent_states = dict(completed_ctx["agent_states"] or {})
    limitations = list(completed_ctx["limitations"] or [])

    def _flush(stage_key: str, stage_status: str, err: Optional[str] = None) -> None:
        nonlocal current_stage_key
        current_stage_key = stage_key
        now_iso = datetime.now(timezone.utc).isoformat()
        entry = dict(stages.get(stage_key) or {})
        entry["status"] = stage_status
        if stage_status == "running" and not entry.get("started_at"):
            entry["started_at"] = now_iso
        if stage_status in {"completed", "failed"}:
            entry["started_at"] = entry.get("started_at") or now_iso
            entry["completed_at"] = now_iso
        if err:
            entry["error"] = err
        stages[stage_key] = entry
        prog = build_evaluation_progress_state(stages, current_stage_key=stage_key, started_perf=started_perf)
        with _EVAL_PROGRESS_LOCK:
            try:
                with session_factory() as pdb:
                    rec = pdb.query(EvaluationRun).filter(EvaluationRun.id == eval_run_id).first()
                    if rec:
                        rec.current_stage = stage_key
                        rec.progress_state = prog
                        rec.agent_states = dict(agent_states)
                        pdb.commit()
            except Exception:
                pass

    try:
        for st_key in ("benchmark_validation", "dataset_classification", "pipeline_selection", "agent_execution", "issue_consolidation"):
            _flush(st_key, "running")
            _flush(st_key, "completed")

        _flush("ground_truth_comparison", "running")
        has_gt = bool(completed_ctx["has_ground_truth"])
        annotations = list(completed_ctx["annotations"] or [])
        ann_source = completed_ctx["annotation_source"]
        dtype = completed_ctx["dataset_type"]

        tab = completed_ctx.get("tabular_data")
        uni = completed_ctx.get("unified_data")

        if dtype == "tabular" and tab is not None:
            detection_metrics = evaluate_detection(
                has_ground_truth=has_gt,
                annotations=annotations,
                missing_report=tab["missing_report"],
                duplicate_report=tab["duplicate_report"],
                anomaly_report=tab["anomaly_report"],
                annotation_source=ann_source,
                invalid_report=tab["invalid_report"],
                formatting_suggestions=tab["formatting_suggestions"],
                formatting_findings=tab["formatting_findings"],
                corrupted_df=tab["corrupted_df"],
                clean_ref_df=tab["clean_ref_df"],
            )
            correction_metrics = evaluate_corrections(
                has_ground_truth=has_gt,
                annotations=annotations,
                suggestions=tab["suggestions"],
                corrupted_df=tab["corrupted_df"],
                cleaned_df=tab["cleaned_df"],
                clean_ref_df=tab["clean_ref_df"],
            )
            preservation_metrics = evaluate_preservation(
                original_df=tab["corrupted_df"],
                cleaned_df=tab["cleaned_df"],
                has_ground_truth=has_gt,
                annotations=annotations,
                suggestions=tab["suggestions"],
            )
        else:
            assert uni is not None
            detection_metrics = evaluate_unified_detection(
                dataset_type=dtype,
                detected_modalities=completed_ctx["detected_modalities"],
                has_ground_truth=has_gt,
                annotations=annotations,
                detected_issues=uni["detected_issues"],
                annotation_source=ann_source,
            )
            correction_metrics = evaluate_unified_corrections(
                dataset_type=dtype,
                has_ground_truth=has_gt,
                annotations=annotations,
                suggestions=uni["suggestions"],
                corrupted_items=uni["corrupted_items"],
                cleaned_items=uni["cleaned_items"],
                clean_ref_items=uni["clean_ref_items"],
            )
            preservation_metrics = evaluate_unified_preservation(
                dataset_type=dtype,
                corrupted_items=uni["corrupted_items"],
                cleaned_items=uni["cleaned_items"],
                has_ground_truth=has_gt,
                annotations=annotations,
                compare_fields=uni["compare_fields"],
            )

        for m in (detection_metrics, correction_metrics, preservation_metrics):
            if m.get("reason"):
                limitations.append(m["reason"])
        _flush("ground_truth_comparison", "completed")

        _flush("metric_calculation", "running")
        efficiency_metrics = dict(completed_ctx["efficiency_metrics"])
        if dtype == "tabular" and tab is not None:
            dropped_indices = _extract_dropped_orig_indices(tab["suggestions"])
            model_metrics = evaluate_downstream_ml(
                original_df=tab["corrupted_df"],
                cleaned_df=tab["cleaned_df"],
                target_column=target_column,
                task_type=task_type,
                dropped_indices_0based=dropped_indices,
                dataset_type="tabular",
            )
        else:
            model_metrics = evaluate_downstream_ml(
                original_df=pd.DataFrame(),
                cleaned_df=None,
                target_column=target_column,
                task_type=task_type,
                dataset_type=dtype,
            )
        if not model_metrics["available"] and model_metrics.get("reason"):
            limitations.append(f"ML Evaluation: {model_metrics['reason']}")
        _flush("metric_calculation", "completed")

        _flush("report_generation", "running")
        now_iso = datetime.now(timezone.utc).isoformat()
        stages["report_generation"]["status"] = "completed"
        stages["report_generation"]["started_at"] = stages["report_generation"].get("started_at") or now_iso
        stages["report_generation"]["completed_at"] = now_iso
        final_prog = build_evaluation_progress_state(stages, current_stage_key="report_generation", started_perf=started_perf)
        unique_limitations = list(dict.fromkeys(limitations))

        with session_factory() as eval_db:
            eval_run = eval_db.query(EvaluationRun).filter(EvaluationRun.id == eval_run_id).first()
            if eval_run is None:
                raise RuntimeError("EvaluationRun record disappeared prior to save.")
            eval_run.status = "completed"
            eval_run.current_stage = "report_generation"
            eval_run.error_message = None
            eval_run.pipeline_name = completed_ctx["pipeline_name"]
            eval_run.pipeline_agents = completed_ctx["pipeline_agents"]
            eval_run.detection_metrics = detection_metrics
            eval_run.correction_metrics = correction_metrics
            eval_run.preservation_metrics = preservation_metrics
            eval_run.efficiency_metrics = efficiency_metrics
            eval_run.model_performance_metrics = model_metrics
            eval_run.modality_metrics = {
                "issue_counts_by_modality": completed_ctx["modality_breakdown"],
                "detection_by_modality": detection_metrics.get("by_modality") or {},
                "partial_ground_truth": bool(detection_metrics.get("partial_ground_truth", False)),
                "inapplicable_issue_types": list(detection_metrics.get("inapplicable_issue_types") or []),
                "summary_report": completed_ctx["summary_report"],
                "pipeline_artifacts": {
                    "evaluation_mode": "completed_run",
                    "source_analysis_run_id": completed_ctx["source_analysis_run_id"],
                    "source_cleaned_export_id": completed_ctx["source_cleaned_export_id"],
                    "source_dataset_id": completed_ctx["source_dataset_id"],
                    "source_dataset_type": completed_ctx["source_dataset_type"],
                },
            }
            eval_run.progress_state = final_prog
            eval_run.agent_states = agent_states
            eval_run.limitations = unique_limitations
            eval_db.commit()
            eval_db.refresh(eval_run)
            eval_db.expunge(eval_run)
            return eval_run

    except Exception as exc:
        logger.exception("completed_run_evaluation_failed eval_id=%s stage=%s error=%s", eval_run_id, current_stage_key, exc)
        _flush(current_stage_key, "failed", err=str(exc)[:500])
        with session_factory() as err_db:
            eval_run = err_db.query(EvaluationRun).filter(EvaluationRun.id == eval_run_id).first()
            if eval_run is not None:
                eval_run.status = "failed"
                eval_run.current_stage = "failed"
                eval_run.error_message = str(exc)[:2000]
                err_db.commit()
                err_db.refresh(eval_run)
                err_db.expunge(eval_run)
                return eval_run
        raise


def run_comprehensive_evaluation(
    user_id: int,
    db: Session,
    benchmark_id: Optional[int] = None,
    dataset_id: Optional[int] = None,
    source_dataset_type: Optional[str] = None,
    analysis_run_id: Optional[int] = None,
    cleaned_export_id: Optional[int] = None,
    auto_apply_mode: str = "safe_auto",
    target_column: Optional[str] = None,
    task_type: str = "auto",
    duplicate_columns: Optional[List[str]] = None,
    composite_key_columns: Optional[List[str]] = None,
    similarity_threshold: float = 0.85,
    modality_config: Optional[Dict[str, Any]] = None,
    async_execution: bool = False,
    background_tasks: Optional[BackgroundTasks] = None,
) -> EvaluationRun:
    """
    Execute the Modality-Aware DataGuard AI Evaluation Engine across all 6 dataset types.
    When `analysis_run_id` is supplied (Phase 3 Completed-Run Architecture), evaluates ONLY the
    stored completed pipeline run & CleanedExport without re-running agents or applying corrections.
    """
    session_factory = _make_session_factory(db)

    if analysis_run_id is not None:
        bench_obj: Optional[EvaluationBenchmark] = None
        if benchmark_id is not None:
            bench_obj = (
                db.query(EvaluationBenchmark)
                .filter(EvaluationBenchmark.id == benchmark_id, EvaluationBenchmark.user_id == user_id)
                .first()
            )
            if bench_obj is None:
                raise HTTPException(status_code=404, detail="Benchmark not found.")
        prev_evals = (
            db.query(EvaluationRun)
            .filter(EvaluationRun.user_id == user_id, EvaluationRun.status == "completed")
            .order_by(desc(EvaluationRun.created_at))
            .limit(12)
            .all()
        )
        historical_points = [
            {
                "evaluation_id": e.id,
                "dataset_name": e.dataset_name,
                "dataset_rows": e.dataset_rows,
                "dataset_columns": e.dataset_columns,
                "total_processing_time_ms": (e.efficiency_metrics or {}).get("total_processing_time_ms", 0.0),
                "errors_detected": (e.efficiency_metrics or {}).get("errors_detected", 0),
            }
            for e in prev_evals
        ]
        completed_ctx = load_completed_run_artifacts(
            user_id=user_id,
            db=db,
            analysis_run_id=analysis_run_id,
            cleaned_export_id=cleaned_export_id,
            dataset_id=dataset_id,
            source_dataset_type=source_dataset_type,
            bench=bench_obj,
            modality_config=dict(modality_config or {}),
            historical_points=historical_points,
        )
        init_stages = initial_evaluation_stages()
        init_prog = build_evaluation_progress_state(
            init_stages, current_stage_key="benchmark_validation", started_perf=time.perf_counter()
        )
        eval_run = EvaluationRun(
            user_id=user_id,
            benchmark_id=bench_obj.id if bench_obj else None,
            dataset_id=completed_ctx["dataset_id"],
            source_dataset_id=completed_ctx["source_dataset_id"],
            source_dataset_type=completed_ctx["source_dataset_type"],
            analysis_run_id=completed_ctx["analysis_run_id"],
            cleaned_export_id=completed_ctx["cleaned_export_id"],
            dataset_name=completed_ctx["dataset_name"][:255],
            dataset_type=completed_ctx["dataset_type"],
            detected_modalities=completed_ctx["detected_modalities"],
            pipeline_name=completed_ctx["pipeline_name"],
            pipeline_agents=completed_ctx["pipeline_agents"],
            dataset_rows=completed_ctx["dataset_rows"],
            dataset_columns=completed_ctx["dataset_columns"],
            has_ground_truth=completed_ctx["has_ground_truth"],
            annotation_source=completed_ctx["annotation_source"],
            status="processing",
            current_stage="benchmark_validation",
            progress_state=init_prog,
            agent_states=completed_ctx["agent_states"],
            limitations=completed_ctx["limitations"],
            modality_metrics={
                "pipeline_artifacts": {
                    "evaluation_mode": "completed_run",
                    "source_analysis_run_id": completed_ctx["source_analysis_run_id"],
                    "source_cleaned_export_id": completed_ctx["source_cleaned_export_id"],
                }
            },
        )
        db.add(eval_run)
        db.commit()
        db.refresh(eval_run)
        eval_run_id = eval_run.id

        if async_execution and background_tasks is not None:
            db_exp = eval_run
            background_tasks.add_task(
                _execute_completed_run_evaluation,
                eval_run_id=eval_run_id,
                completed_ctx=completed_ctx,
                session_factory=session_factory,
                target_column=target_column,
                task_type=task_type,
            )
            return db_exp

        return _execute_completed_run_evaluation(
            eval_run_id=eval_run_id,
            completed_ctx=completed_ctx,
            session_factory=session_factory,
            target_column=target_column,
            task_type=task_type,
        )

    ctx = _resolve_evaluation_source(
        user_id=user_id,
        db=db,
        benchmark_id=benchmark_id,
        dataset_id=dataset_id,
        source_dataset_type=source_dataset_type,
        analysis_run_id=analysis_run_id,
        cleaned_export_id=cleaned_export_id,
        modality_config=modality_config,
    )

    init_stages = initial_evaluation_stages()
    init_prog = build_evaluation_progress_state(
        init_stages, current_stage_key="benchmark_validation", started_perf=time.perf_counter()
    )
    init_type = ctx["resolved_hint_type"] or "tabular"

    eval_run = EvaluationRun(
        user_id=user_id,
        benchmark_id=ctx["bench_id"],
        dataset_id=ctx["dataset_id"],
        source_dataset_id=ctx["source_dataset_id"],
        source_dataset_type=ctx["source_dataset_type"],
        analysis_run_id=ctx["existing_run_id"],
        cleaned_export_id=ctx["existing_export_id"],
        dataset_name=ctx["display_name"][:255],
        dataset_type=init_type,
        detected_modalities=ctx["detected_modalities_hint"] or [init_type],
        has_ground_truth=ctx["bench_has_gt"],
        annotation_source=ctx["bench_annotation_source"],
        status="processing",
        current_stage="benchmark_validation",
        progress_state=init_prog,
        agent_states={},
    )
    db.add(eval_run)
    db.commit()
    db.refresh(eval_run)
    eval_run_id = eval_run.id
    db.expunge(eval_run)

    db.rollback()
    db.close()

    if async_execution and background_tasks is not None:
        db_exp = eval_run
        background_tasks.add_task(
            _execute_evaluation_core,
            eval_run_id=eval_run_id,
            ctx=ctx,
            session_factory=session_factory,
            auto_apply_mode=auto_apply_mode,
            target_column=target_column,
            task_type=task_type,
            duplicate_columns=duplicate_columns,
            composite_key_columns=composite_key_columns,
            similarity_threshold=similarity_threshold,
        )
        return db_exp

    return _execute_evaluation_core(
        eval_run_id=eval_run_id,
        ctx=ctx,
        session_factory=session_factory,
        auto_apply_mode=auto_apply_mode,
        target_column=target_column,
        task_type=task_type,
        duplicate_columns=duplicate_columns,
        composite_key_columns=composite_key_columns,
        similarity_threshold=similarity_threshold,
    )


def build_evaluation_report_markdown(eval_run: EvaluationRun) -> str:
    """Generate a structured Markdown evaluation report distinguishing measured vs unavailable metrics."""
    det = eval_run.detection_metrics or {}
    corr = eval_run.correction_metrics or {}
    pres = eval_run.preservation_metrics or {}
    eff = eval_run.efficiency_metrics or {}
    ml = eval_run.model_performance_metrics or {}
    lims = eval_run.limitations or []

    arts = (eval_run.modality_metrics or {}).get("artifacts") or {}
    lines = [
        f"# DataGuard AI Evaluation Report (Run #{eval_run.id})",
        "",
        "## 1. Dataset & Evaluation Metadata",
        f"- **Dataset:** {eval_run.dataset_name}",
        f"- **Corrupted Input:** {arts.get('corrupted_input_filename') or eval_run.dataset_name}",
        f"- **Clean Reference:** {arts.get('clean_reference_filename') or 'Not provided'}",
        f"- **AI-Cleaned Output:** {arts.get('cleaned_output_filename') or 'Not provided'}",
        f"- **Dataset Type:** {eval_run.dataset_type or 'tabular'} ({', '.join(eval_run.detected_modalities or [])})",
        f"- **Pipeline:** {eval_run.pipeline_name or 'Tabular Quality Detection Pipeline'}",
        f"- **Dimensions:** {eval_run.dataset_rows} rows x {eval_run.dataset_columns} columns",
        f"- **Evaluation Date:** {eval_run.created_at.isoformat()}",
        f"- **Ground Truth Available:** {'Yes' if eval_run.has_ground_truth else 'No'} ({eval_run.annotation_source or 'none'})",
        "",
        "## 2. Error Detection Evaluation",
    ]
    if det.get("available"):
        ov = det.get("overall", {})
        lines.append(
            f"- **Overall:** Precision={ov.get('precision')}, Recall={ov.get('recall')}, "
            f"F1={ov.get('f1_score')} (TP={ov.get('tp')}, FP={ov.get('fp')}, FN={ov.get('fn')})"
        )
        if det.get("partial_ground_truth"):
            lines.append("- **Note:** Partial ground truth coverage detected; metrics reflect covered types.")
        pre_miss = det.get("pre_existing_missing") or {}
        if int(pre_miss.get("total") or 0) > 0:
            col_summary = ", ".join(f"{k}: {v}" for k, v in (pre_miss.get("by_column") or {}).items())
            lines.append(
                f"- **Pre-Existing Missing Values (Excluded from False Positives):** {pre_miss.get('total')} "
                f"(out of {pre_miss.get('raw_missing_detected_total')} detected; {col_summary})"
            )
        pre_out = det.get("pre_existing_outliers") or {}
        if int(pre_out.get("total") or 0) > 0:
            out_summary = ", ".join(f"{k}: {v}" for k, v in (pre_out.get("by_column") or {}).items())
            lines.append(
                f"- **Legitimate Statistical Outliers in Clean Reference (Excluded from Anomaly False Positives):** "
                f"{pre_out.get('total')} (out of {pre_out.get('raw_anomalies_detected_total')} detected; {out_summary})"
            )
        for mod_key, mod_sc in (det.get("by_modality") or {}).items():
            lines.append(
                f"- **Modality `{mod_key}`:** Precision={mod_sc.get('precision')}, "
                f"Recall={mod_sc.get('recall')}, F1={mod_sc.get('f1_score')} "
                f"(TP={mod_sc.get('tp')}, FP={mod_sc.get('fp')}, FN={mod_sc.get('fn')})"
            )
        for agent_info in (det.get("agents") or {}).values():
            lines.append(
                f"- **{agent_info.get('label')}:** Precision={agent_info.get('precision')}, "
                f"Recall={agent_info.get('recall')}, F1={agent_info.get('f1_score')} "
                f"(TP={agent_info.get('tp')}, FP={agent_info.get('fp')}, FN={agent_info.get('fn')})"
            )
    else:
        lines.append(f"- **Unavailable:** {det.get('reason', 'Ground truth not provided.')}")

    lines.extend(["", "## 3. Correction Accuracy"])
    if corr.get("available"):
        lines.extend(
            [
                f"- **Applied Correction Accuracy:** {corr.get('correction_accuracy')}% "
                f"({corr.get('correct_corrections')}/{corr.get('total_evaluated_corrections')})",
                f"- **Suggested Correction Accuracy:** {corr.get('suggested_accuracy')}%",
                f"- **Total Ground-Truth Errors:** {corr.get('total_ground_truth_errors')}",
                f"- **Incorrect Corrections:** {corr.get('incorrect_corrections_count')}",
                f"- **Unresolved Errors:** {corr.get('unresolved_errors_count')}",
            ]
        )
    else:
        lines.append(f"- **Unavailable:** {corr.get('reason', 'Ground truth not provided.')}")

    lines.extend(["", "## 4. Valid Data Preservation"])
    if pres.get("available"):
        lines.extend(
            [
                f"- **Preservation Rate:** {pres.get('preservation_rate')}%",
                f"- **Valid Cells Preserved:** {pres.get('preserved_valid_cells')} / {pres.get('total_original_valid_cells')}",
                f"- **Accidentally Modified Valid Cells:** {pres.get('modified_valid_cells_count')}",
                f"- **Unintentionally Deleted Valid Rows:** {pres.get('unintended_deleted_rows_count')}",
                f"- **Correctly Removed Duplicate/Target Records:** {pres.get('correctly_removed_records_count', 0)}",
                f"- **Newly Added Records:** {pres.get('newly_added_records_count', pres.get('added_records_count', 0))}",
                f"- **Unmatched Records:** {pres.get('unmatched_records_count', 0)}",
                f"- **Ambiguous Alignment Matches:** {pres.get('ambiguous_matches_count', 0)}",
            ]
        )
        ral = pres.get("record_alignment") or {}
        if ral.get("alignment_mode"):
            lines.append(
                f"- **Record Alignment:** mode=`{ral.get('alignment_mode')}`, "
                f"accuracy={ral.get('alignment_accuracy')}%"
            )
    else:
        lines.append(f"- **Unavailable:** {pres.get('reason', 'No cleaned export available.')}")

    lines.extend(
        [
            "",
            "## 5. Processing Efficiency",
            f"- **Total Wall-Clock Time:** {eff.get('total_processing_time_ms')} ms ({eff.get('total_processing_time_seconds')} s)",
            f"- **Cumulative Agent Time:** {eff.get('cumulative_agent_time_ms')} ms",
            f"- **Peak Python Heap Memory:** {eff.get('peak_memory_mb')} MB",
            f"- **Process Resident Memory (RSS):** {eff.get('process_memory_mb')} MB",
            f"- **Items Processed:** {eff.get('items_processed')}",
            f"- **Dataset Size:** {eff.get('dataset_size_bytes')} bytes",
            f"- **Errors Detected:** {eff.get('errors_detected')}",
            f"- **Corrections Applied:** {eff.get('corrections_applied')}",
            f"- **Failed Agents:** {', '.join(eff.get('failed_agents') or []) or 'None'}",
        ]
    )
    for st in eff.get("agent_timings", []):
        lines.append(f"  - {st.get('label')}: {st.get('duration_ms')} ms ({st.get('share_pct')}%)")

    lines.extend(["", "## 6. Downstream ML Performance Comparison"])
    if ml.get("available"):
        lines.extend(
            [
                f"- **Task Type:** {ml.get('task_type')} | **Target:** `{ml.get('target_column')}` | **Model:** {ml.get('model_name')}",
                f"- **Split:** {ml.get('train_samples')} train / {ml.get('test_samples')} test (identical zero-leakage split)",
                f"- **Before Cleaning:** {json.dumps(ml.get('before_cleaning', {}))}",
                f"- **After Cleaning:** {json.dumps(ml.get('after_cleaning', {}))}",
                f"- **Before Confusion Matrix:** {json.dumps(ml.get('before_confusion_matrix'))}",
                f"- **After Confusion Matrix:** {json.dumps(ml.get('after_confusion_matrix'))}",
                f"- **Summary:** {ml.get('summary')}",
            ]
        )
    else:
        lines.append(f"- **Unavailable:** {ml.get('reason', 'Not evaluated.')}")

    lines.extend(["", "## 7. Limitations & Unavailable Metrics"])
    if lims:
        for lim in lims:
            lines.append(f"- {lim}")
    else:
        lines.append("- None recorded; all five evaluation parameters were measured.")

    return "\n".join(lines) + "\n"
