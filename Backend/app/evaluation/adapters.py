"""Modality-Aware Evaluation Router & Adapters reusing existing DataGuard AI supervisors/services."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from fastapi import HTTPException, status

from app.agents.audio.audio_supervisor import (
    AUDIO_AGENT_NAMES,
    AUDIO_MULTIMODAL_AGENT_NAMES,
    initial_audio_agent_states,
    initial_audio_multimodal_agent_states,
    run_audio_detection_pipeline,
    run_audio_multimodal_detection_pipeline,
)
from app.agents.conversational.conversational_supervisor import (
    CONVERSATION_AGENT_NAMES,
    initial_conversation_agent_states,
    run_conversational_detection_pipeline,
)
from app.agents.image.image_supervisor import (
    IMAGE_AGENT_NAMES,
    MULTIMODAL_AGENT_NAMES,
    initial_image_agent_states,
    initial_multimodal_agent_states,
    run_image_detection_pipeline,
    run_multimodal_detection_pipeline,
)
from app.agents.anomaly_agent import run_anomaly_agent
from app.agents.data_correction_agent import run_data_correction_agent
from app.agents.duplicate_agent import run_duplicate_agent
from app.agents.invalid_value_agent import run_invalid_value_agent
from app.agents.missing_value_agent import run_missing_value_agent
from app.agents.quality_scorer import compute_quality_scores
from app.agents.supervisor_agent import initial_agent_states
from app.agents.text.text_supervisor import (
    TEXT_AGENT_NAMES,
    initial_text_agent_states,
    run_text_detection_pipeline,
)
from app.evaluation.efficiency_metrics import track_pipeline_resources
from app.services.analysis_service import read_full_dataset_from_disk
from app.services.audio_preprocessing import PreprocessedAudioDataset, ingest_audio_bundle
from app.services.conversation_preprocessing import (
    PreprocessedConversationDataset,
    preprocess_conversation_bytes,
)
from app.services.dataset_classifier import classify_dataset_bytes
from app.services.file_service import delete_audio_bundle, delete_image_bundle
from app.services.image_preprocessing import PreprocessedImageDataset, ingest_image_bundle
from app.services.text_analysis_service import _apply_single_text_transform
from app.services.text_preprocessing import PreprocessedTextDataset, preprocess_text_bytes

logger = logging.getLogger(__name__)

StageCallback = Callable[[str, Dict[str, Any], Optional[Dict[str, Any]]], None]
AgentProgressCallback = Callable[[str, Dict[str, Any]], None]

EVALUATION_PIPELINE_STAGES: List[Tuple[str, str]] = [
    ("benchmark_validation", "Benchmark Validation"),
    ("dataset_classification", "Dataset Classification"),
    ("pipeline_selection", "Pipeline Selection"),
    ("agent_execution", "Agent Execution"),
    ("issue_consolidation", "Issue Consolidation"),
    ("ground_truth_comparison", "Ground-Truth Comparison"),
    ("metric_calculation", "Metric Calculation"),
    ("report_generation", "Report Generation"),
]

SUPPORTED_EVALUATION_TYPES = frozenset(
    {"tabular", "text", "conversational", "image", "audio", "multimodal"}
)


def initial_evaluation_stages() -> Dict[str, Dict[str, Any]]:
    return {
        key: {
            "key": key,
            "label": label,
            "status": "pending",
            "started_at": None,
            "completed_at": None,
            "error": None,
        }
        for key, label in EVALUATION_PIPELINE_STAGES
    }


def build_evaluation_progress_state(
    stages_map: Dict[str, Dict[str, Any]],
    *,
    current_stage_key: str,
    started_perf: float,
) -> Dict[str, Any]:
    ordered: List[Dict[str, Any]] = []
    completed_count = 0
    current_label = current_stage_key
    for key, label in EVALUATION_PIPELINE_STAGES:
        entry = dict(stages_map.get(key) or {"key": key, "label": label, "status": "pending"})
        entry["key"] = key
        entry["label"] = label
        if entry.get("status") == "completed":
            completed_count += 1
        if key == current_stage_key:
            current_label = label
        ordered.append(entry)

    total_stages = len(EVALUATION_PIPELINE_STAGES)
    pct = round((completed_count / total_stages) * 100.0, 1) if total_stages else 0.0
    elapsed_ms = round(max(0.0, (time.perf_counter() - started_perf) * 1000.0), 1)
    return {
        "stages": ordered,
        "current_stage_key": current_stage_key,
        "current_stage_label": current_label,
        "completed_stages": completed_count,
        "total_stages": total_stages,
        "progress_percentage": pct,
        "elapsed_ms": elapsed_ms,
    }


def normalize_agent_states_map(raw_states: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Normalize diverse supervisor agent_states maps into consistent Pending/Running/Completed/Failed dicts."""
    normalized: Dict[str, Dict[str, Any]] = {}
    for name, info in (raw_states or {}).items():
        if name.startswith("_") or not isinstance(info, dict):
            continue
        st = str(info.get("status") or "pending").lower()
        if st in {"queued", "waiting"}:
            st = "pending"
        elif st not in {"pending", "running", "completed", "failed"}:
            st = "pending"
        normalized[name] = {
            "status": st,
            "issues_found": int(info.get("issues_found") or 0),
            "error": info.get("error"),
            "started_at": info.get("started_at"),
            "completed_at": info.get("completed_at"),
            "duration_ms": info.get("duration_ms"),
            "summary": info.get("summary") if isinstance(info.get("summary"), (dict, str)) else None,
        }
    return normalized


@dataclass
class EvaluationPipelineSelection:
    dataset_type: str
    detected_modalities: List[str]
    pipeline_name: str
    pipeline_agents: List[str]
    sub_pipeline: str  # tabular | text | conversational | image | audio | audio_multimodal | image_multimodal
    classification_confidence: Optional[float] = None
    classification_reason: Optional[str] = None
    recommended_text_column: Optional[str] = None
    recommended_label_column: Optional[str] = None
    recommended_image_column: Optional[str] = None
    recommended_audio_column: Optional[str] = None
    initial_agent_states: Dict[str, Dict[str, Any]] = field(default_factory=dict)


@dataclass
class AdapterExecutionResult:
    dataset_type: str
    detected_modalities: List[str]
    pipeline_name: str
    pipeline_agents: List[str]
    dataset_rows: int
    dataset_columns: int
    agent_states: Dict[str, Dict[str, Any]]
    timings_ms: Dict[str, float]
    peak_memory_mb: Optional[float]
    detected_issues: List[Dict[str, Any]]
    correction_suggestions: List[Dict[str, Any]]
    summary_report: Dict[str, Any]
    modality_breakdown: Dict[str, Any] = field(default_factory=dict)
    failed_agents: List[str] = field(default_factory=list)
    tabular_payload: Optional[Dict[str, Any]] = None
    process_memory_mb: Optional[float] = None
    parallel_wall_time_ms: Optional[float] = None
    dataset_size_bytes: Optional[int] = None
    items_processed: int = 0
    execution_errors: List[Dict[str, Any]] = field(default_factory=list)
    corrupted_items: List[Dict[str, Any]] = field(default_factory=list)
    cleaned_items: Optional[List[Dict[str, Any]]] = None
    clean_ref_items: Optional[List[Dict[str, Any]]] = None
    compare_fields: List[str] = field(default_factory=list)


def select_evaluation_pipeline(
    *,
    raw_filename: str,
    raw_bytes: Optional[bytes] = None,
    explicit_dataset_type: Optional[str] = None,
    detected_modalities_hint: Optional[List[str]] = None,
    modality_config: Optional[Dict[str, Any]] = None,
) -> EvaluationPipelineSelection:
    """
    Classify the dataset via existing `classify_dataset_bytes` (or verify explicit type) and select
    the matching DataGuard AI evaluation pipeline & existing LangGraph agents.
    """
    cfg = dict(modality_config or {})
    cls_res = None
    if raw_bytes is not None and len(raw_bytes) > 0:
        try:
            cls_res = classify_dataset_bytes(raw_filename=raw_filename, content=raw_bytes)
        except Exception as exc:
            if not explicit_dataset_type:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Dataset classification failed: {exc}",
                ) from exc

    resolved_type: Optional[str] = None
    if explicit_dataset_type:
        cand = explicit_dataset_type.strip().lower()
        if cand not in SUPPORTED_EVALUATION_TYPES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported dataset type '{explicit_dataset_type}'.",
            )
        resolved_type = cand
    elif cls_res is not None:
        if cls_res.detected_type == "ambiguous":
            supported = list(cls_res.supported_types or [])
            resolved_type = supported[0] if supported else "tabular"
        else:
            resolved_type = cls_res.detected_type

    if not resolved_type or resolved_type not in SUPPORTED_EVALUATION_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported or unrecognized dataset type '{resolved_type}'.",
        )

    rec_txt = cfg.get("text_column") or (cls_res.recommended_text_column if cls_res else None)
    rec_lbl = cfg.get("label_column") or (cls_res.recommended_label_column if cls_res else None)
    rec_img = cfg.get("image_column") or (cls_res.recommended_image_column if cls_res else None)
    rec_aud = cfg.get("audio_column") or (cls_res.recommended_audio_column if cls_res else None)
    sigs = dict(cls_res.signals or {}) if cls_res else {}

    if resolved_type == "tabular":
        init_states = normalize_agent_states_map(initial_agent_states())
        return EvaluationPipelineSelection(
            dataset_type="tabular",
            detected_modalities=["tabular"],
            pipeline_name="Tabular Quality Detection Pipeline",
            pipeline_agents=list(init_states.keys()),
            sub_pipeline="tabular",
            classification_confidence=cls_res.confidence if cls_res else 1.0,
            classification_reason=cls_res.classification_reason if cls_res else "Tabular dataset schema detected.",
            initial_agent_states=init_states,
        )

    if resolved_type == "text":
        init_states = normalize_agent_states_map(initial_text_agent_states())
        return EvaluationPipelineSelection(
            dataset_type="text",
            detected_modalities=["text"],
            pipeline_name="Text Quality Detection Pipeline",
            pipeline_agents=list(TEXT_AGENT_NAMES),
            sub_pipeline="text",
            classification_confidence=cls_res.confidence if cls_res else 1.0,
            classification_reason=cls_res.classification_reason if cls_res else "Text dataset detected.",
            recommended_text_column=rec_txt,
            recommended_label_column=rec_lbl,
            initial_agent_states=init_states,
        )

    if resolved_type == "conversational":
        raw_conv = initial_conversation_agent_states()
        init_states = normalize_agent_states_map(raw_conv)
        return EvaluationPipelineSelection(
            dataset_type="conversational",
            detected_modalities=["conversational"],
            pipeline_name="Conversational Quality Detection Pipeline",
            pipeline_agents=list(CONVERSATION_AGENT_NAMES),
            sub_pipeline="conversational",
            classification_confidence=cls_res.confidence if cls_res else 1.0,
            classification_reason=cls_res.classification_reason if cls_res else "Conversational dataset detected.",
            recommended_text_column=rec_txt,
            initial_agent_states=init_states,
        )

    if resolved_type == "image":
        init_states = normalize_agent_states_map(initial_image_agent_states())
        return EvaluationPipelineSelection(
            dataset_type="image",
            detected_modalities=["image"],
            pipeline_name="Image Quality Detection Pipeline",
            pipeline_agents=list(IMAGE_AGENT_NAMES),
            sub_pipeline="image",
            classification_confidence=cls_res.confidence if cls_res else 1.0,
            classification_reason=cls_res.classification_reason if cls_res else "Image dataset detected.",
            recommended_image_column=rec_img,
            recommended_label_column=rec_lbl,
            initial_agent_states=init_states,
        )

    if resolved_type == "audio":
        init_states = normalize_agent_states_map(initial_audio_agent_states())
        return EvaluationPipelineSelection(
            dataset_type="audio",
            detected_modalities=["audio"],
            pipeline_name="Audio Quality Detection Pipeline",
            pipeline_agents=list(AUDIO_AGENT_NAMES),
            sub_pipeline="audio",
            classification_confidence=cls_res.confidence if cls_res else 1.0,
            classification_reason=cls_res.classification_reason if cls_res else "Audio dataset detected.",
            recommended_audio_column=rec_aud,
            recommended_label_column=rec_lbl,
            initial_agent_states=init_states,
        )

    # MULTIMODAL: route cleanly to Audio-Multimodal vs Image-Multimodal supervisor
    modalities = list(detected_modalities_hint or [])
    if not modalities:
        if int(sigs.get("audio_count", 0) or 0) > 0 or rec_aud:
            modalities.append("audio")
        if int(sigs.get("image_count", 0) or 0) > 0 or rec_img:
            modalities.append("image")
        if rec_txt or sigs.get("transcript_column"):
            modalities.append("text")
        if cls_res and cls_res.available_columns:
            modalities.append("tabular")
        if not modalities:
            modalities = ["multimodal"]

    has_audio = "audio" in modalities
    has_image = "image" in modalities
    if has_audio and not has_image:
        init_states = normalize_agent_states_map(initial_audio_multimodal_agent_states())
        return EvaluationPipelineSelection(
            dataset_type="multimodal",
            detected_modalities=modalities,
            pipeline_name="Audio-Multimodal Quality Detection Pipeline",
            pipeline_agents=list(AUDIO_MULTIMODAL_AGENT_NAMES),
            sub_pipeline="audio_multimodal",
            classification_confidence=cls_res.confidence if cls_res else 1.0,
            classification_reason=cls_res.classification_reason if cls_res else "Audio-Multimodal dataset detected.",
            recommended_audio_column=rec_aud,
            recommended_text_column=rec_txt,
            recommended_label_column=rec_lbl,
            initial_agent_states=init_states,
        )

    init_states = normalize_agent_states_map(initial_multimodal_agent_states())
    return EvaluationPipelineSelection(
        dataset_type="multimodal",
        detected_modalities=modalities,
        pipeline_name="Multimodal Quality Detection Pipeline",
        pipeline_agents=list(MULTIMODAL_AGENT_NAMES),
        sub_pipeline="image_multimodal",
        classification_confidence=cls_res.confidence if cls_res else 1.0,
        classification_reason=cls_res.classification_reason if cls_res else "Multimodal dataset detected.",
        recommended_image_column=rec_img,
        recommended_text_column=rec_txt,
        recommended_label_column=rec_lbl,
        initial_agent_states=init_states,
    )


def _run_tabular_detection_pipeline(
    *,
    df: Any,
    filename: str,
    duplicate_columns: Optional[List[str]] = None,
    composite_key_columns: Optional[List[str]] = None,
    similarity_threshold: float = 0.85,
    validation_rules: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, float], Optional[float], Optional[float], float]:
    """Run existing Tabular detection agents sequentially with real wall-clock + memory tracking."""
    timings_ms: Dict[str, float] = {}
    with track_pipeline_resources() as res:
        t0 = time.perf_counter()
        duplicate_report = run_duplicate_agent(
            df,
            duplicate_columns=duplicate_columns,
            composite_columns=composite_key_columns,
            similarity_threshold=similarity_threshold,
        )
        timings_ms["duplicate"] = round((time.perf_counter() - t0) * 1000.0, 3)

        t1 = time.perf_counter()
        missing_report = run_missing_value_agent(df, duplicate_report=duplicate_report)
        timings_ms["missing_value"] = round((time.perf_counter() - t1) * 1000.0, 3)

        t2 = time.perf_counter()
        invalid_report = run_invalid_value_agent(
            df,
            validation_rules=validation_rules,
            duplicate_report=duplicate_report,
        )
        timings_ms["invalid_value"] = round((time.perf_counter() - t2) * 1000.0, 3)

        t3 = time.perf_counter()
        anomaly_report = run_anomaly_agent(df, invalid_report=invalid_report)
        timings_ms["anomaly"] = round((time.perf_counter() - t3) * 1000.0, 3)

        t4 = time.perf_counter()
        correction_out = run_data_correction_agent(
            df=df,
            filename=filename,
            missing_report=missing_report,
            duplicate_report=duplicate_report,
            anomaly_report=anomaly_report,
            invalid_report=invalid_report,
            corrected_cells_history=[],
        )
        timings_ms["data_correction"] = round((time.perf_counter() - t4) * 1000.0, 3)

        confirmed_invalid_cells = {
            (f.get("row_number"), str(f.get("column_name")))
            for f in invalid_report.get("invalid_findings", [])
            if f.get("row_number") is not None and f.get("column_name") is not None
        }
        deduped_anomaly_findings = [
            f
            for f in anomaly_report.get("findings", [])
            if (f.get("row_number"), str(f.get("column_name"))) not in confirmed_invalid_cells
        ]

        t5 = time.perf_counter()
        combined_findings: List[Dict[str, Any]] = []
        combined_findings.extend(missing_report.get("findings", []))
        combined_findings.extend(duplicate_report.get("findings", []))
        combined_findings.extend(invalid_report.get("findings", []))
        combined_findings.extend(deduped_anomaly_findings)
        combined_findings.extend(correction_out.get("findings", []))

        consistency_meta = {
            **correction_out["consistency_metrics"],
            "extra_findings": correction_out["findings"],
            "gemini_used": correction_out["gemini_used"],
            "executive_summary": correction_out["executive_summary"],
        }
        scored = compute_quality_scores(
            df=df,
            missing_report=missing_report,
            duplicate_report=duplicate_report,
            anomaly_report=anomaly_report,
            consistency_metrics=consistency_meta,
            all_findings=combined_findings,
        )
        timings_ms["supervisor"] = round((time.perf_counter() - t5) * 1000.0, 3)

    return (
        {
            "missing_report": missing_report,
            "duplicate_report": duplicate_report,
            "invalid_report": invalid_report,
            "anomaly_report": anomaly_report,
            "correction_out": correction_out,
            "combined_findings": combined_findings,
            "scored": scored,
        },
        timings_ms,
        res["heap_memory_mb"],
        res["process_memory_mb"],
        res["wall_clock_ms"],
    )


def _extract_execution_errors(agent_states: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    errors: List[Dict[str, Any]] = []
    for name, info in agent_states.items():
        if info.get("status") == "failed" or info.get("error"):
            errors.append({"agent": name, "error": str(info.get("error") or "Agent failed")})
    return errors


def _payload_size_bytes(files_payload: Optional[List[Tuple[str, bytes]]], fallback_path: Path) -> int:
    if files_payload:
        return sum(len(b) for _, b in files_payload)
    if fallback_path.is_file():
        return int(fallback_path.stat().st_size)
    return 0


def _text_items_from_prep(prep: PreprocessedTextDataset) -> List[Dict[str, Any]]:
    tcol = prep.selected_text_column or "text"
    lcol = prep.selected_label_column
    out: List[Dict[str, Any]] = []
    for rec in prep.records:
        item = dict(rec.raw_record or {})
        item.update(
            {
                "record_id": rec.record_id,
                "row_number": rec.row_number,
                "field_name": rec.field_name,
                "text": rec.original_text,
                tcol: rec.original_text,
            }
        )
        if lcol and rec.label is not None:
            item[lcol] = rec.label
        if rec.label is not None:
            item["label"] = rec.label
        out.append(item)
    return out


def _apply_text_safe_auto(
    *,
    corrupted_items: List[Dict[str, Any]],
    suggestions: List[Dict[str, Any]],
    selected_text_column: str,
    auto_apply_mode: str,
) -> Tuple[Optional[List[Dict[str, Any]]], List[Dict[str, Any]]]:
    sugg_copies = [dict(s) for s in suggestions]
    if auto_apply_mode not in {"safe_auto", "approved"}:
        return None, sugg_copies

    by_rec = {str(it["record_id"]): dict(it) for it in corrupted_items if it.get("record_id")}
    dropped_rows: set[int] = set()
    rows_out = [dict(it) for it in corrupted_items]
    by_row = {int(it["row_number"]): it for it in rows_out if it.get("row_number") is not None}

    skip_actions = {
        "manual_review",
        "preserve_missing",
        "keep_all",
        "keep_both",
        "manual_review_duplicate",
        "manual_review_semantic_duplicate",
        "skip",
    }

    for s in sugg_copies:
        if auto_apply_mode == "approved" and s.get("status") != "approved":
            continue
        if s.get("requires_manual_review") or (s.get("evidence") or {}).get("requires_manual_review"):
            continue
        act = str(s.get("recommended_action") or "")
        if act in skip_actions or not act:
            continue

        rnum = s.get("row_number")
        row_dict = by_row.get(int(rnum)) if rnum is not None else None
        if row_dict is None and s.get("record_id"):
            row_dict = by_rec.get(str(s["record_id"]))
        if row_dict is None:
            continue

        target_field = str(s.get("field_name") or selected_text_column or "text")
        cur_val = row_dict.get(target_field) if target_field in row_dict else row_dict.get("text")
        payload = {
            "recommended_action": act,
            "edited_text": s.get("edited_text"),
            "suggested_text": s.get("suggested_text") or s.get("proposed_value"),
            "original_text": s.get("original_text") or s.get("original_value"),
            "evidence": s.get("evidence") or {},
        }
        new_val, should_delete = _apply_single_text_transform(cur_val, payload)
        if should_delete and rnum is not None:
            dropped_rows.add(int(rnum))
            s["status"] = "applied"
        elif new_val != cur_val:
            row_dict[target_field] = new_val
            if target_field == selected_text_column or target_field == "text":
                row_dict["text"] = new_val
            s["status"] = "applied"

    cleaned = [r for r in rows_out if r.get("row_number") not in dropped_rows]
    return cleaned, sugg_copies


def _conv_items_from_prep(prep: PreprocessedConversationDataset) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for rec in prep.records:
        item = dict(rec.raw_record or {})
        item.update(
            {
                "record_id": rec.record_id,
                "row_number": rec.row_number,
                "conversation_id": rec.conversation_id,
                "turn_number": rec.turn_number,
                "speaker_role": rec.speaker_role,
                "message": rec.message,
                "text": rec.message,
                "timestamp": rec.timestamp,
            }
        )
        if prep.selected_conversation_column:
            item[prep.selected_conversation_column] = rec.conversation_id
        if prep.selected_turn_column:
            item[prep.selected_turn_column] = rec.turn_number
        if prep.selected_speaker_column:
            item[prep.selected_speaker_column] = rec.speaker_role
        if prep.selected_message_column:
            item[prep.selected_message_column] = rec.message
        if prep.selected_timestamp_column:
            item[prep.selected_timestamp_column] = rec.timestamp
        out.append(item)
    return out


def _apply_conv_safe_auto(
    *,
    corrupted_items: List[Dict[str, Any]],
    suggestions: List[Dict[str, Any]],
    prep: PreprocessedConversationDataset,
    auto_apply_mode: str,
) -> Tuple[Optional[List[Dict[str, Any]]], List[Dict[str, Any]]]:
    sugg_copies = [dict(s) for s in suggestions]
    if auto_apply_mode not in {"safe_auto", "approved"}:
        return None, sugg_copies

    rows_out = [dict(it) for it in corrupted_items]
    by_row = {int(it["row_number"]): it for it in rows_out if it.get("row_number") is not None}

    skip_actions = {
        "manual_review",
        "keep_both",
        "keep_all",
        "preserve_missing",
        "skip",
        "manual_review_duplicate",
        "manual_review_semantic_duplicate",
        # Never auto-delete conversational messages/duplicates in safe_auto
        "remove_row",
        "delete_copies",
        "keep_original_delete_copy",
        "keep_one",
        "delete_both",
    }
    text_transform_actions = {
        "strip_html_and_entities",
        "repair_encoding_corruption",
        "normalize_whitespace",
        "collapse_repeated_chars",
        "clean_special_chars",
        "repair_ocr_artifacts",
        "deduplicate_repeated_sentence",
        "remove_repeated_word",
        "fix_punctuation_spacing",
        "normalize_case",
        "fix_spelling",
    }

    for s in sugg_copies:
        if auto_apply_mode == "approved" and s.get("status") != "approved":
            continue
        if s.get("requires_manual_review") or (s.get("evidence") or {}).get("requires_manual_review"):
            continue
        act = str(s.get("recommended_action") or s.get("action_type") or "")
        if not act or act in skip_actions:
            continue
        rnum = s.get("row_number")
        row_dict = by_row.get(int(rnum)) if rnum is not None else None
        if row_dict is None:
            continue

        msg_col = prep.selected_message_column or "message"
        if act in text_transform_actions:
            cur_msg = row_dict.get("message")
            payload = {
                "recommended_action": act,
                "edited_text": s.get("edited_value") or s.get("edited_text"),
                "suggested_text": s.get("suggested_value") or s.get("suggested_text"),
                "original_text": s.get("original_value") or s.get("original_text"),
                "evidence": s.get("evidence") or {},
            }
            new_msg, _ = _apply_single_text_transform(cur_msg, payload)
            if new_msg != cur_msg:
                row_dict["message"] = new_msg
                row_dict["text"] = new_msg
                row_dict[msg_col] = new_msg
                s["status"] = "applied"
            continue

        new_val = (
            s.get("edited_value")
            if s.get("edited_value") is not None
            else (
                s.get("suggested_value")
                if s.get("suggested_value") is not None
                else (s.get("suggested_text") or s.get("proposed_value"))
            )
        )
        if new_val is None:
            continue

        fld = str(s.get("field_name") or "").lower()
        itype = str(s.get("issue_type") or "").lower()
        applied_field = False
        if "speaker" in fld or "role" in fld or "role" in itype or "speaker" in itype:
            row_dict["speaker_role"] = new_val
            if prep.selected_speaker_column:
                row_dict[prep.selected_speaker_column] = new_val
            applied_field = True
        elif "turn" in fld or "turn" in itype:
            row_dict["turn_number"] = new_val
            if prep.selected_turn_column:
                row_dict[prep.selected_turn_column] = new_val
            applied_field = True
        elif "timestamp" in fld or "time" in fld or "timestamp" in itype:
            row_dict["timestamp"] = new_val
            if prep.selected_timestamp_column:
                row_dict[prep.selected_timestamp_column] = new_val
            applied_field = True
        elif "conv" in fld or "conversation" in itype:
            row_dict["conversation_id"] = new_val
            if prep.selected_conversation_column:
                row_dict[prep.selected_conversation_column] = new_val
            applied_field = True
        else:
            target = s.get("field_name") or msg_col
            row_dict[target] = new_val
            if target in {"message", msg_col, "text"}:
                row_dict["message"] = new_val
                row_dict["text"] = new_val
                row_dict[msg_col] = new_val
            applied_field = True
        if applied_field:
            s["status"] = "applied"

    return rows_out, sugg_copies


def _image_items_from_prep(prep: PreprocessedImageDataset) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for rec in prep.records:
        item = dict(rec.raw_record or {})
        item.update(
            {
                "record_id": rec.record_id,
                "row_number": rec.row_number,
                "asset_path": rec.relative_path or rec.filename,
                "filename": rec.filename,
                "sha256_hash": rec.sha256_hash,
                "is_readable": bool(rec.is_readable),
                "is_corrupted": bool(rec.is_corrupted),
                "image_exists": bool(rec.image_exists),
                "label": rec.label,
                "text": rec.text_value,
            }
        )
        if prep.selected_label_column:
            item[prep.selected_label_column] = rec.label
        if prep.selected_text_column:
            item[prep.selected_text_column] = rec.text_value
        out.append(item)
    return out


def _audio_items_from_prep(prep: PreprocessedAudioDataset) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for rec in prep.records:
        item = dict(rec.raw_record or {})
        item.update(
            {
                "record_id": rec.record_id,
                "row_number": rec.row_number,
                "asset_path": rec.relative_path or rec.filename,
                "filename": rec.filename,
                "sha256_hash": rec.sha256_hash,
                "is_readable": bool(rec.is_readable),
                "is_corrupted": bool(rec.is_corrupted),
                "audio_exists": bool(rec.audio_exists),
                "speaker_id": rec.speaker_id,
                "label": rec.label,
                "text": rec.transcript,
                "transcript": rec.transcript,
                "sample_rate": rec.sample_rate,
                "channels": rec.channels,
                "duration_seconds": rec.duration_seconds,
            }
        )
        if prep.selected_label_column:
            item[prep.selected_label_column] = rec.label
        if prep.selected_transcript_column:
            item[prep.selected_transcript_column] = rec.transcript
        out.append(item)
    return out


def load_unified_items_from_artifact(
    *,
    dataset_type: str,
    artifact_path: Path,
    file_type: str,
    sub_pipeline: Optional[str] = None,
    selection: Optional[EvaluationPipelineSelection] = None,
    modality_config: Optional[Dict[str, Any]] = None,
) -> Optional[List[Dict[str, Any]]]:
    """
    Load unified item dictionaries from a persisted evaluation artifact (e.g., an uploaded
    AI-Cleaned Output dataset) without running detection or cleaning transformations.
    """
    cfg = dict(modality_config or {})
    dtype = str(dataset_type or "").lower()
    raw_bytes = artifact_path.read_bytes()

    if dtype == "text":
        prep = preprocess_text_bytes(
            raw_bytes=raw_bytes,
            file_type=file_type,
            selected_text_column=cfg.get("text_column") or (selection.recommended_text_column if selection else None),
            selected_label_column=cfg.get("label_column") or (selection.recommended_label_column if selection else None),
        )
        return _text_items_from_prep(prep)

    if dtype == "conversational":
        prep = preprocess_conversation_bytes(
            raw_bytes=raw_bytes,
            file_type=file_type,
            selected_conversation_column=cfg.get("conversation_column"),
            selected_turn_column=cfg.get("turn_column"),
            selected_speaker_column=cfg.get("speaker_column"),
            selected_message_column=cfg.get("message_column"),
            selected_timestamp_column=cfg.get("timestamp_column"),
        )
        return _conv_items_from_prep(prep)

    if dtype == "audio" or (dtype == "multimodal" and sub_pipeline == "audio_multimodal"):
        aprep = ingest_audio_bundle(
            [(artifact_path.name, raw_bytes)],
            dataset_mode=dtype,
            selected_audio_column=cfg.get("audio_column") or (selection.recommended_audio_column if selection else None),
            selected_transcript_column=cfg.get("text_column") or (selection.recommended_text_column if selection else None),
            selected_speaker_column=cfg.get("speaker_column"),
            selected_label_column=cfg.get("label_column") or (selection.recommended_label_column if selection else None),
        )
        try:
            return _audio_items_from_prep(aprep)
        finally:
            delete_audio_bundle(aprep.bundle_id)

    if dtype in {"image", "multimodal"}:
        iprep = ingest_image_bundle(
            [(artifact_path.name, raw_bytes)],
            dataset_mode=dtype,
            selected_image_column=cfg.get("image_column") or (selection.recommended_image_column if selection else None),
            selected_text_column=cfg.get("text_column") or (selection.recommended_text_column if selection else None),
            selected_label_column=cfg.get("label_column") or (selection.recommended_label_column if selection else None),
        )
        try:
            return _image_items_from_prep(iprep)
        finally:
            delete_image_bundle(iprep.bundle_id)

    return None


def _apply_media_safe_auto(
    *,
    corrupted_items: List[Dict[str, Any]],
    suggestions: List[Dict[str, Any]],
    selected_text_col: Optional[str],
    selected_label_col: Optional[str],
    auto_apply_mode: str,
) -> Tuple[Optional[List[Dict[str, Any]]], List[Dict[str, Any]]]:
    sugg_copies = [dict(s) for s in suggestions]
    if auto_apply_mode not in {"safe_auto", "approved"}:
        return None, sugg_copies

    rows_out = [dict(it) for it in corrupted_items]
    by_row = {int(it["row_number"]): it for it in rows_out if it.get("row_number") is not None}
    by_rec = {str(it["record_id"]): it for it in rows_out if it.get("record_id")}
    dropped_rows: set[int] = set()
    delete_actions = {"keep_original_delete_copy", "delete_copies", "remove_row", "remove_corrupted"}

    for s in sugg_copies:
        if auto_apply_mode == "approved" and s.get("status") != "approved":
            continue
        if s.get("requires_manual_review") or (s.get("evidence") or {}).get("requires_manual_review"):
            continue
        act = str(s.get("recommended_action") or s.get("action_type") or "")
        if not act or act in {"manual_review", "keep_both", "skip"}:
            continue
        rnum = s.get("row_number")
        row_dict = by_row.get(int(rnum)) if rnum is not None else by_rec.get(str(s.get("record_id") or ""))
        if row_dict is None:
            continue
        if act in delete_actions and rnum is not None:
            dropped_rows.add(int(rnum))
            s["status"] = "applied"
            continue
        new_val = (
            s.get("edited_value")
            if s.get("edited_value") is not None
            else (
                s.get("suggested_value")
                if s.get("suggested_value") is not None
                else (s.get("suggested_text") or s.get("proposed_value"))
            )
        )
        fld = s.get("field_name") or s.get("target_column")
        if new_val is not None and fld:
            row_dict[fld] = new_val
            if selected_text_col and fld == selected_text_col:
                row_dict["text"] = new_val
                row_dict["transcript"] = new_val
            if selected_label_col and fld == selected_label_col:
                row_dict["label"] = new_val
            s["status"] = "applied"

    cleaned = [r for r in rows_out if r.get("row_number") not in dropped_rows]
    return cleaned, sugg_copies


def _extract_timings_from_agent_states(
    agent_states: Dict[str, Dict[str, Any]],
    fallback_wall_ms: float,
) -> Dict[str, float]:
    timings: Dict[str, float] = {}
    for name, info in agent_states.items():
        dur = info.get("duration_ms")
        if dur is not None:
            try:
                timings[name] = round(float(dur), 3)
            except (TypeError, ValueError):
                pass
    if not timings and agent_states:
        per = round(fallback_wall_ms / max(1, len(agent_states)), 3)
        for name in agent_states:
            timings[name] = per
    return timings


def _summarize_modalities_from_issues(
    issues: List[Dict[str, Any]],
    default_modality: str,
) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    for iss in issues:
        cat = str(iss.get("issue_category") or "").lower()
        if "audio" in cat or cat == "duplicate_audio":
            mod = "audio"
        elif "image" in cat:
            mod = "image"
        elif "conversation" in cat:
            mod = "conversational"
        elif cat in {"missing_text", "duplicate_text", "text_noise", "spelling_grammar", "structure_label", "text_metadata"}:
            mod = "text"
        elif cat in {"tabular_metadata", "missing_value", "duplicate", "anomaly", "invalid_value", "confirmed_rule_violation"}:
            mod = "tabular"
        else:
            mod = str(iss.get("modality") or default_modality)
        counts[mod] = counts.get(mod, 0) + 1
    return counts


class BaseEvaluationAdapter:
    """Abstract adapter interface delegating directly to existing modality pipelines."""

    def execute(
        self,
        *,
        selection: EvaluationPipelineSelection,
        source_path: Path,
        source_file_type: str,
        raw_files: Optional[List[Tuple[str, bytes]]] = None,
        clean_ref_path: Optional[Path] = None,
        clean_ref_file_type: Optional[str] = None,
        clean_raw_files: Optional[List[Tuple[str, bytes]]] = None,
        auto_apply_mode: str = "safe_auto",
        duplicate_columns: Optional[List[str]] = None,
        composite_key_columns: Optional[List[str]] = None,
        similarity_threshold: float = 0.85,
        modality_config: Optional[Dict[str, Any]] = None,
        progress_callback: Optional[AgentProgressCallback] = None,
    ) -> AdapterExecutionResult:
        raise NotImplementedError


class TabularEvaluationAdapter(BaseEvaluationAdapter):
    """Reuses existing Tabular detection pipeline without modifying workflow behavior."""

    def execute(
        self,
        *,
        selection: EvaluationPipelineSelection,
        source_path: Path,
        source_file_type: str,
        raw_files: Optional[List[Tuple[str, bytes]]] = None,
        clean_ref_path: Optional[Path] = None,
        clean_ref_file_type: Optional[str] = None,
        clean_raw_files: Optional[List[Tuple[str, bytes]]] = None,
        auto_apply_mode: str = "safe_auto",
        duplicate_columns: Optional[List[str]] = None,
        composite_key_columns: Optional[List[str]] = None,
        similarity_threshold: float = 0.85,
        modality_config: Optional[Dict[str, Any]] = None,
        progress_callback: Optional[AgentProgressCallback] = None,
    ) -> AdapterExecutionResult:
        del clean_ref_path, clean_ref_file_type, clean_raw_files, auto_apply_mode
        df = read_full_dataset_from_disk(source_path, source_file_type).reset_index(drop=True)
        n_rows, n_cols = int(df.shape[0]), int(df.shape[1])

        running_states = dict(selection.initial_agent_states)
        if progress_callback:
            for k in running_states:
                running_states[k] = {**running_states[k], "status": "running"}
            progress_callback("agent_execution", running_states)

        pipeline_out, timings_ms, peak_mb, rss_mb, wall_ms = _run_tabular_detection_pipeline(
            df=df,
            filename=source_path.name,
            duplicate_columns=duplicate_columns,
            composite_key_columns=composite_key_columns,
            similarity_threshold=similarity_threshold,
            validation_rules=(modality_config or {}).get("validation_rules"),
        )

        combined_findings = pipeline_out["combined_findings"]
        correction_suggestions = pipeline_out["correction_out"].get("suggestions", [])
        final_agent_states = normalize_agent_states_map(
            {
                key: {
                    "status": "completed",
                    "duration_ms": timings_ms.get(key),
                    "issues_found": len(correction_suggestions)
                    if key == "data_correction"
                    else (
                        len(combined_findings)
                        if key == "supervisor"
                        else len(pipeline_out.get(f"{key}_report", {}).get("findings", []))
                    ),
                }
                for key in selection.pipeline_agents
            }
        )
        if progress_callback:
            progress_callback("agent_execution", final_agent_states)

        return AdapterExecutionResult(
            dataset_type="tabular",
            detected_modalities=["tabular"],
            pipeline_name=selection.pipeline_name,
            pipeline_agents=selection.pipeline_agents,
            dataset_rows=n_rows,
            dataset_columns=n_cols,
            agent_states=final_agent_states,
            timings_ms=timings_ms,
            peak_memory_mb=peak_mb,
            process_memory_mb=rss_mb,
            parallel_wall_time_ms=wall_ms,
            dataset_size_bytes=_payload_size_bytes(raw_files, source_path),
            items_processed=n_rows,
            detected_issues=list(combined_findings),
            correction_suggestions=list(correction_suggestions),
            summary_report={
                "executive_summary": pipeline_out["correction_out"].get("executive_summary", ""),
                "total_issues": len(combined_findings),
            },
            modality_breakdown={"tabular": len(combined_findings)},
            failed_agents=[],
            execution_errors=[],
            tabular_payload={**pipeline_out, "df": df},
        )


class TextEvaluationAdapter(BaseEvaluationAdapter):
    """Reuses existing Text preprocessing and LangGraph Text Supervisor."""

    def execute(
        self,
        *,
        selection: EvaluationPipelineSelection,
        source_path: Path,
        source_file_type: str,
        raw_files: Optional[List[Tuple[str, bytes]]] = None,
        clean_ref_path: Optional[Path] = None,
        clean_ref_file_type: Optional[str] = None,
        clean_raw_files: Optional[List[Tuple[str, bytes]]] = None,
        auto_apply_mode: str = "safe_auto",
        duplicate_columns: Optional[List[str]] = None,
        composite_key_columns: Optional[List[str]] = None,
        similarity_threshold: float = 0.85,
        modality_config: Optional[Dict[str, Any]] = None,
        progress_callback: Optional[AgentProgressCallback] = None,
    ) -> AdapterExecutionResult:
        del clean_raw_files, duplicate_columns, composite_key_columns, similarity_threshold
        cfg = dict(modality_config or {})
        raw_bytes = raw_files[0][1] if raw_files else source_path.read_bytes()
        prep = preprocess_text_bytes(
            raw_bytes=raw_bytes,
            file_type=source_file_type,
            selected_text_column=cfg.get("text_column") or selection.recommended_text_column,
            selected_label_column=cfg.get("label_column") or selection.recommended_label_column,
        )

        with track_pipeline_resources() as res:
            out = run_text_detection_pipeline(
                preprocessed=prep,
                config=cfg,
                progress_callback=progress_callback,
            )

        wall_ms = res["wall_clock_ms"]
        norm_states = normalize_agent_states_map(out.get("agent_states") or {})
        timings_ms = _extract_timings_from_agent_states(norm_states, wall_ms)
        issues = list(out.get("issues") or [])
        failed = [k for k, v in norm_states.items() if v.get("status") == "failed"]

        corrupted_items = _text_items_from_prep(prep)
        raw_suggs = list(out.get("correction_suggestions") or [])
        cleaned_items, updated_suggs = _apply_text_safe_auto(
            corrupted_items=corrupted_items,
            suggestions=raw_suggs,
            selected_text_column=prep.selected_text_column or "text",
            auto_apply_mode=auto_apply_mode,
        )

        clean_ref_items: Optional[List[Dict[str, Any]]] = None
        if clean_ref_path is not None and clean_ref_path.is_file() and clean_ref_file_type:
            try:
                clean_prep = preprocess_text_bytes(
                    raw_bytes=clean_ref_path.read_bytes(),
                    file_type=clean_ref_file_type,
                    selected_text_column=cfg.get("text_column") or prep.selected_text_column,
                    selected_label_column=cfg.get("label_column") or prep.selected_label_column,
                )
                clean_ref_items = _text_items_from_prep(clean_prep)
            except Exception:
                clean_ref_items = None

        compare_fields = [prep.selected_text_column or "text"]
        if prep.selected_label_column:
            compare_fields.append(prep.selected_label_column)

        return AdapterExecutionResult(
            dataset_type="text",
            detected_modalities=["text"],
            pipeline_name=selection.pipeline_name,
            pipeline_agents=selection.pipeline_agents,
            dataset_rows=len(prep.records),
            dataset_columns=len(prep.available_columns) or 1,
            agent_states=norm_states,
            timings_ms=timings_ms,
            peak_memory_mb=res["heap_memory_mb"],
            process_memory_mb=res["process_memory_mb"],
            parallel_wall_time_ms=wall_ms,
            dataset_size_bytes=_payload_size_bytes(raw_files, source_path),
            items_processed=len(prep.records),
            detected_issues=issues,
            correction_suggestions=updated_suggs,
            summary_report=dict(out.get("summary_report") or {}),
            modality_breakdown={"text": len(issues)},
            failed_agents=failed,
            execution_errors=_extract_execution_errors(norm_states),
            corrupted_items=corrupted_items,
            cleaned_items=cleaned_items,
            clean_ref_items=clean_ref_items,
            compare_fields=compare_fields,
        )


class ConversationalEvaluationAdapter(BaseEvaluationAdapter):
    """Reuses existing Conversational preprocessing and LangGraph Conversational Supervisor."""

    def execute(
        self,
        *,
        selection: EvaluationPipelineSelection,
        source_path: Path,
        source_file_type: str,
        raw_files: Optional[List[Tuple[str, bytes]]] = None,
        clean_ref_path: Optional[Path] = None,
        clean_ref_file_type: Optional[str] = None,
        clean_raw_files: Optional[List[Tuple[str, bytes]]] = None,
        auto_apply_mode: str = "safe_auto",
        duplicate_columns: Optional[List[str]] = None,
        composite_key_columns: Optional[List[str]] = None,
        similarity_threshold: float = 0.85,
        modality_config: Optional[Dict[str, Any]] = None,
        progress_callback: Optional[AgentProgressCallback] = None,
    ) -> AdapterExecutionResult:
        del clean_raw_files, duplicate_columns, composite_key_columns, similarity_threshold
        cfg = dict(modality_config or {})
        raw_bytes = raw_files[0][1] if raw_files else source_path.read_bytes()
        prep = preprocess_conversation_bytes(
            raw_bytes=raw_bytes,
            file_type=source_file_type,
            selected_conversation_column=cfg.get("conversation_column"),
            selected_turn_column=cfg.get("turn_column"),
            selected_speaker_column=cfg.get("speaker_column"),
            selected_message_column=cfg.get("message_column"),
            selected_timestamp_column=cfg.get("timestamp_column"),
        )

        with track_pipeline_resources() as res:
            out = run_conversational_detection_pipeline(
                preprocessed=prep,
                config=cfg,
                progress_callback=progress_callback,
            )

        wall_ms = res["wall_clock_ms"]
        norm_states = normalize_agent_states_map(out.get("agent_states") or {})
        timings_ms = _extract_timings_from_agent_states(norm_states, wall_ms)
        issues = list(out.get("issues") or [])
        failed = [k for k, v in norm_states.items() if v.get("status") == "failed"]

        corrupted_items = _conv_items_from_prep(prep)
        raw_suggs = list(out.get("suggestions") or [])
        cleaned_items, updated_suggs = _apply_conv_safe_auto(
            corrupted_items=corrupted_items,
            suggestions=raw_suggs,
            prep=prep,
            auto_apply_mode=auto_apply_mode,
        )

        clean_ref_items: Optional[List[Dict[str, Any]]] = None
        if clean_ref_path is not None and clean_ref_path.is_file() and clean_ref_file_type:
            try:
                clean_prep = preprocess_conversation_bytes(
                    raw_bytes=clean_ref_path.read_bytes(),
                    file_type=clean_ref_file_type,
                    selected_conversation_column=cfg.get("conversation_column") or prep.selected_conversation_column,
                    selected_turn_column=cfg.get("turn_column") or prep.selected_turn_column,
                    selected_speaker_column=cfg.get("speaker_column") or prep.selected_speaker_column,
                    selected_message_column=cfg.get("message_column") or prep.selected_message_column,
                    selected_timestamp_column=cfg.get("timestamp_column") or prep.selected_timestamp_column,
                )
                clean_ref_items = _conv_items_from_prep(clean_prep)
            except Exception:
                clean_ref_items = None

        compare_fields = ["message"]
        if prep.selected_conversation_column:
            compare_fields.append("conversation_id")
        if prep.selected_turn_column:
            compare_fields.append("turn_number")
        if prep.selected_speaker_column:
            compare_fields.append("speaker_role")
        if prep.selected_timestamp_column:
            compare_fields.append("timestamp")

        return AdapterExecutionResult(
            dataset_type="conversational",
            detected_modalities=["conversational"],
            pipeline_name=selection.pipeline_name,
            pipeline_agents=selection.pipeline_agents,
            dataset_rows=len(prep.records),
            dataset_columns=len(prep.available_columns) or 1,
            agent_states=norm_states,
            timings_ms=timings_ms,
            peak_memory_mb=res["heap_memory_mb"],
            process_memory_mb=res["process_memory_mb"],
            parallel_wall_time_ms=wall_ms,
            dataset_size_bytes=_payload_size_bytes(raw_files, source_path),
            items_processed=len(prep.records),
            detected_issues=issues,
            correction_suggestions=updated_suggs,
            summary_report=dict(out.get("summary_report") or {}),
            modality_breakdown={"conversational": len(issues)},
            failed_agents=failed,
            execution_errors=_extract_execution_errors(norm_states),
            corrupted_items=corrupted_items,
            cleaned_items=cleaned_items,
            clean_ref_items=clean_ref_items,
            compare_fields=compare_fields,
        )


class ImageEvaluationAdapter(BaseEvaluationAdapter):
    """Reuses existing Image preprocessing bundle ingestion and Image LangGraph Supervisor."""

    def execute(
        self,
        *,
        selection: EvaluationPipelineSelection,
        source_path: Path,
        source_file_type: str,
        raw_files: Optional[List[Tuple[str, bytes]]] = None,
        clean_ref_path: Optional[Path] = None,
        clean_ref_file_type: Optional[str] = None,
        clean_raw_files: Optional[List[Tuple[str, bytes]]] = None,
        auto_apply_mode: str = "safe_auto",
        duplicate_columns: Optional[List[str]] = None,
        composite_key_columns: Optional[List[str]] = None,
        similarity_threshold: float = 0.85,
        modality_config: Optional[Dict[str, Any]] = None,
        progress_callback: Optional[AgentProgressCallback] = None,
    ) -> AdapterExecutionResult:
        del source_file_type, clean_ref_file_type, duplicate_columns, composite_key_columns, similarity_threshold
        cfg = dict(modality_config or {})
        files_payload = raw_files if raw_files else [(source_path.name, source_path.read_bytes())]
        prep = ingest_image_bundle(
            files_payload,
            dataset_mode="image",
            selected_image_column=cfg.get("image_column") or selection.recommended_image_column,
            selected_text_column=cfg.get("text_column") or selection.recommended_text_column,
            selected_label_column=cfg.get("label_column") or selection.recommended_label_column,
        )

        try:
            with track_pipeline_resources() as res:
                out = run_image_detection_pipeline(
                    preprocessed=prep,
                    config=cfg,
                    progress_callback=progress_callback,
                )
        finally:
            delete_image_bundle(prep.bundle_id)

        wall_ms = res["wall_clock_ms"]
        norm_states = normalize_agent_states_map(out.get("agent_states") or {})
        timings_ms = _extract_timings_from_agent_states(norm_states, wall_ms)
        issues = list(out.get("issues") or [])
        failed = [k for k, v in norm_states.items() if v.get("status") == "failed"]

        corrupted_items = _image_items_from_prep(prep)
        raw_suggs = list(out.get("correction_suggestions") or [])
        cleaned_items, updated_suggs = _apply_media_safe_auto(
            corrupted_items=corrupted_items,
            suggestions=raw_suggs,
            selected_text_col=prep.selected_text_column,
            selected_label_col=prep.selected_label_column,
            auto_apply_mode=auto_apply_mode,
        )

        clean_ref_items: Optional[List[Dict[str, Any]]] = None
        clean_payload = clean_raw_files or (
            [(clean_ref_path.name, clean_ref_path.read_bytes())]
            if clean_ref_path is not None and clean_ref_path.is_file()
            else None
        )
        if clean_payload:
            cprep = None
            try:
                cprep = ingest_image_bundle(
                    clean_payload,
                    dataset_mode="image",
                    selected_image_column=cfg.get("image_column") or prep.selected_image_column,
                    selected_text_column=cfg.get("text_column") or prep.selected_text_column,
                    selected_label_column=cfg.get("label_column") or prep.selected_label_column,
                )
                clean_ref_items = _image_items_from_prep(cprep)
            except Exception:
                clean_ref_items = None
            finally:
                if cprep is not None:
                    delete_image_bundle(cprep.bundle_id)

        compare_fields = ["asset_path"]
        if prep.selected_label_column:
            compare_fields.append(prep.selected_label_column)

        return AdapterExecutionResult(
            dataset_type="image",
            detected_modalities=["image"],
            pipeline_name=selection.pipeline_name,
            pipeline_agents=selection.pipeline_agents,
            dataset_rows=len(prep.records),
            dataset_columns=len(prep.available_columns) or 1,
            agent_states=norm_states,
            timings_ms=timings_ms,
            peak_memory_mb=res["heap_memory_mb"],
            process_memory_mb=res["process_memory_mb"],
            parallel_wall_time_ms=wall_ms,
            dataset_size_bytes=_payload_size_bytes(files_payload, source_path),
            items_processed=len(prep.records),
            detected_issues=issues,
            correction_suggestions=updated_suggs,
            summary_report=dict(out.get("summary_report") or {}),
            modality_breakdown={"image": len(issues)},
            failed_agents=failed,
            execution_errors=_extract_execution_errors(norm_states),
            corrupted_items=corrupted_items,
            cleaned_items=cleaned_items,
            clean_ref_items=clean_ref_items,
            compare_fields=compare_fields,
        )


class AudioEvaluationAdapter(BaseEvaluationAdapter):
    """Reuses existing Audio preprocessing bundle ingestion and Audio LangGraph Supervisor."""

    def execute(
        self,
        *,
        selection: EvaluationPipelineSelection,
        source_path: Path,
        source_file_type: str,
        raw_files: Optional[List[Tuple[str, bytes]]] = None,
        clean_ref_path: Optional[Path] = None,
        clean_ref_file_type: Optional[str] = None,
        clean_raw_files: Optional[List[Tuple[str, bytes]]] = None,
        auto_apply_mode: str = "safe_auto",
        duplicate_columns: Optional[List[str]] = None,
        composite_key_columns: Optional[List[str]] = None,
        similarity_threshold: float = 0.85,
        modality_config: Optional[Dict[str, Any]] = None,
        progress_callback: Optional[AgentProgressCallback] = None,
    ) -> AdapterExecutionResult:
        del source_file_type, clean_ref_file_type, duplicate_columns, composite_key_columns, similarity_threshold
        cfg = dict(modality_config or {})
        files_payload = raw_files if raw_files else [(source_path.name, source_path.read_bytes())]
        prep = ingest_audio_bundle(
            files_payload,
            dataset_mode="audio",
            selected_audio_column=cfg.get("audio_column") or selection.recommended_audio_column,
            selected_transcript_column=cfg.get("text_column") or selection.recommended_text_column,
            selected_speaker_column=cfg.get("speaker_column"),
            selected_label_column=cfg.get("label_column") or selection.recommended_label_column,
        )

        try:
            with track_pipeline_resources() as res:
                out = run_audio_detection_pipeline(
                    preprocessed=prep,
                    config=cfg,
                    progress_callback=progress_callback,
                )
        finally:
            delete_audio_bundle(prep.bundle_id)

        wall_ms = res["wall_clock_ms"]
        norm_states = normalize_agent_states_map(out.get("agent_states") or {})
        timings_ms = _extract_timings_from_agent_states(norm_states, wall_ms)
        issues = list(out.get("issues") or [])
        failed = [k for k, v in norm_states.items() if v.get("status") == "failed"]

        corrupted_items = _audio_items_from_prep(prep)
        raw_suggs = list(out.get("correction_suggestions") or [])
        cleaned_items, updated_suggs = _apply_media_safe_auto(
            corrupted_items=corrupted_items,
            suggestions=raw_suggs,
            selected_text_col=prep.selected_transcript_column,
            selected_label_col=prep.selected_label_column,
            auto_apply_mode=auto_apply_mode,
        )

        clean_ref_items: Optional[List[Dict[str, Any]]] = None
        clean_payload = clean_raw_files or (
            [(clean_ref_path.name, clean_ref_path.read_bytes())]
            if clean_ref_path is not None and clean_ref_path.is_file()
            else None
        )
        if clean_payload:
            cprep = None
            try:
                cprep = ingest_audio_bundle(
                    clean_payload,
                    dataset_mode="audio",
                    selected_audio_column=cfg.get("audio_column") or prep.selected_audio_column,
                    selected_transcript_column=cfg.get("text_column") or prep.selected_transcript_column,
                    selected_speaker_column=cfg.get("speaker_column") or prep.selected_speaker_column,
                    selected_label_column=cfg.get("label_column") or prep.selected_label_column,
                )
                clean_ref_items = _audio_items_from_prep(cprep)
            except Exception:
                clean_ref_items = None
            finally:
                if cprep is not None:
                    delete_audio_bundle(cprep.bundle_id)

        compare_fields = ["asset_path"]
        if prep.selected_speaker_column:
            compare_fields.append("speaker_id")
        if prep.selected_label_column:
            compare_fields.append(prep.selected_label_column)

        return AdapterExecutionResult(
            dataset_type="audio",
            detected_modalities=["audio"],
            pipeline_name=selection.pipeline_name,
            pipeline_agents=selection.pipeline_agents,
            dataset_rows=len(prep.records),
            dataset_columns=len(prep.available_columns) or 1,
            agent_states=norm_states,
            timings_ms=timings_ms,
            peak_memory_mb=res["heap_memory_mb"],
            process_memory_mb=res["process_memory_mb"],
            parallel_wall_time_ms=wall_ms,
            dataset_size_bytes=_payload_size_bytes(files_payload, source_path),
            items_processed=len(prep.records),
            detected_issues=issues,
            correction_suggestions=updated_suggs,
            summary_report=dict(out.get("summary_report") or {}),
            modality_breakdown={"audio": len(issues)},
            failed_agents=failed,
            execution_errors=_extract_execution_errors(norm_states),
            corrupted_items=corrupted_items,
            cleaned_items=cleaned_items,
            clean_ref_items=clean_ref_items,
            compare_fields=compare_fields,
        )


class MultimodalEvaluationAdapter(BaseEvaluationAdapter):
    """Routes Multimodal datasets through the existing Audio-Multimodal or Image-Multimodal Supervisor."""

    def execute(
        self,
        *,
        selection: EvaluationPipelineSelection,
        source_path: Path,
        source_file_type: str,
        raw_files: Optional[List[Tuple[str, bytes]]] = None,
        clean_ref_path: Optional[Path] = None,
        clean_ref_file_type: Optional[str] = None,
        clean_raw_files: Optional[List[Tuple[str, bytes]]] = None,
        auto_apply_mode: str = "safe_auto",
        duplicate_columns: Optional[List[str]] = None,
        composite_key_columns: Optional[List[str]] = None,
        similarity_threshold: float = 0.85,
        modality_config: Optional[Dict[str, Any]] = None,
        progress_callback: Optional[AgentProgressCallback] = None,
    ) -> AdapterExecutionResult:
        del source_file_type, clean_ref_file_type, duplicate_columns, composite_key_columns, similarity_threshold
        cfg = dict(modality_config or {})
        files_payload = raw_files if raw_files else [(source_path.name, source_path.read_bytes())]
        clean_payload = clean_raw_files or (
            [(clean_ref_path.name, clean_ref_path.read_bytes())]
            if clean_ref_path is not None and clean_ref_path.is_file()
            else None
        )
        clean_ref_items: Optional[List[Dict[str, Any]]] = None

        if selection.sub_pipeline == "audio_multimodal":
            prep = ingest_audio_bundle(
                files_payload,
                dataset_mode="multimodal",
                selected_audio_column=cfg.get("audio_column") or selection.recommended_audio_column,
                selected_transcript_column=cfg.get("text_column") or selection.recommended_text_column,
                selected_speaker_column=cfg.get("speaker_column"),
                selected_label_column=cfg.get("label_column") or selection.recommended_label_column,
            )
            try:
                with track_pipeline_resources() as res:
                    out = run_audio_multimodal_detection_pipeline(
                        preprocessed=prep,
                        config=cfg,
                        progress_callback=progress_callback,
                    )
            finally:
                delete_audio_bundle(prep.bundle_id)

            corrupted_items = _audio_items_from_prep(prep)
            sel_txt = prep.selected_transcript_column
            sel_lbl = prep.selected_label_column
            compare_fields = ["asset_path"]
            if sel_txt:
                compare_fields.append(sel_txt)
            if prep.selected_speaker_column:
                compare_fields.append("speaker_id")
            if sel_lbl:
                compare_fields.append(sel_lbl)

            if clean_payload:
                cprep = None
                try:
                    cprep = ingest_audio_bundle(
                        clean_payload,
                        dataset_mode="multimodal",
                        selected_audio_column=cfg.get("audio_column") or prep.selected_audio_column,
                        selected_transcript_column=cfg.get("text_column") or sel_txt,
                        selected_speaker_column=cfg.get("speaker_column") or prep.selected_speaker_column,
                        selected_label_column=cfg.get("label_column") or sel_lbl,
                    )
                    clean_ref_items = _audio_items_from_prep(cprep)
                except Exception:
                    clean_ref_items = None
                finally:
                    if cprep is not None:
                        delete_audio_bundle(cprep.bundle_id)
        else:
            prep = ingest_image_bundle(
                files_payload,
                dataset_mode="multimodal",
                selected_image_column=cfg.get("image_column") or selection.recommended_image_column,
                selected_text_column=cfg.get("text_column") or selection.recommended_text_column,
                selected_label_column=cfg.get("label_column") or selection.recommended_label_column,
            )
            try:
                with track_pipeline_resources() as res:
                    out = run_multimodal_detection_pipeline(
                        preprocessed=prep,
                        config=cfg,
                        progress_callback=progress_callback,
                    )
            finally:
                delete_image_bundle(prep.bundle_id)

            corrupted_items = _image_items_from_prep(prep)
            sel_txt = prep.selected_text_column
            sel_lbl = prep.selected_label_column
            compare_fields = ["asset_path"]
            if sel_txt:
                compare_fields.append(sel_txt)
            if sel_lbl:
                compare_fields.append(sel_lbl)

            if clean_payload:
                cprep = None
                try:
                    cprep = ingest_image_bundle(
                        clean_payload,
                        dataset_mode="multimodal",
                        selected_image_column=cfg.get("image_column") or prep.selected_image_column,
                        selected_text_column=cfg.get("text_column") or sel_txt,
                        selected_label_column=cfg.get("label_column") or sel_lbl,
                    )
                    clean_ref_items = _image_items_from_prep(cprep)
                except Exception:
                    clean_ref_items = None
                finally:
                    if cprep is not None:
                        delete_image_bundle(cprep.bundle_id)

        wall_ms = res["wall_clock_ms"]
        norm_states = normalize_agent_states_map(out.get("agent_states") or {})
        timings_ms = _extract_timings_from_agent_states(norm_states, wall_ms)
        issues = list(out.get("issues") or [])
        failed = [k for k, v in norm_states.items() if v.get("status") == "failed"]

        raw_suggs = list(out.get("correction_suggestions") or [])
        cleaned_items, updated_suggs = _apply_media_safe_auto(
            corrupted_items=corrupted_items,
            suggestions=raw_suggs,
            selected_text_col=sel_txt,
            selected_label_col=sel_lbl,
            auto_apply_mode=auto_apply_mode,
        )

        return AdapterExecutionResult(
            dataset_type="multimodal",
            detected_modalities=selection.detected_modalities,
            pipeline_name=selection.pipeline_name,
            pipeline_agents=selection.pipeline_agents,
            dataset_rows=len(prep.records),
            dataset_columns=len(prep.available_columns) or 1,
            agent_states=norm_states,
            timings_ms=timings_ms,
            peak_memory_mb=res["heap_memory_mb"],
            process_memory_mb=res["process_memory_mb"],
            parallel_wall_time_ms=wall_ms,
            dataset_size_bytes=_payload_size_bytes(files_payload, source_path),
            items_processed=len(prep.records),
            detected_issues=issues,
            correction_suggestions=updated_suggs,
            summary_report=dict(out.get("summary_report") or {}),
            modality_breakdown=_summarize_modalities_from_issues(issues, "multimodal"),
            failed_agents=failed,
            execution_errors=_extract_execution_errors(norm_states),
            corrupted_items=corrupted_items,
            cleaned_items=cleaned_items,
            clean_ref_items=clean_ref_items,
            compare_fields=compare_fields,
        )


_ADAPTER_MAP: Dict[str, BaseEvaluationAdapter] = {
    "tabular": TabularEvaluationAdapter(),
    "text": TextEvaluationAdapter(),
    "conversational": ConversationalEvaluationAdapter(),
    "image": ImageEvaluationAdapter(),
    "audio": AudioEvaluationAdapter(),
    "multimodal": MultimodalEvaluationAdapter(),
}


def get_evaluation_adapter(dataset_type: str) -> BaseEvaluationAdapter:
    adapter = _ADAPTER_MAP.get(dataset_type)
    if adapter is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported dataset type '{dataset_type}' for Evaluation Engine.",
        )
    return adapter
