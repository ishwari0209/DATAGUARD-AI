"""Read-only Phase 3 artifact loader and evaluator for completed DataGuard AI pipeline runs.

Guarantees:
- Evaluates ONLY completed runs across Tabular, Text, Conversational, Image, Audio, and Multimodal pipelines.
- NEVER re-executes detection/correction agents.
- NEVER generates new correction suggestions.
- NEVER auto-applies corrections or creates a CleanedDatasetExport during evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.agents.supervisor_agent import initial_agent_states
from app.evaluation.adapters import (
    AUDIO_AGENT_NAMES,
    AUDIO_MULTIMODAL_AGENT_NAMES,
    CONVERSATION_AGENT_NAMES,
    IMAGE_AGENT_NAMES,
    MULTIMODAL_AGENT_NAMES,
    TEXT_AGENT_NAMES,
    _audio_items_from_prep,
    _conv_items_from_prep,
    _image_items_from_prep,
    _payload_size_bytes,
    _summarize_modalities_from_issues,
    _text_items_from_prep,
    normalize_agent_states_map,
)
from app.evaluation.efficiency_metrics import build_efficiency_result
from app.models.analysis import (
    AgentFinding,
    AnalysisRun,
    CleanedDatasetExport,
    CorrectionSuggestion,
    DataQualityScore,
)
from app.models.audio_dataset import (
    AudioAnalysisRun,
    AudioCleanedExport,
    AudioCorrectionSuggestion,
    AudioDataset,
    AudioQualityIssue,
    AudioRecord,
)
from app.models.conversation_dataset import (
    ConversationAnalysisRun,
    ConversationCleanedExport,
    ConversationCorrectionSuggestion,
    ConversationDataset,
    ConversationQualityIssue,
)
from app.models.dataset import Dataset
from app.models.evaluation import EvaluationBenchmark
from app.models.image_dataset import (
    ImageAnalysisRun,
    ImageCleanedExport,
    ImageCorrectionSuggestion,
    ImageDataset,
    ImageQualityIssue,
    ImageRecord,
)
from app.models.text_dataset import (
    TextAnalysisRun,
    TextCleanedExport,
    TextCorrectionSuggestion,
    TextDataset,
    TextQualityIssue,
)
from app.services.analysis_service import read_full_dataset_from_disk
from app.services.audio_preprocessing import ingest_audio_bundle
from app.services.conversation_preprocessing import preprocess_conversation_bytes
from app.services.file_service import (
    delete_audio_bundle,
    delete_image_bundle,
    resolve_safe_cleaned_path,
    resolve_safe_conversation_path,
    resolve_safe_file_path,
    resolve_safe_text_path,
)
from app.services.image_preprocessing import ingest_image_bundle
from app.services.text_preprocessing import preprocess_text_bytes


def list_completed_pipeline_runs(
    user_id: int,
    db: Session,
    dataset_type: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """List completed pipeline runs and their existing non-reverted cleaned exports for evaluation selection."""
    req_type = dataset_type.strip().lower() if dataset_type else None
    out: List[Dict[str, Any]] = []

    # 1. Tabular runs
    if req_type in (None, "tabular"):
        tab_rows = (
            db.query(AnalysisRun, Dataset)
            .join(Dataset, AnalysisRun.dataset_id == Dataset.id)
            .filter(AnalysisRun.user_id == user_id, AnalysisRun.status == "completed")
            .order_by(desc(AnalysisRun.completed_at), desc(AnalysisRun.id))
            .all()
        )
        for run, ds in tab_rows:
            exps = (
                db.query(CleanedDatasetExport)
                .filter(
                    CleanedDatasetExport.analysis_run_id == run.id,
                    CleanedDatasetExport.user_id == user_id,
                )
                .order_by(desc(CleanedDatasetExport.id))
                .all()
            )
            sr = dict(run.summary_report or {})
            exec_meta = sr.get("execution_metrics") or {}
            out.append(
                {
                    "uid": f"tabular:{run.id}",
                    "analysis_run_id": run.id,
                    "dataset_id": ds.id,
                    "dataset_type": "tabular",
                    "dataset_name": ds.filename,
                    "dataset_version": run.dataset_version,
                    "total_rows": ds.total_rows,
                    "total_columns": ds.total_columns,
                    "total_issues": int(run.total_issues or 0),
                    "has_execution_metrics": bool(
                        exec_meta.get("wall_clock_ms") or sr.get("duration_ms") or (run.completed_at and run.started_at)
                    ),
                    "completed_at": run.completed_at,
                    "created_at": run.created_at,
                    "cleaned_exports": [
                        {
                            "id": e.id,
                            "filename": e.filename,
                            "file_type": e.file_type,
                            "total_rows": e.total_rows,
                            "applied_corrections_count": e.applied_corrections_count,
                            "created_at": e.created_at,
                        }
                        for e in exps
                    ],
                }
            )

    # 2. Text runs
    if req_type in (None, "text"):
        txt_rows = (
            db.query(TextAnalysisRun, TextDataset)
            .join(TextDataset, TextAnalysisRun.text_dataset_id == TextDataset.id)
            .filter(TextAnalysisRun.user_id == user_id, TextAnalysisRun.status == "completed")
            .order_by(desc(TextAnalysisRun.completed_at), desc(TextAnalysisRun.id))
            .all()
        )
        for run, ds in txt_rows:
            exps = (
                db.query(TextCleanedExport)
                .filter(
                    TextCleanedExport.text_analysis_run_id == run.id,
                    TextCleanedExport.user_id == user_id,
                    TextCleanedExport.is_reverted.is_(False),
                )
                .order_by(desc(TextCleanedExport.id))
                .all()
            )
            sr = dict(run.summary_report or {})
            exec_meta = sr.get("execution_metrics") or {}
            out.append(
                {
                    "uid": f"text:{run.id}",
                    "analysis_run_id": run.id,
                    "dataset_id": ds.id,
                    "dataset_type": "text",
                    "dataset_name": ds.filename,
                    "dataset_version": None,
                    "total_rows": int(run.total_records or ds.total_records or 0),
                    "total_columns": len(ds.available_columns or []) or 1,
                    "total_issues": int(run.total_issues or 0),
                    "has_execution_metrics": bool(
                        exec_meta.get("wall_clock_ms") or sr.get("duration_ms") or (run.completed_at and run.started_at)
                    ),
                    "completed_at": run.completed_at,
                    "created_at": run.created_at,
                    "cleaned_exports": [
                        {
                            "id": e.id,
                            "filename": e.filename,
                            "file_type": e.file_type,
                            "total_rows": e.total_records,
                            "applied_corrections_count": e.applied_corrections_count,
                            "created_at": e.created_at,
                        }
                        for e in exps
                    ],
                }
            )

    # 3. Conversational runs
    if req_type in (None, "conversational"):
        conv_rows = (
            db.query(ConversationAnalysisRun, ConversationDataset)
            .join(ConversationDataset, ConversationAnalysisRun.conversation_dataset_id == ConversationDataset.id)
            .filter(ConversationAnalysisRun.user_id == user_id, ConversationAnalysisRun.status == "completed")
            .order_by(desc(ConversationAnalysisRun.completed_at), desc(ConversationAnalysisRun.id))
            .all()
        )
        for run, ds in conv_rows:
            exps = (
                db.query(ConversationCleanedExport)
                .filter(
                    ConversationCleanedExport.conversation_analysis_run_id == run.id,
                    ConversationCleanedExport.user_id == user_id,
                    ConversationCleanedExport.is_reverted.is_(False),
                )
                .order_by(desc(ConversationCleanedExport.id))
                .all()
            )
            sr = dict(run.summary_report or {})
            exec_meta = sr.get("execution_metrics") or {}
            out.append(
                {
                    "uid": f"conversational:{run.id}",
                    "analysis_run_id": run.id,
                    "dataset_id": ds.id,
                    "dataset_type": "conversational",
                    "dataset_name": ds.filename,
                    "dataset_version": None,
                    "total_rows": int(run.total_records or ds.total_records or 0),
                    "total_columns": len(ds.available_columns or []) or 1,
                    "total_issues": int(run.total_issues or 0),
                    "has_execution_metrics": bool(
                        exec_meta.get("wall_clock_ms") or sr.get("duration_ms") or (run.completed_at and run.started_at)
                    ),
                    "completed_at": run.completed_at,
                    "created_at": run.created_at,
                    "cleaned_exports": [
                        {
                            "id": e.id,
                            "filename": e.filename,
                            "file_type": e.file_type,
                            "total_rows": e.total_records,
                            "applied_corrections_count": e.applied_corrections_count,
                            "created_at": e.created_at,
                        }
                        for e in exps
                    ],
                }
            )

    # 4. Image & Image-Multimodal runs
    if req_type in (None, "image", "multimodal"):
        img_rows = (
            db.query(ImageAnalysisRun, ImageDataset)
            .join(ImageDataset, ImageAnalysisRun.image_dataset_id == ImageDataset.id)
            .filter(ImageAnalysisRun.user_id == user_id, ImageAnalysisRun.status == "completed")
            .order_by(desc(ImageAnalysisRun.completed_at), desc(ImageAnalysisRun.id))
            .all()
        )
        for run, ds in img_rows:
            resolved = "multimodal" if ds.dataset_mode == "multimodal" else "image"
            if req_type and resolved != req_type:
                continue
            exps = (
                db.query(ImageCleanedExport)
                .filter(
                    ImageCleanedExport.image_analysis_run_id == run.id,
                    ImageCleanedExport.user_id == user_id,
                    ImageCleanedExport.is_reverted.is_(False),
                )
                .order_by(desc(ImageCleanedExport.id))
                .all()
            )
            sr = dict(run.summary_report or {})
            exec_meta = sr.get("execution_metrics") or {}
            out.append(
                {
                    "uid": f"{resolved}:image:{run.id}",
                    "analysis_run_id": run.id,
                    "dataset_id": ds.id,
                    "dataset_type": resolved,
                    "dataset_name": ds.filename,
                    "dataset_version": ds.dataset_mode,
                    "total_rows": int(run.total_records or ds.total_records or 0),
                    "total_columns": len(ds.available_columns or []) or 1,
                    "total_issues": int(run.total_issues or 0),
                    "has_execution_metrics": bool(
                        exec_meta.get("wall_clock_ms") or sr.get("duration_ms") or (run.completed_at and run.started_at)
                    ),
                    "completed_at": run.completed_at,
                    "created_at": run.created_at,
                    "cleaned_exports": [
                        {
                            "id": e.id,
                            "filename": e.filename,
                            "file_type": e.file_type,
                            "total_rows": e.total_records,
                            "applied_corrections_count": e.applied_corrections_count,
                            "created_at": e.created_at,
                        }
                        for e in exps
                    ],
                }
            )

    # 5. Audio & Audio-Multimodal runs
    if req_type in (None, "audio", "multimodal"):
        aud_rows = (
            db.query(AudioAnalysisRun, AudioDataset)
            .join(AudioDataset, AudioAnalysisRun.audio_dataset_id == AudioDataset.id)
            .filter(AudioAnalysisRun.user_id == user_id, AudioAnalysisRun.status == "completed")
            .order_by(desc(AudioAnalysisRun.completed_at), desc(AudioAnalysisRun.id))
            .all()
        )
        for run, ds in aud_rows:
            resolved = "multimodal" if ds.dataset_mode == "multimodal" else "audio"
            if req_type and resolved != req_type:
                continue
            exps = (
                db.query(AudioCleanedExport)
                .filter(
                    AudioCleanedExport.audio_analysis_run_id == run.id,
                    AudioCleanedExport.user_id == user_id,
                    AudioCleanedExport.is_reverted.is_(False),
                )
                .order_by(desc(AudioCleanedExport.id))
                .all()
            )
            sr = dict(run.summary_report or {})
            exec_meta = sr.get("execution_metrics") or {}
            out.append(
                {
                    "uid": f"{resolved}:audio:{run.id}",
                    "analysis_run_id": run.id,
                    "dataset_id": ds.id,
                    "dataset_type": resolved,
                    "dataset_name": ds.filename,
                    "dataset_version": ds.dataset_mode,
                    "total_rows": int(run.total_records or ds.total_records or 0),
                    "total_columns": len(ds.available_columns or []) or 1,
                    "total_issues": int(run.total_issues or 0),
                    "has_execution_metrics": bool(
                        exec_meta.get("wall_clock_ms") or sr.get("duration_ms") or (run.completed_at and run.started_at)
                    ),
                    "completed_at": run.completed_at,
                    "created_at": run.created_at,
                    "cleaned_exports": [
                        {
                            "id": e.id,
                            "filename": e.filename,
                            "file_type": e.file_type,
                            "total_rows": e.total_records,
                            "applied_corrections_count": e.applied_corrections_count,
                            "created_at": e.created_at,
                        }
                        for e in exps
                    ],
                }
            )

    def _sort_key(item: Dict[str, Any]) -> Tuple[float, int]:
        dt = item.get("completed_at") or item.get("created_at")
        ts = dt.timestamp() if dt is not None else 0.0
        return (ts, int(item.get("analysis_run_id") or 0))

    out.sort(key=_sort_key, reverse=True)
    return out


def _extract_persisted_efficiency(
    *,
    run: Any,
    dataset_rows: int,
    dataset_columns: int,
    dataset_size_bytes: Optional[int],
    errors_detected: int,
    corrections_suggested: int,
    corrections_applied: int,
    agent_states: Dict[str, Dict[str, Any]],
    historical_points: List[Dict[str, Any]],
    limitations: List[str],
) -> Dict[str, Any]:
    """Build EfficiencyEvaluationResult strictly from persisted pipeline telemetry without rerunning."""
    sr = dict(getattr(run, "summary_report", None) or {})
    exec_meta = sr.get("execution_metrics") or {}

    timings_ms: Dict[str, float] = {}
    for k, st in (agent_states or {}).items():
        dur = st.get("duration_ms")
        if dur is not None:
            try:
                timings_ms[k] = round(float(dur), 3)
            except (TypeError, ValueError):
                pass

    wall_ms: Optional[float] = None
    if exec_meta.get("wall_clock_ms") is not None:
        wall_ms = round(float(exec_meta["wall_clock_ms"]), 3)
    elif sr.get("duration_ms") is not None:
        wall_ms = round(float(sr["duration_ms"]), 3)
    elif getattr(run, "completed_at", None) is not None and getattr(run, "started_at", None) is not None:
        delta_ms = (run.completed_at - run.started_at).total_seconds() * 1000.0
        if delta_ms >= 0:
            wall_ms = round(delta_ms, 3)

    heap_mb = exec_meta.get("heap_memory_mb")
    rss_mb = exec_meta.get("process_memory_mb")
    if heap_mb is None or rss_mb is None:
        limitations.append(
            "Memory telemetry (Python heap / process RSS) was not persisted for this pipeline run and is reported as unavailable."
        )

    failed_agents = [k for k, v in agent_states.items() if v.get("status") == "failed" or v.get("error")]
    execution_errors = [
        {"agent": k, "error": str(v.get("error") or "Agent failed")}
        for k, v in agent_states.items()
        if v.get("status") == "failed" or v.get("error")
    ]
    has_telemetry = bool((wall_ms is not None and wall_ms >= 0) or timings_ms)
    if not has_telemetry:
        limitations.append(
            "Pipeline execution timing was unavailable in stored run records; no synthetic timings were fabricated."
        )

    return build_efficiency_result(
        dataset_rows=dataset_rows,
        dataset_columns=dataset_columns,
        timings_ms=timings_ms,
        peak_memory_mb=heap_mb,
        errors_detected=errors_detected,
        corrections_suggested=corrections_suggested,
        corrections_applied=corrections_applied,
        measured_live=False,
        historical_points=historical_points,
        process_memory_mb=rss_mb,
        parallel_wall_time_ms=wall_ms,
        dataset_size_bytes=dataset_size_bytes,
        items_processed=dataset_rows,
        failed_agents=failed_agents,
        execution_errors=execution_errors,
        telemetry_available=has_telemetry,
        telemetry_source="persisted_run",
        telemetry_reason=(
            None
            if has_telemetry
            else "Persisted execution timing and resource telemetry were unavailable for this historical run."
        ),
    )


def _reconstruct_tabular_reports(
    findings: List[AgentFinding],
    suggestions: List[CorrectionSuggestion],
    df_columns: List[str],
) -> Dict[str, Any]:
    """Reconstruct tabular detection reports from persisted AgentFinding + CorrectionSuggestion rows only."""
    missing_rows_by_col: Dict[str, Set[int]] = {}
    dup_groups_by_key: Dict[str, Dict[str, Any]] = {}
    invalid_cells_seen: Set[Tuple[int, str]] = set()
    invalid_findings: List[Dict[str, Any]] = []
    anomaly_cells_seen: Set[Tuple[int, str]] = set()
    anomalies: List[Dict[str, Any]] = []
    fmt_findings_raw: List[Dict[str, Any]] = []
    fmt_suggestions_raw: List[Dict[str, Any]] = []

    for f in findings:
        det = dict(f.details or {})
        rnums = [int(r) for r in (det.get("row_numbers") or []) if r is not None]
        if not rnums and f.row_number is not None:
            rnums = [int(f.row_number)]

        if f.agent_name == "missing_value" and f.column_name:
            missing_rows_by_col.setdefault(f.column_name, set()).update(rnums)
        elif f.agent_name == "invalid_value" and f.column_name:
            vcat = det.get("validation_category") or "invalid_value"
            for r in rnums:
                key = (r, str(f.column_name))
                if key not in invalid_cells_seen:
                    invalid_cells_seen.add(key)
                    invalid_findings.append(
                        {
                            "row_number": r,
                            "column_name": str(f.column_name),
                            "validation_category": vcat,
                        }
                    )
        elif f.agent_name == "anomaly" and f.column_name:
            for r in rnums:
                key = (r, str(f.column_name))
                if key not in anomaly_cells_seen:
                    anomaly_cells_seen.add(key)
                    anomalies.append(
                        {
                            "row_number": r,
                            "column_name": str(f.column_name),
                            "observed_value": f.observed_value,
                        }
                    )
        elif f.agent_name == "data_correction" and f.column_name:
            fmt_findings_raw.append(
                {
                    "agent_name": f.agent_name,
                    "issue_type": f.issue_type,
                    "column_name": f.column_name,
                    "row_number": f.row_number,
                    "details": det,
                }
            )
        elif f.agent_name == "duplicate":
            # Defer to suggestions first; keep raw findings only as fallback for uncovered rows
            if isinstance(det.get("groups"), list):
                for idx, g in enumerate(det["groups"]):
                    if isinstance(g, dict) and g.get("row_numbers"):
                        gid = str(g.get("group_id") or f"F-{f.id}-{idx}")
                        dup_groups_by_key.setdefault(
                            f"finding:{gid}",
                            {
                                "group_id": gid,
                                "duplicate_type": g.get("duplicate_type") or "exact_duplicate",
                                "row_numbers": [int(x) for x in g.get("row_numbers") if x is not None],
                                "primary_row": g.get("primary_row"),
                            },
                        )
            elif rnums and f.issue_type == "exact_duplicate":
                gid = f"EXACT-FINDING-{f.id}"
                dup_groups_by_key.setdefault(
                    f"finding:{gid}",
                    {
                        "group_id": gid,
                        "duplicate_type": "exact_duplicate",
                        "row_numbers": rnums,
                        "primary_row": None,
                    },
                )

    sugg_dup_groups: Dict[str, Dict[str, Any]] = {}
    sugg_dup_rows: Set[int] = set()
    for s in suggestions:
        ev = dict(s.evidence or {})
        if s.issue_category == "missing_value" and s.target_column and s.row_number is not None:
            missing_rows_by_col.setdefault(s.target_column, set()).add(int(s.row_number))
        elif s.issue_category == "duplicate":
            row_nums = [int(r) for r in (ev.get("row_numbers") or ([s.row_number] if s.row_number else [])) if r is not None]
            if row_nums:
                gid = str(ev.get("group_id") or f"SUGG-DUP-{tuple(sorted(row_nums))}")
                sugg_dup_groups[gid] = {
                    "group_id": gid,
                    "duplicate_type": ev.get("duplicate_type") or "exact_duplicate",
                    "row_numbers": row_nums,
                    "primary_row": ev.get("primary_row"),
                    "redundant_rows": ev.get("redundant_rows") or [],
                }
                sugg_dup_rows.update(row_nums)
                if s.row_number is not None:
                    sugg_dup_rows.add(int(s.row_number))
        elif s.issue_category == "confirmed_rule_violation" and s.target_column and s.row_number is not None:
            key = (int(s.row_number), str(s.target_column))
            if key not in invalid_cells_seen:
                invalid_cells_seen.add(key)
                invalid_findings.append(
                    {
                        "row_number": int(s.row_number),
                        "column_name": str(s.target_column),
                        "validation_category": ev.get("validation_category") or "invalid_value",
                    }
                )
        elif s.issue_category == "statistical_anomaly" and s.target_column and s.row_number is not None:
            key = (int(s.row_number), str(s.target_column))
            if key not in anomaly_cells_seen:
                anomaly_cells_seen.add(key)
                anomalies.append(
                    {
                        "row_number": int(s.row_number),
                        "column_name": str(s.target_column),
                        "observed_value": s.original_value,
                    }
                )
        elif s.issue_category == "formatting_inconsistency":
            fmt_suggestions_raw.append(
                {
                    "issue_category": s.issue_category,
                    "action_type": s.action_type,
                    "row_number": s.row_number,
                    "target_column": s.target_column,
                }
            )

    missing_report = {
        "column_stats": [
            {
                "column": col,
                "per_row_proposals": {r: {} for r in sorted(rset)},
            }
            for col, rset in missing_rows_by_col.items()
        ],
        "findings": [],
    }
    merged_dup_groups = list(sugg_dup_groups.values())
    for g in dup_groups_by_key.values():
        g_rows = {int(r) for r in (g.get("row_numbers") or []) if r is not None}
        if not (g_rows & sugg_dup_rows):
            merged_dup_groups.append(g)
    duplicate_report = {"duplicate_groups": merged_dup_groups}
    invalid_report = {"invalid_findings": invalid_findings, "available_columns": df_columns}
    anomaly_report = {"anomalies": anomalies}

    return {
        "missing_report": missing_report,
        "duplicate_report": duplicate_report,
        "invalid_report": invalid_report,
        "anomaly_report": anomaly_report,
        "formatting_suggestions": fmt_suggestions_raw,
        "formatting_findings": fmt_findings_raw,
    }


def _resolve_completed_modality(
    *,
    analysis_run_id: int,
    user_id: int,
    db: Session,
    explicit_type: Optional[str],
    bench: Optional[EvaluationBenchmark],
    dataset_id: Optional[int],
    modality_config: Dict[str, Any],
) -> Tuple[str, Optional[str]]:
    """
    Resolve which pipeline table owns `analysis_run_id`.
    Returns (resolved_dataset_type, sub_flavor_for_multimodal).
    """
    candidate_type = explicit_type or (bench.dataset_type if bench else None) or "tabular"
    if candidate_type == "multimodal":
        sub = str(modality_config.get("sub_pipeline") or "").lower()
        bench_mods = set(str(m).lower() for m in (bench.detected_modalities if bench else []) or [])
        if "audio" in sub or "audio" in bench_mods:
            return "multimodal", "audio"
        if "image" in sub or "image" in bench_mods:
            return "multimodal", "image"
        if dataset_id is not None:
            ads = db.query(AudioDataset).filter(AudioDataset.id == dataset_id, AudioDataset.user_id == user_id).first()
            if ads is not None:
                return "multimodal", "audio"
            ids = db.query(ImageDataset).filter(ImageDataset.id == dataset_id, ImageDataset.user_id == user_id).first()
            if ids is not None:
                return "multimodal", "image"
        aud_run = db.query(AudioAnalysisRun).filter(AudioAnalysisRun.id == analysis_run_id, AudioAnalysisRun.user_id == user_id).first()
        img_run = db.query(ImageAnalysisRun).filter(ImageAnalysisRun.id == analysis_run_id, ImageAnalysisRun.user_id == user_id).first()
        if aud_run is not None and img_run is None:
            return "multimodal", "audio"
        if img_run is not None:
            return "multimodal", "image"
        return "multimodal", "image"
    return candidate_type, None


def load_completed_run_artifacts(
    *,
    user_id: int,
    db: Session,
    analysis_run_id: int,
    cleaned_export_id: Optional[int],
    dataset_id: Optional[int],
    source_dataset_type: Optional[str],
    bench: Optional[EvaluationBenchmark],
    modality_config: Dict[str, Any],
    historical_points: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Validate and load all completed pipeline outputs and exports for read-only evaluation.
    Does NOT invoke agents, create suggestions, or modify/apply cleaned exports.
    """
    resolved_type, mm_flavor = _resolve_completed_modality(
        analysis_run_id=analysis_run_id,
        user_id=user_id,
        db=db,
        explicit_type=source_dataset_type,
        bench=bench,
        dataset_id=dataset_id,
        modality_config=modality_config,
    )
    if bench is not None and bench.dataset_type and bench.dataset_type != resolved_type:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Benchmark dataset type '{bench.dataset_type}' is incompatible with "
                f"completed '{resolved_type}' analysis run #{analysis_run_id}."
            ),
        )

    limitations: List[str] = []
    bench_has_gt = bool(bench and bench.has_ground_truth and bench.ground_truth_annotations)
    bench_annotations = list(bench.ground_truth_annotations or []) if bench else []
    bench_ann_source = (bench.annotation_source or "none") if bench else "none"

    clean_ref_path: Optional[Path] = (
        resolve_safe_cleaned_path(bench.clean_stored_filename)
        if False
        else None
    )
    if bench is not None and bench.clean_stored_filename:
        from app.services.file_service import resolve_safe_evaluation_path
        clean_ref_path = resolve_safe_evaluation_path(bench.clean_stored_filename)

    # -------------------------------------------------------------------------
    # TABULAR COMPLETED RUN
    # -------------------------------------------------------------------------
    if resolved_type == "tabular":
        run = db.query(AnalysisRun).filter(AnalysisRun.id == analysis_run_id, AnalysisRun.user_id == user_id).first()
        if run is None:
            raise HTTPException(status_code=404, detail=f"Analysis run #{analysis_run_id} not found.")
        if run.status != "completed":
            raise HTTPException(
                status_code=400,
                detail=f"Only completed analysis runs can be evaluated (run #{run.id} status is '{run.status}').",
            )
        ds = db.query(Dataset).filter(Dataset.id == run.dataset_id, Dataset.user_id == user_id).first()
        if ds is None:
            raise HTTPException(status_code=404, detail="Target tabular dataset not found.")
        if dataset_id is not None and dataset_id != ds.id:
            raise HTTPException(
                status_code=400,
                detail=f"Analysis run #{run.id} belongs to dataset #{ds.id}, not dataset #{dataset_id}.",
            )

        findings = (
            db.query(AgentFinding)
            .filter(AgentFinding.analysis_run_id == run.id)
            .order_by(AgentFinding.id.asc())
            .all()
        )
        suggestions = (
            db.query(CorrectionSuggestion)
            .filter(CorrectionSuggestion.analysis_run_id == run.id)
            .order_by(CorrectionSuggestion.id.asc())
            .all()
        )
        if not run.agent_states and not run.summary_report and not findings:
            raise HTTPException(
                status_code=400,
                detail=f"Required pipeline detection outputs are missing for completed analysis run #{run.id}.",
            )

        export_rec: Optional[CleanedDatasetExport] = None
        if cleaned_export_id is not None:
            export_rec = (
                db.query(CleanedDatasetExport)
                .filter(CleanedDatasetExport.id == cleaned_export_id, CleanedDatasetExport.user_id == user_id)
                .first()
            )
            if export_rec is None:
                raise HTTPException(status_code=404, detail=f"Cleaned dataset export #{cleaned_export_id} not found.")
            if export_rec.analysis_run_id != run.id:
                raise HTTPException(
                    status_code=400,
                    detail=f"Cleaned export #{export_rec.id} belongs to run #{export_rec.analysis_run_id}, not run #{run.id}.",
                )
        else:
            export_rec = (
                db.query(CleanedDatasetExport)
                .filter(CleanedDatasetExport.analysis_run_id == run.id, CleanedDatasetExport.user_id == user_id)
                .order_by(desc(CleanedDatasetExport.id))
                .first()
            )

        orig_path = resolve_safe_file_path(ds.stored_filename)
        if not orig_path.is_file():
            raise HTTPException(status_code=404, detail="Original dataset file could not be read from disk.")
        corrupted_df = read_full_dataset_from_disk(orig_path, ds.file_type).reset_index(drop=True)

        cleaned_df: Optional[pd.DataFrame] = None
        if export_rec is not None:
            exp_path = resolve_safe_cleaned_path(export_rec.stored_filename)
            if not exp_path.is_file():
                raise HTTPException(
                    status_code=404,
                    detail=f"Cleaned dataset export file '{export_rec.filename}' is missing on disk.",
                )
            cleaned_df = read_full_dataset_from_disk(exp_path, export_rec.file_type).reset_index(drop=True)
        else:
            limitations.append(
                "No CleanedDatasetExport exists for this completed analysis run; Correction Accuracy and Preservation reflect uncleaned output."
            )

        clean_ref_df: Optional[pd.DataFrame] = None
        if clean_ref_path is not None and clean_ref_path.is_file() and bench and bench.clean_file_type in {"csv", "xlsx", "xls"}:
            clean_ref_df = read_full_dataset_from_disk(clean_ref_path, bench.clean_file_type).reset_index(drop=True)
            shared_cols = set(str(c) for c in corrupted_df.columns) & set(str(c) for c in clean_ref_df.columns)
            if not shared_cols:
                raise HTTPException(
                    status_code=400,
                    detail="Completed tabular dataset schema has no shared columns with the clean benchmark reference.",
                )

        df_cols = [str(c) for c in corrupted_df.columns]
        reports = _reconstruct_tabular_reports(findings, suggestions, df_cols)
        sugg_dicts = [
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
            for s in suggestions
        ]

        norm_states = normalize_agent_states_map(run.agent_states or {})
        applied_cnt = sum(1 for s in sugg_dicts if s["status"] == "applied")
        eff = _extract_persisted_efficiency(
            run=run,
            dataset_rows=int(corrupted_df.shape[0]),
            dataset_columns=int(corrupted_df.shape[1]),
            dataset_size_bytes=int(ds.file_size or _payload_size_bytes(None, orig_path)),
            errors_detected=int(run.total_issues or len(findings)),
            corrections_suggested=len(sugg_dicts),
            corrections_applied=applied_cnt,
            agent_states=norm_states,
            historical_points=historical_points,
            limitations=limitations,
        )

        return {
            "evaluation_mode": "completed_run",
            "dataset_type": "tabular",
            "detected_modalities": ["tabular"],
            "pipeline_name": "Tabular Quality Detection Pipeline",
            "pipeline_agents": list(initial_agent_states().keys()),
            "dataset_name": ds.filename,
            "dataset_id": ds.id,
            "source_dataset_id": ds.id,
            "source_dataset_type": "tabular",
            "analysis_run_id": run.id,
            "cleaned_export_id": export_rec.id if export_rec else None,
            "source_analysis_run_id": run.id,
            "source_cleaned_export_id": export_rec.id if export_rec else None,
            "dataset_rows": int(corrupted_df.shape[0]),
            "dataset_columns": int(corrupted_df.shape[1]),
            "has_ground_truth": bench_has_gt,
            "annotations": bench_annotations,
            "annotation_source": bench_ann_source,
            "agent_states": norm_states,
            "efficiency_metrics": eff,
            "tabular_data": {
                **reports,
                "corrupted_df": corrupted_df,
                "cleaned_df": cleaned_df,
                "clean_ref_df": clean_ref_df,
                "suggestions": sugg_dicts,
            },
            "unified_data": None,
            "summary_report": dict(run.summary_report or {}),
            "modality_breakdown": {"tabular": int(run.total_issues or len(findings))},
            "limitations": limitations,
        }

    # -------------------------------------------------------------------------
    # TEXT COMPLETED RUN
    # -------------------------------------------------------------------------
    if resolved_type == "text":
        run = db.query(TextAnalysisRun).filter(TextAnalysisRun.id == analysis_run_id, TextAnalysisRun.user_id == user_id).first()
        if run is None:
            raise HTTPException(status_code=404, detail=f"Text analysis run #{analysis_run_id} not found.")
        if run.status != "completed":
            raise HTTPException(status_code=400, detail=f"Only completed text runs can be evaluated (status='{run.status}').")
        ds = db.query(TextDataset).filter(TextDataset.id == run.text_dataset_id, TextDataset.user_id == user_id).first()
        if ds is None:
            raise HTTPException(status_code=404, detail="Target text dataset not found.")
        if dataset_id is not None and dataset_id != ds.id:
            raise HTTPException(status_code=400, detail=f"Text run #{run.id} belongs to dataset #{ds.id}, not #{dataset_id}.")

        issues_rows = db.query(TextQualityIssue).filter(TextQualityIssue.text_analysis_run_id == run.id).all()
        suggs_rows = db.query(TextCorrectionSuggestion).filter(TextCorrectionSuggestion.text_analysis_run_id == run.id).order_by(TextCorrectionSuggestion.id.asc()).all()
        if not run.agent_states and not run.summary_report and not issues_rows:
            raise HTTPException(status_code=400, detail=f"Required pipeline outputs are missing for text run #{run.id}.")

        exp_rec: Optional[TextCleanedExport] = None
        if cleaned_export_id is not None:
            exp_rec = db.query(TextCleanedExport).filter(TextCleanedExport.id == cleaned_export_id, TextCleanedExport.user_id == user_id).first()
            if exp_rec is None:
                raise HTTPException(status_code=404, detail=f"Text cleaned export #{cleaned_export_id} not found.")
            if exp_rec.text_analysis_run_id != run.id or exp_rec.is_reverted:
                raise HTTPException(status_code=400, detail="Text cleaned export is invalid or reverted for this run.")
        else:
            exp_rec = (
                db.query(TextCleanedExport)
                .filter(TextCleanedExport.text_analysis_run_id == run.id, TextCleanedExport.user_id == user_id, TextCleanedExport.is_reverted.is_(False))
                .order_by(desc(TextCleanedExport.id))
                .first()
            )

        orig_path = resolve_safe_text_path(ds.stored_filename)
        if not orig_path.is_file():
            raise HTTPException(status_code=404, detail="Original text dataset file missing on disk.")
        prep = preprocess_text_bytes(orig_path.read_bytes(), ds.file_type, selected_text_column=run.text_column, selected_label_column=run.label_column)
        corrupted_items = _text_items_from_prep(prep)

        cleaned_items: Optional[List[Dict[str, Any]]] = None
        if exp_rec is not None:
            ep = resolve_safe_cleaned_path(exp_rec.stored_filename)
            if not ep.is_file():
                raise HTTPException(status_code=404, detail="Text cleaned export file missing on disk.")
            cprep = preprocess_text_bytes(ep.read_bytes(), exp_rec.file_type, selected_text_column=run.text_column, selected_label_column=run.label_column)
            cleaned_items = _text_items_from_prep(cprep)
        else:
            limitations.append("No active TextCleanedExport exists for this run; Correction Accuracy and Preservation reflect uncleaned data.")

        clean_ref_items: Optional[List[Dict[str, Any]]] = None
        if clean_ref_path is not None and clean_ref_path.is_file() and bench and bench.clean_file_type:
            rprep = preprocess_text_bytes(clean_ref_path.read_bytes(), bench.clean_file_type, selected_text_column=run.text_column, selected_label_column=run.label_column)
            clean_ref_items = _text_items_from_prep(rprep)

        detected_issues = [
            {
                "agent_name": i.agent_name,
                "issue_category": i.issue_category,
                "issue_type": i.issue_type,
                "severity": i.severity,
                "record_id": i.record_id,
                "row_number": i.row_number,
                "field_name": i.field_name,
            }
            for i in issues_rows
        ]
        sugg_dicts = [
            {
                "id": s.id,
                "agent_name": s.agent_name,
                "issue_category": s.issue_category,
                "issue_type": s.issue_type,
                "record_id": s.record_id,
                "row_number": s.row_number,
                "field_name": s.field_name,
                "original_text": s.original_text,
                "suggested_text": s.suggested_text,
                "edited_text": s.edited_text,
                "recommended_action": s.recommended_action,
                "requires_manual_review": s.requires_manual_review,
                "status": s.status,
                "evidence": dict(s.evidence or {}),
            }
            for s in suggs_rows
        ]
        norm_states = normalize_agent_states_map(run.agent_states or {})
        eff = _extract_persisted_efficiency(
            run=run,
            dataset_rows=len(prep.records),
            dataset_columns=len(prep.available_columns) or 1,
            dataset_size_bytes=int(ds.file_size or 0),
            errors_detected=len(detected_issues),
            corrections_suggested=len(sugg_dicts),
            corrections_applied=sum(1 for s in sugg_dicts if s["status"] == "applied"),
            agent_states=norm_states,
            historical_points=historical_points,
            limitations=limitations,
        )
        compare_fields = [run.text_column or "text"]
        if run.label_column:
            compare_fields.append(run.label_column)

        return {
            "evaluation_mode": "completed_run",
            "dataset_type": "text",
            "detected_modalities": ["text"],
            "pipeline_name": "Text Quality Detection Pipeline",
            "pipeline_agents": list(TEXT_AGENT_NAMES),
            "dataset_name": ds.filename,
            "dataset_id": None,
            "source_dataset_id": ds.id,
            "source_dataset_type": "text",
            "analysis_run_id": None,
            "cleaned_export_id": None,
            "source_analysis_run_id": run.id,
            "source_cleaned_export_id": exp_rec.id if exp_rec else None,
            "dataset_rows": len(prep.records),
            "dataset_columns": len(prep.available_columns) or 1,
            "has_ground_truth": bench_has_gt,
            "annotations": bench_annotations,
            "annotation_source": bench_ann_source,
            "agent_states": norm_states,
            "efficiency_metrics": eff,
            "tabular_data": None,
            "unified_data": {
                "detected_issues": detected_issues,
                "suggestions": sugg_dicts,
                "corrupted_items": corrupted_items,
                "cleaned_items": cleaned_items,
                "clean_ref_items": clean_ref_items,
                "compare_fields": compare_fields,
            },
            "summary_report": dict(run.summary_report or {}),
            "modality_breakdown": {"text": len(detected_issues)},
            "limitations": limitations,
        }

    # -------------------------------------------------------------------------
    # CONVERSATIONAL COMPLETED RUN
    # -------------------------------------------------------------------------
    if resolved_type == "conversational":
        run = db.query(ConversationAnalysisRun).filter(ConversationAnalysisRun.id == analysis_run_id, ConversationAnalysisRun.user_id == user_id).first()
        if run is None:
            raise HTTPException(status_code=404, detail=f"Conversational analysis run #{analysis_run_id} not found.")
        if run.status != "completed":
            raise HTTPException(status_code=400, detail=f"Only completed conversational runs can be evaluated (status='{run.status}').")
        ds = db.query(ConversationDataset).filter(ConversationDataset.id == run.conversation_dataset_id, ConversationDataset.user_id == user_id).first()
        if ds is None:
            raise HTTPException(status_code=404, detail="Target conversational dataset not found.")
        if dataset_id is not None and dataset_id != ds.id:
            raise HTTPException(status_code=400, detail=f"Conversational run #{run.id} belongs to dataset #{ds.id}, not #{dataset_id}.")

        issues_rows = db.query(ConversationQualityIssue).filter(ConversationQualityIssue.conversation_analysis_run_id == run.id).all()
        suggs_rows = db.query(ConversationCorrectionSuggestion).filter(ConversationCorrectionSuggestion.conversation_analysis_run_id == run.id).order_by(ConversationCorrectionSuggestion.id.asc()).all()
        if not run.agent_states and not run.summary_report and not issues_rows:
            raise HTTPException(status_code=400, detail=f"Required pipeline outputs are missing for conversational run #{run.id}.")

        exp_rec: Optional[ConversationCleanedExport] = None
        if cleaned_export_id is not None:
            exp_rec = db.query(ConversationCleanedExport).filter(ConversationCleanedExport.id == cleaned_export_id, ConversationCleanedExport.user_id == user_id).first()
            if exp_rec is None:
                raise HTTPException(status_code=404, detail=f"Conversational cleaned export #{cleaned_export_id} not found.")
            if exp_rec.conversation_analysis_run_id != run.id or exp_rec.is_reverted:
                raise HTTPException(status_code=400, detail="Conversational cleaned export is invalid or reverted for this run.")
        else:
            exp_rec = (
                db.query(ConversationCleanedExport)
                .filter(ConversationCleanedExport.conversation_analysis_run_id == run.id, ConversationCleanedExport.user_id == user_id, ConversationCleanedExport.is_reverted.is_(False))
                .order_by(desc(ConversationCleanedExport.id))
                .first()
            )

        orig_path = resolve_safe_conversation_path(ds.stored_filename)
        if not orig_path.is_file():
            raise HTTPException(status_code=404, detail="Original conversational dataset file missing on disk.")
        prep = preprocess_conversation_bytes(
            orig_path.read_bytes(),
            ds.file_type,
            selected_conversation_column=run.conversation_column,
            selected_turn_column=run.turn_column,
            selected_speaker_column=run.speaker_column,
            selected_message_column=run.message_column,
            selected_timestamp_column=run.timestamp_column,
        )
        corrupted_items = _conv_items_from_prep(prep)

        cleaned_items: Optional[List[Dict[str, Any]]] = None
        if exp_rec is not None:
            ep = resolve_safe_cleaned_path(exp_rec.stored_filename)
            if not ep.is_file():
                raise HTTPException(status_code=404, detail="Conversational cleaned export file missing on disk.")
            cprep = preprocess_conversation_bytes(
                ep.read_bytes(),
                exp_rec.file_type,
                selected_conversation_column=run.conversation_column,
                selected_turn_column=run.turn_column,
                selected_speaker_column=run.speaker_column,
                selected_message_column=run.message_column,
                selected_timestamp_column=run.timestamp_column,
            )
            cleaned_items = _conv_items_from_prep(cprep)
        else:
            limitations.append("No active ConversationCleanedExport exists for this run; Correction Accuracy and Preservation reflect uncleaned data.")

        clean_ref_items: Optional[List[Dict[str, Any]]] = None
        if clean_ref_path is not None and clean_ref_path.is_file() and bench and bench.clean_file_type:
            rprep = preprocess_conversation_bytes(
                clean_ref_path.read_bytes(),
                bench.clean_file_type,
                selected_conversation_column=run.conversation_column,
                selected_turn_column=run.turn_column,
                selected_speaker_column=run.speaker_column,
                selected_message_column=run.message_column,
                selected_timestamp_column=run.timestamp_column,
            )
            clean_ref_items = _conv_items_from_prep(rprep)

        detected_issues = [
            {
                "agent_name": i.agent_name,
                "issue_category": i.issue_category,
                "issue_type": i.issue_type,
                "severity": i.severity,
                "conversation_id": i.conversation_id,
                "record_id": i.record_id,
                "row_number": i.row_number,
                "turn_number": i.turn_number,
                "speaker_role": i.speaker_role,
                "field_name": i.field_name,
            }
            for i in issues_rows
        ]
        sugg_dicts = [
            {
                "id": s.id,
                "agent_name": s.agent_name,
                "issue_category": s.issue_category,
                "issue_type": s.issue_type,
                "conversation_id": s.conversation_id,
                "record_id": s.record_id,
                "row_number": s.row_number,
                "field_name": s.field_name,
                "original_value": s.original_value,
                "suggested_value": s.suggested_value,
                "edited_value": s.edited_value,
                "recommended_action": s.recommended_action,
                "requires_manual_review": s.requires_manual_review,
                "status": s.status,
                "evidence": dict(s.evidence or {}),
            }
            for s in suggs_rows
        ]
        norm_states = normalize_agent_states_map(run.agent_states or {})
        eff = _extract_persisted_efficiency(
            run=run,
            dataset_rows=len(prep.records),
            dataset_columns=len(prep.available_columns) or 1,
            dataset_size_bytes=int(ds.file_size or 0),
            errors_detected=len(detected_issues),
            corrections_suggested=len(sugg_dicts),
            corrections_applied=sum(1 for s in sugg_dicts if s["status"] == "applied"),
            agent_states=norm_states,
            historical_points=historical_points,
            limitations=limitations,
        )
        compare_fields = ["message", "speaker_role", "turn_number", "conversation_id", "timestamp"]

        return {
            "evaluation_mode": "completed_run",
            "dataset_type": "conversational",
            "detected_modalities": ["conversational"],
            "pipeline_name": "Conversational Quality Detection Pipeline",
            "pipeline_agents": list(CONVERSATION_AGENT_NAMES),
            "dataset_name": ds.filename,
            "dataset_id": None,
            "source_dataset_id": ds.id,
            "source_dataset_type": "conversational",
            "analysis_run_id": None,
            "cleaned_export_id": None,
            "source_analysis_run_id": run.id,
            "source_cleaned_export_id": exp_rec.id if exp_rec else None,
            "dataset_rows": len(prep.records),
            "dataset_columns": len(prep.available_columns) or 1,
            "has_ground_truth": bench_has_gt,
            "annotations": bench_annotations,
            "annotation_source": bench_ann_source,
            "agent_states": norm_states,
            "efficiency_metrics": eff,
            "tabular_data": None,
            "unified_data": {
                "detected_issues": detected_issues,
                "suggestions": sugg_dicts,
                "corrupted_items": corrupted_items,
                "cleaned_items": cleaned_items,
                "clean_ref_items": clean_ref_items,
                "compare_fields": compare_fields,
            },
            "summary_report": dict(run.summary_report or {}),
            "modality_breakdown": {"conversational": len(detected_issues)},
            "limitations": limitations,
        }

    # -------------------------------------------------------------------------
    # IMAGE & IMAGE-MULTIMODAL COMPLETED RUN
    # -------------------------------------------------------------------------
    if resolved_type == "image" or (resolved_type == "multimodal" and mm_flavor == "image"):
        run = db.query(ImageAnalysisRun).filter(ImageAnalysisRun.id == analysis_run_id, ImageAnalysisRun.user_id == user_id).first()
        if run is None:
            raise HTTPException(status_code=404, detail=f"Image/Multimodal analysis run #{analysis_run_id} not found.")
        if run.status != "completed":
            raise HTTPException(status_code=400, detail=f"Only completed image/multimodal runs can be evaluated (status='{run.status}').")
        ds = db.query(ImageDataset).filter(ImageDataset.id == run.image_dataset_id, ImageDataset.user_id == user_id).first()
        if ds is None:
            raise HTTPException(status_code=404, detail="Target image/multimodal dataset not found.")
        if dataset_id is not None and dataset_id != ds.id:
            raise HTTPException(status_code=400, detail=f"Run #{run.id} belongs to dataset #{ds.id}, not #{dataset_id}.")

        issues_rows = db.query(ImageQualityIssue).filter(ImageQualityIssue.image_analysis_run_id == run.id).all()
        suggs_rows = db.query(ImageCorrectionSuggestion).filter(ImageCorrectionSuggestion.image_analysis_run_id == run.id).order_by(ImageCorrectionSuggestion.id.asc()).all()
        if not run.agent_states and not run.summary_report and not issues_rows:
            raise HTTPException(status_code=400, detail=f"Required pipeline outputs are missing for image/multimodal run #{run.id}.")

        records_rows = db.query(ImageRecord).filter(ImageRecord.image_dataset_id == ds.id).order_by(ImageRecord.row_number.asc()).all()
        corrupted_items = [
            {
                **(dict(r.raw_record or {})),
                "record_id": r.record_id,
                "row_number": r.row_number,
                "asset_path": r.relative_path or r.filename,
                "filename": r.filename,
                "sha256_hash": r.sha256_hash,
                "is_readable": bool(r.is_readable),
                "is_corrupted": bool(r.is_corrupted),
                "image_exists": bool(r.image_exists),
                "label": r.label,
                "text": r.text_value,
            }
            for r in records_rows
        ]

        exp_rec: Optional[ImageCleanedExport] = None
        if cleaned_export_id is not None:
            exp_rec = db.query(ImageCleanedExport).filter(ImageCleanedExport.id == cleaned_export_id, ImageCleanedExport.user_id == user_id).first()
            if exp_rec is None:
                raise HTTPException(status_code=404, detail=f"Image cleaned export #{cleaned_export_id} not found.")
            if exp_rec.image_analysis_run_id != run.id or exp_rec.is_reverted:
                raise HTTPException(status_code=400, detail="Image cleaned export is invalid or reverted for this run.")
        else:
            exp_rec = (
                db.query(ImageCleanedExport)
                .filter(ImageCleanedExport.image_analysis_run_id == run.id, ImageCleanedExport.user_id == user_id, ImageCleanedExport.is_reverted.is_(False))
                .order_by(desc(ImageCleanedExport.id))
                .first()
            )

        cleaned_items: Optional[List[Dict[str, Any]]] = None
        if exp_rec is not None:
            ep = resolve_safe_cleaned_path(exp_rec.stored_filename)
            if not ep.is_file():
                raise HTTPException(status_code=404, detail="Image cleaned export ZIP missing on disk.")
            cprep = ingest_image_bundle(
                [(exp_rec.filename, ep.read_bytes())],
                dataset_mode=ds.dataset_mode,
                selected_image_column=run.image_column or ds.selected_image_column,
                selected_text_column=run.text_column or ds.selected_text_column,
                selected_label_column=run.label_column or ds.selected_label_column,
            )
            try:
                cleaned_items = _image_items_from_prep(cprep)
            finally:
                delete_image_bundle(cprep.bundle_id)
        else:
            limitations.append("No active ImageCleanedExport exists for this run; Correction Accuracy and Preservation reflect uncleaned data.")

        clean_ref_items: Optional[List[Dict[str, Any]]] = None
        if clean_ref_path is not None and clean_ref_path.is_file() and bench:
            rprep = ingest_image_bundle(
                [(bench.clean_filename or clean_ref_path.name, clean_ref_path.read_bytes())],
                dataset_mode=ds.dataset_mode,
                selected_image_column=run.image_column or ds.selected_image_column,
                selected_text_column=run.text_column or ds.selected_text_column,
                selected_label_column=run.label_column or ds.selected_label_column,
            )
            try:
                clean_ref_items = _image_items_from_prep(rprep)
            finally:
                delete_image_bundle(rprep.bundle_id)

        actual_dtype = "multimodal" if ds.dataset_mode == "multimodal" else "image"
        detected_mods = ["image", "text"] if actual_dtype == "multimodal" else ["image"]
        detected_issues = [
            {
                "agent_name": i.agent_name,
                "issue_category": i.issue_category,
                "issue_type": i.issue_type,
                "severity": i.severity,
                "record_id": i.record_id,
                "row_number": i.row_number,
                "image_path": i.image_path,
                "asset_path": i.image_path,
                "field_name": i.field_name,
            }
            for i in issues_rows
        ]
        sugg_dicts = [
            {
                "id": s.id,
                "agent_name": s.agent_name,
                "issue_category": s.issue_category,
                "issue_type": s.issue_type,
                "record_id": s.record_id,
                "row_number": s.row_number,
                "image_path": s.image_path,
                "asset_path": s.image_path,
                "field_name": s.field_name,
                "original_value": s.original_value,
                "suggested_value": s.suggested_value,
                "edited_value": s.edited_value,
                "recommended_action": s.recommended_action,
                "requires_manual_review": s.requires_manual_review,
                "status": s.status,
                "evidence": dict(s.evidence or {}),
            }
            for s in suggs_rows
        ]
        norm_states = normalize_agent_states_map(run.agent_states or {})
        eff = _extract_persisted_efficiency(
            run=run,
            dataset_rows=len(corrupted_items),
            dataset_columns=len(ds.available_columns or []) or 1,
            dataset_size_bytes=int(ds.file_size or 0),
            errors_detected=len(detected_issues),
            corrections_suggested=len(sugg_dicts),
            corrections_applied=sum(1 for s in sugg_dicts if s["status"] == "applied"),
            agent_states=norm_states,
            historical_points=historical_points,
            limitations=limitations,
        )
        compare_fields = ["asset_path"]
        if ds.selected_text_column:
            compare_fields.append(ds.selected_text_column)
        if ds.selected_label_column:
            compare_fields.append(ds.selected_label_column)

        return {
            "evaluation_mode": "completed_run",
            "dataset_type": actual_dtype,
            "detected_modalities": detected_mods,
            "pipeline_name": "Multimodal Quality Detection Pipeline" if actual_dtype == "multimodal" else "Image Quality Detection Pipeline",
            "pipeline_agents": list(MULTIMODAL_AGENT_NAMES if actual_dtype == "multimodal" else IMAGE_AGENT_NAMES),
            "dataset_name": ds.filename,
            "dataset_id": None,
            "source_dataset_id": ds.id,
            "source_dataset_type": actual_dtype,
            "analysis_run_id": None,
            "cleaned_export_id": None,
            "source_analysis_run_id": run.id,
            "source_cleaned_export_id": exp_rec.id if exp_rec else None,
            "dataset_rows": len(corrupted_items),
            "dataset_columns": len(ds.available_columns or []) or 1,
            "has_ground_truth": bench_has_gt,
            "annotations": bench_annotations,
            "annotation_source": bench_ann_source,
            "agent_states": norm_states,
            "efficiency_metrics": eff,
            "tabular_data": None,
            "unified_data": {
                "detected_issues": detected_issues,
                "suggestions": sugg_dicts,
                "corrupted_items": corrupted_items,
                "cleaned_items": cleaned_items,
                "clean_ref_items": clean_ref_items,
                "compare_fields": compare_fields,
            },
            "summary_report": dict(run.summary_report or {}),
            "modality_breakdown": _summarize_modalities_from_issues(detected_issues, actual_dtype),
            "limitations": limitations,
        }

    # -------------------------------------------------------------------------
    # AUDIO & AUDIO-MULTIMODAL COMPLETED RUN
    # -------------------------------------------------------------------------
    if resolved_type == "audio" or (resolved_type == "multimodal" and mm_flavor == "audio"):
        run = db.query(AudioAnalysisRun).filter(AudioAnalysisRun.id == analysis_run_id, AudioAnalysisRun.user_id == user_id).first()
        if run is None:
            raise HTTPException(status_code=404, detail=f"Audio/Audio-Multimodal analysis run #{analysis_run_id} not found.")
        if run.status != "completed":
            raise HTTPException(status_code=400, detail=f"Only completed audio runs can be evaluated (status='{run.status}').")
        ds = db.query(AudioDataset).filter(AudioDataset.id == run.audio_dataset_id, AudioDataset.user_id == user_id).first()
        if ds is None:
            raise HTTPException(status_code=404, detail="Target audio dataset not found.")
        if dataset_id is not None and dataset_id != ds.id:
            raise HTTPException(status_code=400, detail=f"Audio run #{run.id} belongs to dataset #{ds.id}, not #{dataset_id}.")

        issues_rows = db.query(AudioQualityIssue).filter(AudioQualityIssue.audio_analysis_run_id == run.id).all()
        suggs_rows = db.query(AudioCorrectionSuggestion).filter(AudioCorrectionSuggestion.audio_analysis_run_id == run.id).order_by(AudioCorrectionSuggestion.id.asc()).all()
        if not run.agent_states and not run.summary_report and not issues_rows:
            raise HTTPException(status_code=400, detail=f"Required pipeline outputs are missing for audio run #{run.id}.")

        records_rows = db.query(AudioRecord).filter(AudioRecord.audio_dataset_id == ds.id).order_by(AudioRecord.row_number.asc()).all()
        corrupted_items = [
            {
                **(dict(r.raw_record or {})),
                "record_id": r.record_id,
                "row_number": r.row_number,
                "asset_path": r.relative_path or r.filename,
                "filename": r.filename,
                "sha256_hash": r.sha256_hash,
                "is_readable": bool(r.is_readable),
                "is_corrupted": bool(r.is_corrupted),
                "audio_exists": bool(r.audio_exists),
                "speaker_id": r.speaker_id,
                "label": r.label,
                "text": r.transcript,
                "transcript": r.transcript,
                "sample_rate": r.sample_rate,
                "channels": r.channels,
                "duration_seconds": r.duration_seconds,
            }
            for r in records_rows
        ]

        exp_rec: Optional[AudioCleanedExport] = None
        if cleaned_export_id is not None:
            exp_rec = db.query(AudioCleanedExport).filter(AudioCleanedExport.id == cleaned_export_id, AudioCleanedExport.user_id == user_id).first()
            if exp_rec is None:
                raise HTTPException(status_code=404, detail=f"Audio cleaned export #{cleaned_export_id} not found.")
            if exp_rec.audio_analysis_run_id != run.id or exp_rec.is_reverted:
                raise HTTPException(status_code=400, detail="Audio cleaned export is invalid or reverted for this run.")
        else:
            exp_rec = (
                db.query(AudioCleanedExport)
                .filter(AudioCleanedExport.audio_analysis_run_id == run.id, AudioCleanedExport.user_id == user_id, AudioCleanedExport.is_reverted.is_(False))
                .order_by(desc(AudioCleanedExport.id))
                .first()
            )

        cleaned_items: Optional[List[Dict[str, Any]]] = None
        if exp_rec is not None:
            ep = resolve_safe_cleaned_path(exp_rec.stored_filename)
            if not ep.is_file():
                raise HTTPException(status_code=404, detail="Audio cleaned export ZIP missing on disk.")
            cprep = ingest_audio_bundle(
                [(exp_rec.filename, ep.read_bytes())],
                dataset_mode=ds.dataset_mode,
                selected_audio_column=run.audio_column or ds.selected_audio_column,
                selected_transcript_column=run.transcript_column or ds.selected_transcript_column,
                selected_speaker_column=run.speaker_column or ds.selected_speaker_column,
                selected_label_column=run.label_column or ds.selected_label_column,
            )
            try:
                cleaned_items = _audio_items_from_prep(cprep)
            finally:
                delete_audio_bundle(cprep.bundle_id)
        else:
            limitations.append("No active AudioCleanedExport exists for this run; Correction Accuracy and Preservation reflect uncleaned data.")

        clean_ref_items: Optional[List[Dict[str, Any]]] = None
        if clean_ref_path is not None and clean_ref_path.is_file() and bench:
            rprep = ingest_audio_bundle(
                [(bench.clean_filename or clean_ref_path.name, clean_ref_path.read_bytes())],
                dataset_mode=ds.dataset_mode,
                selected_audio_column=run.audio_column or ds.selected_audio_column,
                selected_transcript_column=run.transcript_column or ds.selected_transcript_column,
                selected_speaker_column=run.speaker_column or ds.selected_speaker_column,
                selected_label_column=run.label_column or ds.selected_label_column,
            )
            try:
                clean_ref_items = _audio_items_from_prep(rprep)
            finally:
                delete_audio_bundle(rprep.bundle_id)

        actual_dtype = "multimodal" if ds.dataset_mode == "multimodal" else "audio"
        detected_mods = ["audio", "text"] if actual_dtype == "multimodal" else ["audio"]
        detected_issues = [
            {
                "agent_name": i.agent_name,
                "issue_category": i.issue_category,
                "issue_type": i.issue_type,
                "severity": i.severity,
                "record_id": i.record_id,
                "row_number": i.row_number,
                "audio_path": i.audio_path,
                "asset_path": i.audio_path,
                "field_name": i.field_name,
            }
            for i in issues_rows
        ]
        sugg_dicts = [
            {
                "id": s.id,
                "agent_name": s.agent_name,
                "issue_category": s.issue_category,
                "issue_type": s.issue_type,
                "record_id": s.record_id,
                "row_number": s.row_number,
                "audio_path": s.audio_path,
                "asset_path": s.audio_path,
                "field_name": s.field_name,
                "original_value": s.original_value,
                "suggested_value": s.suggested_value,
                "edited_value": s.edited_value,
                "recommended_action": s.recommended_action,
                "requires_manual_review": s.requires_manual_review,
                "status": s.status,
                "evidence": dict(s.evidence or {}),
            }
            for s in suggs_rows
        ]
        norm_states = normalize_agent_states_map(run.agent_states or {})
        eff = _extract_persisted_efficiency(
            run=run,
            dataset_rows=len(corrupted_items),
            dataset_columns=len(ds.available_columns or []) or 1,
            dataset_size_bytes=int(ds.file_size or 0),
            errors_detected=len(detected_issues),
            corrections_suggested=len(sugg_dicts),
            corrections_applied=sum(1 for s in sugg_dicts if s["status"] == "applied"),
            agent_states=norm_states,
            historical_points=historical_points,
            limitations=limitations,
        )
        compare_fields = ["asset_path"]
        if ds.selected_transcript_column:
            compare_fields.append(ds.selected_transcript_column)
        if ds.selected_label_column:
            compare_fields.append(ds.selected_label_column)

        return {
            "evaluation_mode": "completed_run",
            "dataset_type": actual_dtype,
            "detected_modalities": detected_mods,
            "pipeline_name": "Audio-Multimodal Quality Detection Pipeline" if actual_dtype == "multimodal" else "Audio Quality Detection Pipeline",
            "pipeline_agents": list(AUDIO_MULTIMODAL_AGENT_NAMES if actual_dtype == "multimodal" else AUDIO_AGENT_NAMES),
            "dataset_name": ds.filename,
            "dataset_id": None,
            "source_dataset_id": ds.id,
            "source_dataset_type": actual_dtype,
            "analysis_run_id": None,
            "cleaned_export_id": None,
            "source_analysis_run_id": run.id,
            "source_cleaned_export_id": exp_rec.id if exp_rec else None,
            "dataset_rows": len(corrupted_items),
            "dataset_columns": len(ds.available_columns or []) or 1,
            "has_ground_truth": bench_has_gt,
            "annotations": bench_annotations,
            "annotation_source": bench_ann_source,
            "agent_states": norm_states,
            "efficiency_metrics": eff,
            "tabular_data": None,
            "unified_data": {
                "detected_issues": detected_issues,
                "suggestions": sugg_dicts,
                "corrupted_items": corrupted_items,
                "cleaned_items": cleaned_items,
                "clean_ref_items": clean_ref_items,
                "compare_fields": compare_fields,
            },
            "summary_report": dict(run.summary_report or {}),
            "modality_breakdown": _summarize_modalities_from_issues(detected_issues, actual_dtype),
            "limitations": limitations,
        }

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=f"Unsupported dataset type '{resolved_type}' for completed pipeline evaluation.",
    )
