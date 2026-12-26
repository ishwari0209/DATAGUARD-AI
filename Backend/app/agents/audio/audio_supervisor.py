"""LangGraph Supervisors coordinating Audio-only and Audio-Multimodal Quality Pipelines."""

from __future__ import annotations

import logging
import operator
import threading
import time
from datetime import datetime, timezone
from typing import Annotated, Any, Callable, Dict, List, Optional, Tuple, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from app.agents.anomaly_agent import run_anomaly_agent
from app.agents.audio.audio_correction_agent import AudioCorrectionAgent
from app.agents.audio.audio_duplicate_agent import AudioDuplicateAgent
from app.agents.audio.audio_integrity_agent import AudioIntegrityAgent
from app.agents.audio.audio_metadata_agent import AudioMetadataAgent
from app.agents.audio.audio_signal_quality_agent import AudioSignalQualityAgent
from app.agents.duplicate_agent import run_duplicate_agent
from app.agents.invalid_value_agent import run_invalid_value_agent
from app.agents.missing_value_agent import run_missing_value_agent
from app.agents.text.duplicate_text_agent import DuplicateTextAgent
from app.services.audio_preprocessing import PreprocessedAudioDataset
from app.services.text_preprocessing import PreprocessedTextRecord

ProgressCallback = Callable[[str, Dict[str, Any]], None]

_AUD_REGISTRY_LOCK = threading.Lock()
_AUD_CALLBACK_REGISTRY: Dict[str, ProgressCallback] = {}
logger = logging.getLogger(__name__)

AUDIO_AGENT_NAMES = [
    "Audio Integrity Agent",
    "Audio Duplicate Agent",
    "Audio Signal Quality Agent",
    "Audio Metadata Agent",
    "Audio Correction Agent",
]

AUDIO_MULTIMODAL_AGENT_NAMES = [
    *AUDIO_AGENT_NAMES,
    "Duplicate Text Agent",
    "Tabular Metadata Agents",
]


def _merge_dicts(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(left)
    merged.update(right)
    return merged


class AudioSupervisorState(TypedDict, total=False):
    callback_id: Optional[str]
    preprocessed: PreprocessedAudioDataset
    config: Dict[str, Any]
    dataset_mode: str
    agent_states: Annotated[Dict[str, Any], _merge_dicts]
    raw_issues: Annotated[List[Dict[str, Any]], operator.add]
    agent_summaries: Annotated[Dict[str, Any], _merge_dicts]
    deduplicated_issues: List[Dict[str, Any]]
    correction_suggestions: List[Dict[str, Any]]
    summary_report: Dict[str, Any]
    skip_correction_agent: bool


def initial_audio_agent_states() -> Dict[str, Dict[str, Any]]:
    return {
        name: {"status": "pending", "issues_found": 0, "error": None}
        for name in AUDIO_AGENT_NAMES
    }


def initial_audio_multimodal_agent_states() -> Dict[str, Dict[str, Any]]:
    return {
        name: {"status": "pending", "issues_found": 0, "error": None}
        for name in AUDIO_MULTIMODAL_AGENT_NAMES
    }


def _emit_progress(state: AudioSupervisorState, stage: str, agent_states: Dict[str, Any]) -> None:
    cb_id = state.get("callback_id")
    if not cb_id:
        return
    with _AUD_REGISTRY_LOCK:
        cb = _AUD_CALLBACK_REGISTRY.get(cb_id)
    if cb:
        try:
            cb(stage, agent_states)
        except Exception:
            pass


def _execute_agent_node(
    state: AudioSupervisorState,
    name: str,
    runner: Callable[[], Dict[str, Any]],
) -> Dict[str, Any]:
    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    try:
        res = runner()
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        completed_at = datetime.now(timezone.utc)
        summary = dict(res.get("summary") or {})
        summary["duration_ms"] = duration_ms
        agent_state = {
            name: {
                "status": "completed",
                "issues_found": len(res["issues"]),
                "error": None,
                "started_at": started_at.isoformat(),
                "completed_at": completed_at.isoformat(),
                "duration_ms": duration_ms,
                "summary": summary,
            }
        }
        _emit_progress(state, "running_audio_agents", agent_state)
        return {
            "raw_issues": res["issues"],
            "agent_states": agent_state,
            "agent_summaries": {name: summary},
        }
    except Exception as exc:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        completed_at = datetime.now(timezone.utc)
        logger.exception("audio_agent_failed agent=%s error=%s", name, exc)
        agent_state = {
            name: {
                "status": "failed",
                "issues_found": 0,
                "error": str(exc),
                "started_at": started_at.isoformat(),
                "completed_at": completed_at.isoformat(),
                "duration_ms": duration_ms,
            }
        }
        _emit_progress(state, "running_audio_agents", agent_state)
        return {
            "raw_issues": [],
            "agent_states": agent_state,
            "agent_summaries": {name: {"error": str(exc), "total_issues": 0, "duration_ms": duration_ms}},
        }


def _run_integrity_node(state: AudioSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    return _execute_agent_node(
        state,
        AudioIntegrityAgent.agent_name,
        lambda: AudioIntegrityAgent().detect(
            ds.records,
            dataset_mode=ds.dataset_mode,
            has_annotations=bool(ds.metadata_filename),
            config=cfg,
        ),
    )


def _run_duplicate_audio_node(state: AudioSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    return _execute_agent_node(
        state,
        AudioDuplicateAgent.agent_name,
        lambda: AudioDuplicateAgent().detect(
            ds.records,
            extracted_dir=ds.extracted_dir,
            config=cfg,
        ),
    )


def _run_signal_quality_node(state: AudioSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    return _execute_agent_node(
        state,
        AudioSignalQualityAgent.agent_name,
        lambda: AudioSignalQualityAgent().detect(ds.records, config=cfg),
    )


def _run_metadata_audio_node(state: AudioSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    return _execute_agent_node(
        state,
        AudioMetadataAgent.agent_name,
        lambda: AudioMetadataAgent().detect(
            ds.records,
            dataset_mode=ds.dataset_mode,
            transcript_column=ds.selected_transcript_column,
            speaker_column=ds.selected_speaker_column,
            label_column=ds.selected_label_column,
            config=cfg,
        ),
    )


def _run_multimodal_transcript_node(state: AudioSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    if ds.dataset_mode != "multimodal" or not ds.selected_transcript_column:
        return _execute_agent_node(
            state,
            DuplicateTextAgent.agent_name,
            lambda: {
                "issues": [],
                "summary": {"skipped": True, "reason": "No multimodal transcript column selected."},
            },
        )

    def _run() -> Dict[str, Any]:
        text_recs: List[PreprocessedTextRecord] = []
        for rec in ds.records:
            raw_val = rec.raw_record.get(ds.selected_transcript_column) if rec.raw_record else rec.transcript
            txt = None if raw_val is None else str(raw_val)
            text_recs.append(
                PreprocessedTextRecord(
                    record_id=rec.record_id,
                    row_number=rec.row_number,
                    field_name=ds.selected_transcript_column or "transcript",
                    original_text=txt,
                    label=rec.label,
                    has_label_field=rec.has_label_field,
                    is_missing_field=ds.selected_transcript_column not in (rec.raw_record or {}),
                    is_empty=(txt is None or txt.strip() == ""),
                    raw_record=rec.raw_record,
                )
            )
        res = DuplicateTextAgent().detect(text_recs, config=cfg)
        converted: List[Dict[str, Any]] = []
        for iss in res.get("issues", []):
            converted.append(
                {
                    "agent_name": DuplicateTextAgent.agent_name,
                    "issue_category": "text_metadata",
                    "issue_type": iss.get("issue_type"),
                    "severity": iss.get("severity", "medium"),
                    "record_id": iss.get("record_id"),
                    "row_number": iss.get("row_number"),
                    "audio_path": None,
                    "field_name": iss.get("field_name"),
                    "observed_value": iss.get("original_text"),
                    "matched_record_id": iss.get("matched_record_id"),
                    "matched_audio_path": None,
                    "similarity_score": iss.get("similarity_score"),
                    "suggested_action": (
                        "keep_original_delete_copy"
                        if iss.get("issue_type") == "exact_duplicate"
                        else "keep_both"
                    ),
                    "explanation": iss.get("explanation"),
                    "details": {**(iss.get("details") or {}), "matched_text": iss.get("matched_text")},
                }
            )
        return {"issues": converted, "summary": res.get("summary") or {}}

    return _execute_agent_node(state, DuplicateTextAgent.agent_name, _run)


def _run_multimodal_tabular_node(state: AudioSupervisorState) -> Dict[str, Any]:
    """Reuse existing Tabular agents on non-audio/non-transcript/non-label structured metadata columns."""
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    if ds.dataset_mode != "multimodal" or not ds.records:
        return _execute_agent_node(
            state,
            "Tabular Metadata Agents",
            lambda: {"issues": [], "summary": {"skipped": True}},
        )

    def _run() -> Dict[str, Any]:
        raw_rows = [r.raw_record for r in ds.records if isinstance(r.raw_record, dict) and r.raw_record]
        if not raw_rows:
            return {"issues": [], "summary": {"skipped": True, "reason": "No structured metadata rows."}}

        df_full = pd.DataFrame(raw_rows)
        excluded_for_value_checks = {
            c
            for c in (
                ds.selected_audio_column,
                ds.selected_transcript_column,
                ds.selected_label_column,
            )
            if c
        }
        # Also skip duration columns already validated by AudioMetadataAgent
        structured_cols = [
            c
            for c in df_full.columns
            if c not in excluded_for_value_checks and c.strip().lower() not in {"duration", "duration_seconds", "duration_sec"}
        ]

        issues: List[Dict[str, Any]] = []
        row_to_rec = {r.row_number: r for r in ds.records}

        dup_cols = [c for c in df_full.columns if c != ds.selected_transcript_column]
        if dup_cols and len(df_full) >= 2:
            dup_df = df_full[dup_cols].copy()
            explicit_dup_keys = cfg.get("unique_key_columns") or cfg.get("duplicate_columns")
            grouping_cols = [
                c
                for c in (
                    ds.selected_speaker_column,
                    ds.selected_label_column,
                    *(cfg.get("grouping_columns") or []),
                )
                if c and c in dup_cols
            ]
            dup_report = run_duplicate_agent(
                dup_df,
                duplicate_columns=list(explicit_dup_keys) if explicit_dup_keys else None,
                grouping_columns=grouping_cols or None,
            )
            for grp in dup_report.get("duplicate_groups", []):
                dtype = grp.get("duplicate_type", "exact_duplicate")
                if dtype not in {
                    "exact_duplicate",
                    "key_based_duplicate",
                    "composite_key_duplicate",
                    "potential_key_conflict",
                }:
                    continue
                primary_row = grp.get("primary_row")
                primary_rec = row_to_rec.get(primary_row)
                matching_cols = list(grp.get("matching_columns") or [])
                conflicting_cols = list(grp.get("conflicting_columns") or [])
                distinct_id_cols = list(grp.get("distinct_identifier_columns") or [])
                is_grouping_match = bool(
                    ds.selected_speaker_column and ds.selected_speaker_column in matching_cols
                )

                for rnum in grp.get("redundant_rows", []):
                    rec = row_to_rec.get(rnum)
                    if not rec:
                        continue
                    has_distinct_records = bool(
                        distinct_id_cols
                        or (
                            primary_rec is not None
                            and (
                                (rec.record_id and primary_rec.record_id and rec.record_id != primary_rec.record_id)
                                or (
                                    rec.relative_path
                                    and primary_rec.relative_path
                                    and rec.relative_path != primary_rec.relative_path
                                )
                            )
                        )
                    )
                    effective_type = dtype
                    rec_action = grp.get("recommended_action", "manual_review")
                    if effective_type != "exact_duplicate" and (
                        is_grouping_match or conflicting_cols or has_distinct_records
                    ):
                        if effective_type == "key_based_duplicate" and (is_grouping_match or has_distinct_records):
                            effective_type = "potential_key_conflict"
                        rec_action = "manual_review"
                    if effective_type == "potential_key_conflict" and rec_action in {
                        "keep_one_remove_duplicates",
                        "keep_original_delete_copy",
                    }:
                        rec_action = "manual_review"

                    issues.append(
                        {
                            "agent_name": "Tabular Duplicate Agent",
                            "issue_category": "tabular_metadata",
                            "issue_type": effective_type,
                            "severity": (
                                "high"
                                if effective_type == "exact_duplicate"
                                else ("low" if effective_type == "potential_key_conflict" else "medium")
                            ),
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "audio_path": rec.relative_path or rec.filename,
                            "field_name": ", ".join(matching_cols) or None,
                            "observed_value": str(grp.get("matching_values") or rec.record_id),
                            "matched_record_id": primary_rec.record_id if primary_rec else f"row_{primary_row}",
                            "matched_audio_path": primary_rec.relative_path if primary_rec else None,
                            "similarity_score": grp.get("similarity_score", 1.0),
                            "suggested_action": rec_action,
                            "explanation": grp.get("reason") or f"Duplicate structured metadata matching row {primary_row}.",
                            "details": {
                                "conflicting_columns": conflicting_cols,
                                "matching_columns": matching_cols,
                                "distinct_identifier_columns": distinct_id_cols,
                                "anchor_row_number": primary_row,
                                "available_actions": grp.get("available_actions") or [],
                            },
                        }
                    )

        if structured_cols:
            sub_df = df_full[structured_cols].copy()
            miss_rep = run_missing_value_agent(sub_df)
            for mf in miss_rep.get("findings", []):
                col = mf.get("column_name")
                if col == ds.selected_speaker_column:
                    # Handled cleanly by AudioMetadataAgent as missing_speaker_metadata
                    continue
                for rnum in (mf.get("details") or {}).get("row_numbers", [])[:50]:
                    rec = row_to_rec.get(rnum)
                    if not rec:
                        continue
                    issues.append(
                        {
                            "agent_name": "Tabular Missing Value Agent",
                            "issue_category": "tabular_metadata",
                            "issue_type": "missing_value",
                            "severity": "medium",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "audio_path": rec.relative_path or rec.filename,
                            "field_name": col,
                            "observed_value": None,
                            "matched_record_id": None,
                            "matched_audio_path": None,
                            "similarity_score": None,
                            "suggested_action": "edit_metadata",
                            "explanation": f"Structured column '{col}' is missing a value at row {rnum}.",
                            "details": {"column": col},
                        }
                    )

            inv_rep = run_invalid_value_agent(sub_df)
            for cell in inv_rep.get("invalid_findings", [])[:100]:
                rnum = cell.get("row_number")
                rec = row_to_rec.get(rnum)
                if not rec:
                    continue
                issues.append(
                    {
                        "agent_name": "Tabular Invalid Value Agent",
                        "issue_category": "tabular_metadata",
                        "issue_type": "invalid_value",
                        "severity": "high",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "audio_path": rec.relative_path or rec.filename,
                        "field_name": cell.get("column_name"),
                        "observed_value": str(cell.get("original_value")),
                        "matched_record_id": None,
                        "matched_audio_path": None,
                        "similarity_score": None,
                        "suggested_action": "edit_metadata",
                        "suggested_correction": cell.get("suggested_value"),
                        "explanation": cell.get("reason") or "Invalid structured metadata value detected.",
                        "details": cell.get("reference_stats") or {},
                    }
                )

            anom_rep = run_anomaly_agent(sub_df)
            for anom in anom_rep.get("anomalies", [])[:100]:
                rnum = anom.get("row_number")
                rec = row_to_rec.get(rnum)
                if not rec:
                    continue
                issues.append(
                    {
                        "agent_name": "Tabular Anomaly Agent",
                        "issue_category": "tabular_metadata",
                        "issue_type": "statistical_anomaly",
                        "severity": "low",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "audio_path": rec.relative_path or rec.filename,
                        "field_name": anom.get("column_name"),
                        "observed_value": str(anom.get("observed_value")),
                        "matched_record_id": None,
                        "matched_audio_path": None,
                        "similarity_score": None,
                        "suggested_action": "manual_review",
                        "explanation": (
                            f"Numerical outlier in structured column '{anom.get('column_name')}' "
                            f"(value={anom.get('observed_value')}, score={anom.get('anomaly_score')})."
                        ),
                        "details": anom,
                    }
                )

        return {
            "issues": issues,
            "summary": {
                "total_issues": len(issues),
                "structured_columns_checked": structured_cols,
            },
        }

    return _execute_agent_node(state, "Tabular Metadata Agents", _run)


def _aggregate_audio_issues(state: AudioSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    raw_issues = state.get("raw_issues") or []
    agent_states = state.get("agent_states") or {}
    agent_summaries = state.get("agent_summaries") or {}

    seen_keys: set[Tuple[Any, ...]] = set()
    deduped: List[Dict[str, Any]] = []

    for iss in raw_issues:
        key = (
            iss.get("issue_category"),
            iss.get("issue_type"),
            iss.get("record_id"),
            iss.get("row_number"),
            iss.get("field_name"),
            iss.get("matched_record_id"),
        )
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(iss)

    category_counts = {
        "missing_audio": 0,
        "duplicate_audio": 0,
        "audio_signal": 0,
        "audio_metadata": 0,
        "text_metadata": 0,
        "tabular_metadata": 0,
    }
    duplicate_breakdown = {
        "exact_audio_duplicate": 0,
        "near_audio_duplicate": 0,
        "audio_label_conflict": 0,
    }
    severity_counts = {"high": 0, "medium": 0, "low": 0}

    for iss in deduped:
        cat = iss.get("issue_category")
        if cat in category_counts:
            category_counts[cat] += 1
        itype = iss.get("issue_type")
        if itype in duplicate_breakdown:
            duplicate_breakdown[itype] += 1
        sev = iss.get("severity", "medium")
        severity_counts[sev] = severity_counts.get(sev, 0) + 1

    dup_summary = agent_summaries.get(AudioDuplicateAgent.agent_name, {})
    meta_summary = agent_summaries.get(AudioMetadataAgent.agent_name, {})

    summary_report = {
        "dataset_mode": ds.dataset_mode,
        "total_records": len(ds.records),
        "total_audio_files": sum(1 for r in ds.records if r.audio_exists),
        "readable_audio_files": sum(1 for r in ds.records if r.audio_exists and r.is_readable and not r.is_corrupted),
        "total_issues": len(deduped),
        "category_counts": category_counts,
        "duplicate_breakdown": duplicate_breakdown,
        "severity_counts": severity_counts,
        "agent_summaries": agent_summaries,
        "dominant_sample_rate": meta_summary.get("dominant_sample_rate"),
        "dominant_channels": meta_summary.get("dominant_channels"),
        "dominant_format": meta_summary.get("dominant_format"),
        "near_duplicate_threshold": dup_summary.get("near_duplicate_threshold"),
        "fingerprint_max_distance": dup_summary.get("fingerprint_max_distance"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    _emit_progress(state, "aggregating_results", agent_states)
    return {
        "deduplicated_issues": deduped,
        "summary_report": summary_report,
    }


def _run_audio_correction_node(state: AudioSupervisorState) -> Dict[str, Any]:
    if state.get("skip_correction_agent"):
        return {"correction_suggestions": []}

    name = AudioCorrectionAgent.agent_name
    ds = state["preprocessed"]
    issues = state.get("deduplicated_issues") or []
    cfg = state.get("config") or {}
    agent_states = dict(state.get("agent_states") or {})
    summary_report = dict(state.get("summary_report") or {})

    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    res = AudioCorrectionAgent().generate_suggestions(issues=issues, records=ds.records, config=cfg)
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    completed_at = datetime.now(timezone.utc)
    summary = dict(res.get("summary") or {})
    summary["duration_ms"] = duration_ms
    update_state = {
        name: {
            "status": "completed",
            "issues_found": len(res["suggestions"]),
            "error": None,
            "started_at": started_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "duration_ms": duration_ms,
            "summary": summary,
        }
    }
    agent_states.update(update_state)
    summary_report["correction_summary"] = summary
    _emit_progress(state, "generating_corrections", agent_states)
    return {
        "correction_suggestions": res["suggestions"],
        "agent_states": update_state,
        "agent_summaries": {name: summary},
        "summary_report": summary_report,
    }


def build_audio_supervisor_graph():
    builder = StateGraph(AudioSupervisorState)
    builder.add_node("audio_integrity_agent", _run_integrity_node)
    builder.add_node("audio_duplicate_agent", _run_duplicate_audio_node)
    builder.add_node("audio_signal_quality_agent", _run_signal_quality_node)
    builder.add_node("audio_metadata_agent", _run_metadata_audio_node)
    builder.add_node("aggregator", _aggregate_audio_issues)
    builder.add_node("audio_correction_agent", _run_audio_correction_node)

    for node in (
        "audio_integrity_agent",
        "audio_duplicate_agent",
        "audio_signal_quality_agent",
        "audio_metadata_agent",
    ):
        builder.add_edge(START, node)
        builder.add_edge(node, "aggregator")

    builder.add_edge("aggregator", "audio_correction_agent")
    builder.add_edge("audio_correction_agent", END)
    return builder.compile()


def build_audio_multimodal_supervisor_graph():
    builder = StateGraph(AudioSupervisorState)
    builder.add_node("audio_integrity_agent", _run_integrity_node)
    builder.add_node("audio_duplicate_agent", _run_duplicate_audio_node)
    builder.add_node("audio_signal_quality_agent", _run_signal_quality_node)
    builder.add_node("audio_metadata_agent", _run_metadata_audio_node)
    builder.add_node("duplicate_text_agent", _run_multimodal_transcript_node)
    builder.add_node("tabular_metadata_agents", _run_multimodal_tabular_node)
    builder.add_node("aggregator", _aggregate_audio_issues)
    builder.add_node("audio_correction_agent", _run_audio_correction_node)

    for node in (
        "audio_integrity_agent",
        "audio_duplicate_agent",
        "audio_signal_quality_agent",
        "audio_metadata_agent",
        "duplicate_text_agent",
        "tabular_metadata_agents",
    ):
        builder.add_edge(START, node)
        builder.add_edge(node, "aggregator")

    builder.add_edge("aggregator", "audio_correction_agent")
    builder.add_edge("audio_correction_agent", END)
    return builder.compile()


_COMPILED_AUDIO_GRAPH = build_audio_supervisor_graph()
_COMPILED_AUDIO_MULTIMODAL_GRAPH = build_audio_multimodal_supervisor_graph()


def _invoke_graph(
    graph: Any,
    preprocessed: PreprocessedAudioDataset,
    initial_agents: Dict[str, Dict[str, Any]],
    config: Optional[Dict[str, Any]] = None,
    progress_callback: Optional[ProgressCallback] = None,
    skip_correction_agent: bool = False,
) -> Dict[str, Any]:
    cb_id: Optional[str] = None
    if progress_callback is not None:
        cb_id = f"aud_run_{threading.get_ident()}_{datetime.now(timezone.utc).timestamp()}"
        with _AUD_REGISTRY_LOCK:
            _AUD_CALLBACK_REGISTRY[cb_id] = progress_callback

    try:
        initial_state: AudioSupervisorState = {
            "callback_id": cb_id,
            "preprocessed": preprocessed,
            "dataset_mode": preprocessed.dataset_mode,
            "config": dict(config or {}),
            "agent_states": initial_agents,
            "raw_issues": [],
            "agent_summaries": {},
            "skip_correction_agent": skip_correction_agent,
        }
        final_state = graph.invoke(initial_state)
        return {
            "agent_states": final_state.get("agent_states", initial_agents),
            "issues": final_state.get("deduplicated_issues", []),
            "correction_suggestions": final_state.get("correction_suggestions", []),
            "summary_report": final_state.get("summary_report", {}),
        }
    finally:
        if cb_id is not None:
            with _AUD_REGISTRY_LOCK:
                _AUD_CALLBACK_REGISTRY.pop(cb_id, None)


def run_audio_detection_pipeline(
    preprocessed: PreprocessedAudioDataset,
    config: Optional[Dict[str, Any]] = None,
    progress_callback: Optional[ProgressCallback] = None,
    skip_correction_agent: bool = False,
) -> Dict[str, Any]:
    """Execute LangGraph multi-agent Audio quality detection pipeline."""
    return _invoke_graph(
        _COMPILED_AUDIO_GRAPH,
        preprocessed=preprocessed,
        initial_agents=initial_audio_agent_states(),
        config=config,
        progress_callback=progress_callback,
        skip_correction_agent=skip_correction_agent,
    )


def run_audio_multimodal_detection_pipeline(
    preprocessed: PreprocessedAudioDataset,
    config: Optional[Dict[str, Any]] = None,
    progress_callback: Optional[ProgressCallback] = None,
    skip_correction_agent: bool = False,
) -> Dict[str, Any]:
    """Execute LangGraph Audio-Multimodal pipeline coordinating shared Audio, Text, and Tabular agents."""
    return _invoke_graph(
        _COMPILED_AUDIO_MULTIMODAL_GRAPH,
        preprocessed=preprocessed,
        initial_agents=initial_audio_multimodal_agent_states(),
        config=config,
        progress_callback=progress_callback,
        skip_correction_agent=skip_correction_agent,
    )
