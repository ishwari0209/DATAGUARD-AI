import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
from langgraph.graph import END, START, StateGraph

from app.agents.anomaly_agent import run_anomaly_agent
from app.agents.column_classifier import classify_all_columns
from app.agents.data_correction_agent import run_data_correction_agent
from app.agents.duplicate_agent import run_duplicate_agent
from app.agents.invalid_value_agent import run_invalid_value_agent
from app.agents.missing_value_agent import run_missing_value_agent
from app.agents.quality_scorer import compute_quality_scores
from app.agents.state import AnalysisState

# Thread-safe in-process registries so LangGraph state stays cleanly serializable
_REGISTRY_LOCK = threading.Lock()
_DF_REGISTRY: Dict[str, pd.DataFrame] = {}
_CALLBACK_REGISTRY: Dict[str, Callable[[str, Dict[str, Any]], None]] = {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _emit_progress(state: AnalysisState, stage: str, agent_states: Dict[str, Any]) -> None:
    cb_key = state.get("progress_callback_key")
    if not cb_key:
        return
    with _REGISTRY_LOCK:
        cb = _CALLBACK_REGISTRY.get(cb_key)
    if cb:
        cb(stage, agent_states)


def _get_df(state: AnalysisState) -> pd.DataFrame:
    with _REGISTRY_LOCK:
        df = _DF_REGISTRY.get(state["df_key"])
    if df is None:
        raise RuntimeError("Dataset DataFrame missing from execution registry.")
    return df


def _missing_value_node(state: AnalysisState) -> Dict[str, Any]:
    agent_states = dict(state.get("agent_states", {}))
    agent_states["missing_value"] = {
        "status": "running",
        "message": "Scanning null, NaN, and empty values per column...",
        "summary": "",
        "updated_at": _now_iso(),
    }
    _emit_progress(state, "missing_value_agent", agent_states)

    df = _get_df(state)
    t0 = time.perf_counter()
    report = run_missing_value_agent(df, duplicate_report=state.get("duplicate_report"))
    dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    agent_states["missing_value"] = {
        "status": "completed",
        "message": "Missing value profiling finished.",
        "summary": report["summary"],
        "duration_ms": dur_ms,
        "updated_at": _now_iso(),
    }
    _emit_progress(state, "missing_value_agent", agent_states)

    return {
        "missing_report": report,
        "agent_states": agent_states,
    }


def _duplicate_node(state: AnalysisState) -> Dict[str, Any]:
    agent_states = dict(state.get("agent_states", {}))
    agent_states["duplicate"] = {
        "status": "running",
        "message": "Checking exact duplicates and key-column collisions...",
        "summary": "",
        "updated_at": _now_iso(),
    }
    _emit_progress(state, "duplicate_agent", agent_states)

    df = _get_df(state)
    t0 = time.perf_counter()
    report = run_duplicate_agent(
        df,
        duplicate_columns=state.get("duplicate_columns"),
        composite_columns=state.get("composite_key_columns"),
        similarity_threshold=float(state.get("similarity_threshold", 0.85)),
    )
    dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    agent_states["duplicate"] = {
        "status": "completed",
        "message": "Duplicate detection finished.",
        "summary": report["summary"],
        "duration_ms": dur_ms,
        "updated_at": _now_iso(),
    }
    _emit_progress(state, "duplicate_agent", agent_states)

    return {
        "duplicate_report": report,
        "agent_states": agent_states,
    }


def _invalid_value_node(state: AnalysisState) -> Dict[str, Any]:
    agent_states = dict(state.get("agent_states", {}))
    agent_states["invalid_value"] = {
        "status": "running",
        "message": "Evaluating range, type, format, domain, cross-column, and reference rules...",
        "summary": "",
        "updated_at": _now_iso(),
    }
    _emit_progress(state, "invalid_value_agent", agent_states)

    df = _get_df(state)
    t0 = time.perf_counter()
    report = run_invalid_value_agent(
        df,
        validation_rules=state.get("validation_rules"),
        corrected_cells_history=state.get("corrected_cells_history", []),
        duplicate_report=state.get("duplicate_report"),
    )
    dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    agent_states["invalid_value"] = {
        "status": "completed",
        "message": "Domain and rule validation finished.",
        "summary": report["summary"],
        "duration_ms": dur_ms,
        "updated_at": _now_iso(),
    }
    _emit_progress(state, "invalid_value_agent", agent_states)

    return {
        "invalid_report": report,
        "agent_states": agent_states,
    }


def _anomaly_node(state: AnalysisState) -> Dict[str, Any]:
    agent_states = dict(state.get("agent_states", {}))
    agent_states["anomaly"] = {
        "status": "running",
        "message": "Running Scikit-learn Isolation Forest on numerical columns...",
        "summary": "",
        "updated_at": _now_iso(),
    }
    _emit_progress(state, "anomaly_agent", agent_states)

    df = _get_df(state)
    t0 = time.perf_counter()
    parent_keys = state.get("parent_anomaly_keys")
    report = run_anomaly_agent(
        df,
        parent_anomaly_keys=parent_keys if state.get("run_mode") == "explicit_reanalysis" else None,
        corrected_cells_history=state.get("corrected_cells_history", []),
        thresholds=state.get("anomaly_thresholds"),
        invalid_report=state.get("invalid_report"),
    )
    dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    agent_states["anomaly"] = {
        "status": "completed",
        "message": "Isolation Forest anomaly scan finished.",
        "summary": report["summary"],
        "duration_ms": dur_ms,
        "updated_at": _now_iso(),
    }
    _emit_progress(state, "anomaly_agent", agent_states)

    return {
        "anomaly_report": report,
        "agent_states": agent_states,
    }


def _correction_node(state: AnalysisState) -> Dict[str, Any]:
    agent_states = dict(state.get("agent_states", {}))
    agent_states["data_correction"] = {
        "status": "running",
        "message": "Synthesizing explainable remediation recommendations...",
        "summary": "",
        "updated_at": _now_iso(),
    }
    _emit_progress(state, "data_correction_agent", agent_states)

    df = _get_df(state)
    t0 = time.perf_counter()
    correction_out = run_data_correction_agent(
        df=df,
        filename=state.get("filename", "dataset"),
        missing_report=state.get("missing_report", {}),
        duplicate_report=state.get("duplicate_report", {}),
        anomaly_report=state.get("anomaly_report", {}),
        invalid_report=state.get("invalid_report"),
        corrected_cells_history=state.get("corrected_cells_history", []),
    )
    dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    agent_states["data_correction"] = {
        "status": "completed",
        "message": "Correction proposals prepared for human review.",
        "summary": correction_out["summary"],
        "duration_ms": dur_ms,
        "updated_at": _now_iso(),
    }
    _emit_progress(state, "data_correction_agent", agent_states)

    return {
        "correction_suggestions": correction_out["suggestions"],
        "consistency_metrics": {
            **correction_out["consistency_metrics"],
            "extra_findings": correction_out["findings"],
            "gemini_used": correction_out["gemini_used"],
            "gemini_status": correction_out.get("gemini_status", "not_configured"),
            "executive_summary": correction_out["executive_summary"],
            "potential_improvements": correction_out.get("potential_improvements", []),
            "semantic_inconsistencies": correction_out.get("semantic_inconsistencies", []),
        },
        "agent_states": agent_states,
    }


def _supervisor_node(state: AnalysisState) -> Dict[str, Any]:
    agent_states = dict(state.get("agent_states", {}))
    agent_states["supervisor"] = {
        "status": "running",
        "message": "Validating agent findings and computing Data Quality Score...",
        "summary": "",
        "updated_at": _now_iso(),
    }
    _emit_progress(state, "supervisor_verification", agent_states)

    df = _get_df(state)
    missing_report = state.get("missing_report", {})
    duplicate_report = state.get("duplicate_report", {})
    invalid_report = state.get("invalid_report", {})
    anomaly_report = state.get("anomaly_report", {})
    consistency_meta = state.get("consistency_metrics", {})
    suggestions = state.get("correction_suggestions", [])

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

    combined_findings: List[Dict[str, Any]] = []
    combined_findings.extend(missing_report.get("findings", []))
    combined_findings.extend(duplicate_report.get("findings", []))
    combined_findings.extend(invalid_report.get("findings", []))
    combined_findings.extend(deduped_anomaly_findings)
    combined_findings.extend(consistency_meta.get("extra_findings", []))

    scored = compute_quality_scores(
        df=df,
        missing_report=missing_report,
        duplicate_report=duplicate_report,
        anomaly_report=anomaly_report,
        consistency_metrics=consistency_meta,
        all_findings=combined_findings,
    )

    affected_rows_union = set()
    affected_rows_union.update(missing_report.get("affected_rows", []))
    affected_rows_union.update(duplicate_report.get("affected_rows", []))
    affected_rows_union.update(invalid_report.get("affected_rows", []))
    affected_rows_union.update(anomaly_report.get("affected_rows", []))
    for f in consistency_meta.get("extra_findings", []):
        affected_rows_union.update(f.get("details", {}).get("row_numbers", []))

    total_issues = len(combined_findings)
    affected_rows_count = len(affected_rows_union)

    exec_summary = consistency_meta.get("executive_summary") or (
        f"Supervisor verified {total_issues} finding(s) affecting {affected_rows_count} row(s). "
        f"Overall quality score is {scored['quality_score']['overall_score']}/100. "
        f"{len(suggestions)} correction suggestion(s) await explicit user review."
    )

    col_classifications = missing_report.get("column_semantics") or classify_all_columns(df)

    unified_report = {
        "executive_summary": exec_summary,
        "dataset_version": state.get("dataset_version", "v1 (Original)"),
        "run_mode": state.get("run_mode", "initial_analysis"),
        "gemini_used": bool(consistency_meta.get("gemini_used", False)),
        "gemini_status": consistency_meta.get("gemini_status", "not_configured"),
        "potential_improvements": consistency_meta.get("potential_improvements", []),
        "semantic_inconsistencies": consistency_meta.get("semantic_inconsistencies", []),
        "column_classifications": col_classifications,
        "total_issues": total_issues,
        "affected_rows": affected_rows_count,
        "column_quality": scored["column_quality"],
        "newly_discovered_anomalies": anomaly_report.get("newly_discovered_anomalies", []),
        "anomaly_model_config": anomaly_report.get("model_config", {}),
        "missing_overview": {
            "total_missing_cells": missing_report.get("total_missing_cells", 0),
            "columns_with_missing": missing_report.get("columns_with_missing", 0),
            "highest_missing_columns": missing_report.get("highest_missing_columns", []),
        },
        "duplicate_overview": {
            "exact_duplicate_count": duplicate_report.get("exact_duplicate_count", 0),
            "exact_duplicate_percentage": duplicate_report.get("exact_duplicate_percentage", 0.0),
            "partial_duplicate_count": duplicate_report.get("partial_duplicate_count", 0),
            "key_duplicate_count": duplicate_report.get("key_duplicate_count", 0),
            "near_duplicate_count": duplicate_report.get("near_duplicate_count", 0),
            "composite_duplicate_count": duplicate_report.get("composite_duplicate_count", 0),
            "total_duplicate_groups": duplicate_report.get("total_duplicate_groups", 0),
            "checked_key_columns": duplicate_report.get("checked_key_columns", []),
            "auto_detected_key_columns": duplicate_report.get("auto_detected_key_columns", []),
            "checked_composite_columns": duplicate_report.get("checked_composite_columns", []),
            "similarity_threshold": duplicate_report.get("similarity_threshold", 0.85),
            "available_columns": [str(c) for c in df.columns],
        },
        "anomaly_overview": {
            "analyzed_columns": anomaly_report.get("analyzed_columns", []),
            "categorical_analyzed_columns": anomaly_report.get("categorical_analyzed_columns", []),
            "categorical_profiles": anomaly_report.get("categorical_profiles", {}),
            "excluded_columns": anomaly_report.get("excluded_columns", []),
            "column_profiles": anomaly_report.get("column_profiles", {}),
            "findings_by_method": anomaly_report.get("findings_by_method", {}),
            "anomaly_count": anomaly_report.get("anomaly_count", 0),
        },
        "invalid_overview": {
            "total_invalid_values": invalid_report.get("total_invalid_values", 0),
            "classification_counts": invalid_report.get("classification_counts", {"invalid": 0, "uncertain": 0}),
            "summary_by_category": invalid_report.get("summary_by_category", {}),
            "rule_config_used": invalid_report.get("rule_config_used", {}),
            "available_columns": [str(c) for c in df.columns],
        },
        "agent_summaries": {
            "missing_value": missing_report.get("summary", ""),
            "duplicate": duplicate_report.get("summary", ""),
            "invalid_value": invalid_report.get("summary", ""),
            "anomaly": anomaly_report.get("summary", ""),
            "data_correction": agent_states.get("data_correction", {}).get("summary", ""),
            "supervisor": exec_summary,
        },
    }

    agent_states["supervisor"] = {
        "status": "completed",
        "message": "Unified quality report validated.",
        "summary": exec_summary,
        "updated_at": _now_iso(),
    }
    _emit_progress(state, "completed", agent_states)

    return {
        "findings": combined_findings,
        "quality_score": scored["quality_score"],
        "column_quality": scored["column_quality"],
        "unified_report": unified_report,
        "agent_states": agent_states,
    }


def build_supervisor_graph():
    """Compile the LangGraph multi-agent orchestration workflow."""
    builder = StateGraph(AnalysisState)
    builder.add_node("missing_value_agent", _missing_value_node)
    builder.add_node("duplicate_agent", _duplicate_node)
    builder.add_node("invalid_value_agent", _invalid_value_node)
    builder.add_node("anomaly_agent", _anomaly_node)
    builder.add_node("data_correction_agent", _correction_node)
    builder.add_node("supervisor_agent", _supervisor_node)

    builder.add_edge(START, "duplicate_agent")
    builder.add_edge("duplicate_agent", "missing_value_agent")
    builder.add_edge("missing_value_agent", "invalid_value_agent")
    builder.add_edge("invalid_value_agent", "anomaly_agent")
    builder.add_edge("anomaly_agent", "data_correction_agent")
    builder.add_edge("data_correction_agent", "supervisor_agent")
    builder.add_edge("supervisor_agent", END)

    return builder.compile()


_COMPILED_GRAPH = build_supervisor_graph()


def initial_agent_states() -> Dict[str, Dict[str, Any]]:
    now = _now_iso()
    return {
        "missing_value": {"status": "queued", "message": "Queued for inspection", "summary": "", "updated_at": now},
        "duplicate": {"status": "queued", "message": "Queued for inspection", "summary": "", "updated_at": now},
        "invalid_value": {"status": "queued", "message": "Queued for domain & rule checks", "summary": "", "updated_at": now},
        "anomaly": {"status": "queued", "message": "Queued for Isolation Forest scan", "summary": "", "updated_at": now},
        "data_correction": {"status": "queued", "message": "Awaiting findings", "summary": "", "updated_at": now},
        "supervisor": {"status": "queued", "message": "Awaiting agent reports", "summary": "", "updated_at": now},
    }


def run_analysis_workflow(
    df: pd.DataFrame,
    run_id: int,
    dataset_id: int,
    filename: str,
    file_type: str,
    duplicate_columns: Optional[List[str]] = None,
    composite_key_columns: Optional[List[str]] = None,
    similarity_threshold: float = 0.85,
    anomaly_thresholds: Optional[Dict[str, Any]] = None,
    validation_rules: Optional[Dict[str, Any]] = None,
    dataset_version: str = "v1 (Original)",
    run_mode: str = "initial_analysis",
    corrected_cells_history: Optional[List[Dict[str, Any]]] = None,
    parent_anomaly_keys: Optional[List[Dict[str, Any]]] = None,
    progress_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> AnalysisState:
    """Execute the complete LangGraph multi-agent workflow on a DataFrame."""
    df_key = uuid.uuid4().hex
    cb_key = uuid.uuid4().hex if progress_callback else None

    with _REGISTRY_LOCK:
        _DF_REGISTRY[df_key] = df
        if cb_key and progress_callback:
            _CALLBACK_REGISTRY[cb_key] = progress_callback

    try:
        init_state: AnalysisState = {
            "run_id": run_id,
            "dataset_id": dataset_id,
            "filename": filename,
            "file_type": file_type,
            "total_rows": int(len(df)),
            "total_columns": int(len(df.columns)),
            "duplicate_columns": duplicate_columns,
            "composite_key_columns": composite_key_columns,
            "similarity_threshold": float(similarity_threshold),
            "anomaly_thresholds": anomaly_thresholds,
            "validation_rules": validation_rules,
            "dataset_version": dataset_version,
            "run_mode": run_mode,
            "corrected_cells_history": corrected_cells_history or [],
            "parent_anomaly_keys": parent_anomaly_keys or [],
            "df_key": df_key,
            "progress_callback_key": cb_key,
            "agent_states": initial_agent_states(),
            "errors": [],
        }
        result: AnalysisState = _COMPILED_GRAPH.invoke(init_state)
        return result
    finally:
        with _REGISTRY_LOCK:
            _DF_REGISTRY.pop(df_key, None)
            if cb_key:
                _CALLBACK_REGISTRY.pop(cb_key, None)
