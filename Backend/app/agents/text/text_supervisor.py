"""LangGraph Supervisor Agent coordinating the 5 Phase 1 Text Quality Detection Agents."""

from __future__ import annotations

import logging
import operator
import threading
import time
from datetime import datetime, timezone
from typing import Annotated, Any, Callable, Dict, List, Optional, Tuple, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.text.duplicate_text_agent import DuplicateTextAgent
from app.agents.text.missing_text_agent import MissingTextAgent
from app.agents.text.spelling_grammar_agent import SpellingGrammarAgent
from app.agents.text.text_correction_agent import TextCorrectionAgent
from app.agents.text.text_noise_agent import TextNoiseAgent
from app.agents.text.text_structure_agent import TextStructureAgent
from app.services.text_preprocessing import PreprocessedTextDataset

ProgressCallback = Callable[[str, Dict[str, Any]], None]

_TEXT_REGISTRY_LOCK = threading.Lock()
_TEXT_CALLBACK_REGISTRY: Dict[str, ProgressCallback] = {}
logger = logging.getLogger(__name__)

TEXT_AGENT_NAMES = [
    "Missing Text Agent",
    "Duplicate Text Agent",
    "Text Noise Agent",
    "Spelling & Grammar Agent",
    "Text Structure & Label Agent",
    "Text Correction Agent",
]


def _merge_dicts(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(left)
    merged.update(right)
    return merged


class TextSupervisorState(TypedDict, total=False):
    callback_id: Optional[str]
    preprocessed: PreprocessedTextDataset
    config: Dict[str, Any]
    agent_states: Annotated[Dict[str, Any], _merge_dicts]
    raw_issues: Annotated[List[Dict[str, Any]], operator.add]
    agent_summaries: Annotated[Dict[str, Any], _merge_dicts]
    deduplicated_issues: List[Dict[str, Any]]
    correction_suggestions: List[Dict[str, Any]]
    summary_report: Dict[str, Any]
    skip_correction_agent: bool


def initial_text_agent_states() -> Dict[str, Dict[str, Any]]:
    return {
        name: {"status": "pending", "issues_found": 0, "error": None}
        for name in TEXT_AGENT_NAMES
    }


def _emit_progress(state: TextSupervisorState, stage: str, agent_states: Dict[str, Any]) -> None:
    cb_id = state.get("callback_id")
    if not cb_id:
        return
    with _TEXT_REGISTRY_LOCK:
        cb = _TEXT_CALLBACK_REGISTRY.get(cb_id)
    if cb:
        try:
            cb(stage, agent_states)
        except Exception:
            pass


def _execute_agent_node(
    state: TextSupervisorState,
    name: str,
    runner: Callable[[], Dict[str, Any]],
) -> Dict[str, Any]:
    """Execute one text detection agent with structured timestamps, timing logs, and error isolation."""
    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    logger.info("text_agent_started agent=%s started_at=%s", name, started_at.isoformat())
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
        logger.info(
            "text_agent_completed agent=%s issues=%d duration_ms=%.2f",
            name,
            len(res["issues"]),
            duration_ms,
        )
        _emit_progress(state, "running_detection_agents", agent_state)
        return {
            "raw_issues": res["issues"],
            "agent_states": agent_state,
            "agent_summaries": {name: summary},
        }
    except Exception as exc:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        completed_at = datetime.now(timezone.utc)
        logger.exception("text_agent_failed agent=%s duration_ms=%.2f error=%s", name, duration_ms, exc)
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
        _emit_progress(state, "running_detection_agents", agent_state)
        return {
            "raw_issues": [],
            "agent_states": agent_state,
            "agent_summaries": {name: {"error": str(exc), "total_issues": 0, "duration_ms": duration_ms}},
        }


def _run_missing_agent(state: TextSupervisorState) -> Dict[str, Any]:
    dataset = state["preprocessed"]
    cfg = state.get("config") or {}
    return _execute_agent_node(
        state,
        MissingTextAgent.agent_name,
        lambda: MissingTextAgent().detect(dataset.records, file_type=dataset.file_type, config=cfg),
    )


def _run_duplicate_agent(state: TextSupervisorState) -> Dict[str, Any]:
    dataset = state["preprocessed"]
    cfg = state.get("config") or {}
    return _execute_agent_node(
        state,
        DuplicateTextAgent.agent_name,
        lambda: DuplicateTextAgent().detect(dataset.records, config=cfg),
    )


def _run_noise_agent(state: TextSupervisorState) -> Dict[str, Any]:
    dataset = state["preprocessed"]
    cfg = state.get("config") or {}
    return _execute_agent_node(
        state,
        TextNoiseAgent.agent_name,
        lambda: TextNoiseAgent().detect(dataset.records, config=cfg),
    )


def _run_spelling_agent(state: TextSupervisorState) -> Dict[str, Any]:
    dataset = state["preprocessed"]
    cfg = state.get("config") or {}
    return _execute_agent_node(
        state,
        SpellingGrammarAgent.agent_name,
        lambda: SpellingGrammarAgent().detect(dataset.records, config=cfg),
    )


def _run_structure_agent(state: TextSupervisorState) -> Dict[str, Any]:
    dataset = state["preprocessed"]
    cfg = state.get("config") or {}
    return _execute_agent_node(
        state,
        TextStructureAgent.agent_name,
        lambda: TextStructureAgent().detect(
            records=dataset.records,
            encoding_issues=dataset.encoding_issues,
            malformed_records=dataset.malformed_records,
            label_column=dataset.selected_label_column,
            config=cfg,
        ),
    )


def _aggregate_and_deduplicate(state: TextSupervisorState) -> Dict[str, Any]:
    """Deduplicate overlapping issues across agents and compile the overall text quality summary."""
    dataset = state["preprocessed"]
    raw_issues = state.get("raw_issues") or []
    agent_states = state.get("agent_states") or {}
    agent_summaries = state.get("agent_summaries") or {}

    seen_keys: set[Tuple[Any, ...]] = set()
    deduped: List[Dict[str, Any]] = []

    # Track records already flagged as missing/empty so downstream encoding/structure checks do not double-flag
    empty_record_ids = {
        issue.get("record_id")
        for issue in raw_issues
        if issue.get("issue_category") == "missing_text"
    }

    for issue in raw_issues:
        cat = issue.get("issue_category")
        itype = issue.get("issue_type")
        rec_id = issue.get("record_id")
        row_num = issue.get("row_number")
        matched_id = issue.get("matched_record_id")

        if cat == "structure_label" and itype == "extremely_short_text" and rec_id in empty_record_ids:
            continue

        dedup_key = (cat, itype, rec_id, row_num, matched_id)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        deduped.append(issue)

    category_counts = {
        "missing_text": 0,
        "duplicate_text": 0,
        "text_noise": 0,
        "spelling_grammar": 0,
        "structure_label": 0,
    }
    duplicate_breakdown = {
        "exact_duplicate": 0,
        "normalized_duplicate": 0,
        "semantic_duplicate": 0,
    }
    severity_counts = {"high": 0, "medium": 0, "low": 0}

    for issue in deduped:
        cat = issue.get("issue_category")
        if cat in category_counts:
            category_counts[cat] += 1
        itype = issue.get("issue_type")
        if itype in duplicate_breakdown:
            duplicate_breakdown[itype] += 1
        sev = issue.get("severity", "low")
        severity_counts[sev] = severity_counts.get(sev, 0) + 1

    failed_agents = [
        name for name, info in agent_states.items() if info.get("status") == "failed"
    ]

    summary_report = {
        "total_records": len(dataset.records),
        "total_issues": len(deduped),
        "deduplicated_removed": len(raw_issues) - len(deduped),
        "category_counts": category_counts,
        "duplicate_breakdown": duplicate_breakdown,
        "severity_counts": severity_counts,
        "agent_summaries": agent_summaries,
        "failed_agents": failed_agents,
        "semantic_status": (
            agent_summaries.get("Duplicate Text Agent", {}).get("semantic_status", "disabled")
        ),
        "semantic_error": (
            agent_summaries.get("Duplicate Text Agent", {}).get("semantic_error")
        ),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    _emit_progress(state, "aggregating_results", agent_states)
    return {
        "deduplicated_issues": deduped,
        "summary_report": summary_report,
    }


def _run_correction_agent(state: TextSupervisorState) -> Dict[str, Any]:
    """Generate explainable text correction proposals from aggregated detection findings."""
    if state.get("skip_correction_agent"):
        return {"correction_suggestions": []}
    name = TextCorrectionAgent.agent_name
    dataset = state["preprocessed"]
    issues = state.get("deduplicated_issues") or []
    cfg = state.get("config") or {}
    agent_states = dict(state.get("agent_states") or {})
    summary_report = dict(state.get("summary_report") or {})

    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    logger.info("text_agent_started agent=%s started_at=%s", name, started_at.isoformat())
    try:
        res = TextCorrectionAgent().generate_suggestions(
            issues=issues,
            records=dataset.records,
            config=cfg,
        )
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
        logger.info(
            "text_agent_completed agent=%s suggestions=%d duration_ms=%.2f",
            name,
            len(res["suggestions"]),
            duration_ms,
        )
        return {
            "correction_suggestions": res["suggestions"],
            "agent_states": update_state,
            "agent_summaries": {name: summary},
            "summary_report": summary_report,
        }
    except Exception as exc:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        completed_at = datetime.now(timezone.utc)
        logger.exception("text_agent_failed agent=%s duration_ms=%.2f error=%s", name, duration_ms, exc)
        update_state = {
            name: {
                "status": "failed",
                "issues_found": 0,
                "error": str(exc),
                "started_at": started_at.isoformat(),
                "completed_at": completed_at.isoformat(),
                "duration_ms": duration_ms,
            }
        }
        _emit_progress(state, "generating_corrections", update_state)
        return {
            "correction_suggestions": [],
            "agent_states": update_state,
            "agent_summaries": {name: {"error": str(exc), "total_suggestions": 0, "duration_ms": duration_ms}},
        }


def build_text_supervisor_graph():
    """Compile LangGraph StateGraph fanning out across the 5 detection agents and running TextCorrectionAgent."""
    builder = StateGraph(TextSupervisorState)
    builder.add_node("missing_text_agent", _run_missing_agent)
    builder.add_node("duplicate_text_agent", _run_duplicate_agent)
    builder.add_node("text_noise_agent", _run_noise_agent)
    builder.add_node("spelling_grammar_agent", _run_spelling_agent)
    builder.add_node("text_structure_agent", _run_structure_agent)
    builder.add_node("aggregator", _aggregate_and_deduplicate)
    builder.add_node("text_correction_agent", _run_correction_agent)

    # Fan-out independent agents from START
    builder.add_edge(START, "missing_text_agent")
    builder.add_edge(START, "duplicate_text_agent")
    builder.add_edge(START, "text_noise_agent")
    builder.add_edge(START, "spelling_grammar_agent")
    builder.add_edge(START, "text_structure_agent")

    # Fan-in to supervisor aggregator -> TextCorrectionAgent -> END
    builder.add_edge("missing_text_agent", "aggregator")
    builder.add_edge("duplicate_text_agent", "aggregator")
    builder.add_edge("text_noise_agent", "aggregator")
    builder.add_edge("spelling_grammar_agent", "aggregator")
    builder.add_edge("text_structure_agent", "aggregator")
    builder.add_edge("aggregator", "text_correction_agent")
    builder.add_edge("text_correction_agent", END)

    return builder.compile()


_COMPILED_TEXT_GRAPH = build_text_supervisor_graph()


def run_text_detection_pipeline(
    preprocessed: PreprocessedTextDataset,
    config: Optional[Dict[str, Any]] = None,
    progress_callback: Optional[ProgressCallback] = None,
    skip_correction_agent: bool = False,
) -> Dict[str, Any]:
    """Execute the LangGraph Phase 1 multi-agent text detection pipeline synchronously."""
    cb_id: Optional[str] = None
    if progress_callback is not None:
        cb_id = f"text_run_{threading.get_ident()}_{datetime.now(timezone.utc).timestamp()}"
        with _TEXT_REGISTRY_LOCK:
            _TEXT_CALLBACK_REGISTRY[cb_id] = progress_callback

    try:
        initial_state: TextSupervisorState = {
            "callback_id": cb_id,
            "preprocessed": preprocessed,
            "config": dict(config or {}),
            "agent_states": initial_text_agent_states(),
            "raw_issues": [],
            "agent_summaries": {},
            "skip_correction_agent": skip_correction_agent,
        }
        final_state = _COMPILED_TEXT_GRAPH.invoke(initial_state)
        return {
            "agent_states": final_state.get("agent_states", initial_text_agent_states()),
            "issues": final_state.get("deduplicated_issues", []),
            "correction_suggestions": final_state.get("correction_suggestions", []),
            "summary_report": final_state.get("summary_report", {}),
        }
    finally:
        if cb_id is not None:
            with _TEXT_REGISTRY_LOCK:
                _TEXT_CALLBACK_REGISTRY.pop(cb_id, None)
