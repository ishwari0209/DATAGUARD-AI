"""LangGraph Conversational Supervisor Agent.

Coordinates reused Text Quality Agents (MissingTextAgent, DuplicateTextAgent,
TextNoiseAgent, SpellingGrammarAgent) together with ConversationStructureAgent
and ConversationConsistencyAgent across genuine tracked pipeline stages,
consolidates & deduplicates findings, computes Before DQS, and generates
explainable human-in-the-loop correction proposals without ever recommending
automatic message/conversation deletion based solely on repeated content or
missing fields.
"""

from __future__ import annotations

from collections import defaultdict
import logging
import operator
import threading
import time
from datetime import datetime, timezone
from typing import Annotated, Any, Callable, Dict, List, Optional, Tuple, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.conversational.conversation_consistency_agent import ConversationConsistencyAgent
from app.agents.conversational.conversation_structure_agent import ConversationStructureAgent
from app.agents.text.duplicate_text_agent import DuplicateTextAgent, normalize_for_matching
from app.agents.text.missing_text_agent import MissingTextAgent
from app.agents.text.spelling_grammar_agent import SpellingGrammarAgent
from app.agents.text.text_correction_agent import TextCorrectionAgent
from app.agents.text.text_noise_agent import TextNoiseAgent
from app.services.conversation_evaluation_service import compute_conversation_quality_scores
from app.services.conversation_preprocessing import PreprocessedConversationDataset

ProgressCallback = Callable[[str, Dict[str, Any]], None]
_CONV_REGISTRY_LOCK = threading.Lock()
_CONV_CALLBACK_REGISTRY: Dict[str, ProgressCallback] = {}
logger = logging.getLogger(__name__)

CONVERSATION_REUSED_TEXT_AGENTS = [
    MissingTextAgent.agent_name,
    DuplicateTextAgent.agent_name,
    TextNoiseAgent.agent_name,
    SpellingGrammarAgent.agent_name,
]

CONVERSATION_NEW_AGENTS = [
    ConversationStructureAgent.agent_name,
    ConversationConsistencyAgent.agent_name,
]

CONVERSATION_AGENT_NAMES = [
    *CONVERSATION_REUSED_TEXT_AGENTS,
    *CONVERSATION_NEW_AGENTS,
    "Conversational Supervisor Agent",
]

CONVERSATION_PIPELINE_STAGES: List[Tuple[str, str]] = [
    ("preprocessing", "Preprocessing Dataset"),
    ("running_text_agents", "Running Reused Text Agents"),
    ("checking_structure", "Checking Structure & Turns"),
    ("checking_consistency", "Checking Consistency & Roles"),
    ("consolidating_issues", "Consolidating Issues"),
    ("calculating_dqs", "Calculating Data Quality Score"),
    ("finalizing_analysis", "Finalizing Analysis"),
]


def _merge_dicts(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(left)
    merged.update(right)
    return merged


class ConversationSupervisorState(TypedDict, total=False):
    callback_id: Optional[str]
    preprocessed: PreprocessedConversationDataset
    text_records: List[Any]
    config: Dict[str, Any]
    started_perf: float
    pipeline_stages: Dict[str, Dict[str, Any]]
    agent_states: Annotated[Dict[str, Any], _merge_dicts]
    raw_issues: Annotated[List[Dict[str, Any]], operator.add]
    agent_summaries: Annotated[Dict[str, Any], _merge_dicts]
    deduplicated_issues: List[Dict[str, Any]]
    before_eval: Dict[str, Any]
    correction_suggestions: List[Dict[str, Any]]
    summary_report: Dict[str, Any]
    skip_correction_agent: bool


def initial_pipeline_stages() -> Dict[str, Dict[str, Any]]:
    return {
        key: {
            "key": key,
            "label": label,
            "status": "pending",
            "started_at": None,
            "completed_at": None,
            "error": None,
        }
        for key, label in CONVERSATION_PIPELINE_STAGES
    }


def build_pipeline_progress_payload(
    stages_map: Dict[str, Dict[str, Any]],
    *,
    current_stage_key: str,
    records_processed: int,
    total_records: int,
    started_perf: float,
) -> Dict[str, Any]:
    ordered = []
    completed_count = 0
    current_label = current_stage_key
    for key, label in CONVERSATION_PIPELINE_STAGES:
        entry = dict(stages_map.get(key) or {"key": key, "label": label, "status": "pending"})
        entry["key"] = key
        entry["label"] = label
        if entry.get("status") == "completed":
            completed_count += 1
        if key == current_stage_key:
            current_label = label
        ordered.append(entry)

    total_stages = len(CONVERSATION_PIPELINE_STAGES)
    pct = round((completed_count / total_stages) * 100.0, 1) if total_stages else 0.0
    elapsed_ms = round(max(0.0, (time.perf_counter() - started_perf) * 1000.0), 1)

    return {
        "stages": ordered,
        "current_stage_key": current_stage_key,
        "current_stage_label": current_label,
        "completed_stages": completed_count,
        "total_stages": total_stages,
        "progress_percentage": pct,
        "records_processed": int(records_processed),
        "total_records": int(total_records),
        "elapsed_ms": elapsed_ms,
    }


def initial_conversation_agent_states(
    *,
    total_records: int = 0,
    started_perf: Optional[float] = None,
) -> Dict[str, Any]:
    states: Dict[str, Any] = {
        name: {"status": "pending", "issues_found": 0, "error": None}
        for name in CONVERSATION_AGENT_NAMES
    }
    stages = initial_pipeline_stages()
    states["_pipeline"] = build_pipeline_progress_payload(
        stages,
        current_stage_key="preprocessing",
        records_processed=0,
        total_records=total_records,
        started_perf=started_perf or time.perf_counter(),
    )
    return states


def _emit_progress(state: ConversationSupervisorState, stage_key: str, updates: Dict[str, Any]) -> None:
    cb_id = state.get("callback_id")
    if not cb_id:
        return
    with _CONV_REGISTRY_LOCK:
        cb = _CONV_CALLBACK_REGISTRY.get(cb_id)
    if cb:
        try:
            cb(stage_key, updates)
        except Exception:
            pass


def _mark_stage_and_emit(
    state: ConversationSupervisorState,
    stage_key: str,
    status: str,
    *,
    records_processed: Optional[int] = None,
    error: Optional[str] = None,
    extra_agent_states: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    stages = {k: dict(v) for k, v in (state.get("pipeline_stages") or initial_pipeline_stages()).items()}
    now_iso = datetime.now(timezone.utc).isoformat()
    entry = dict(stages.get(stage_key) or {})
    entry["status"] = status
    if status == "running" and not entry.get("started_at"):
        entry["started_at"] = now_iso
    if status in {"completed", "failed"}:
        if not entry.get("started_at"):
            entry["started_at"] = now_iso
        entry["completed_at"] = now_iso
    if error:
        entry["error"] = error
    stages[stage_key] = entry
    state["pipeline_stages"] = stages

    ds = state["preprocessed"]
    total_recs = len(ds.records)
    proc_recs = total_recs if records_processed is None else records_processed
    pipeline_payload = build_pipeline_progress_payload(
        stages,
        current_stage_key=stage_key,
        records_processed=proc_recs,
        total_records=total_recs,
        started_perf=float(state.get("started_perf") or time.perf_counter()),
    )
    payload: Dict[str, Any] = {"_pipeline": pipeline_payload}
    if extra_agent_states:
        payload.update({k: v for k, v in extra_agent_states.items() if k != "_pipeline"})
    _emit_progress(state, stage_key, payload)
    return stages


def _execute_single_agent(
    name: str,
    runner: Callable[[], Dict[str, Any]],
    *,
    state: Optional[ConversationSupervisorState] = None,
    emit_stage: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    if state is not None and emit_stage:
        _emit_progress(
            state,
            emit_stage,
            {
                name: {
                    "status": "running",
                    "issues_found": 0,
                    "error": None,
                    "started_at": started_at.isoformat(),
                }
            },
        )
    try:
        res = runner()
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        completed_at = datetime.now(timezone.utc)
        summary = dict(res.get("summary") or {})
        summary["duration_ms"] = duration_ms
        issues = list(res.get("issues") or [])
        agent_state = {
            name: {
                "status": "completed",
                "issues_found": len(issues),
                "error": None,
                "started_at": started_at.isoformat(),
                "completed_at": completed_at.isoformat(),
                "duration_ms": duration_ms,
                "summary": summary,
            }
        }
        if state is not None and emit_stage:
            _emit_progress(state, emit_stage, agent_state)
        return issues, agent_state, {name: summary}
    except Exception as exc:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        completed_at = datetime.now(timezone.utc)
        logger.exception("conversation_agent_failed agent=%s error=%s", name, exc)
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
        if state is not None and emit_stage:
            _emit_progress(state, emit_stage, agent_state)
        return [], agent_state, {name: {"error": str(exc), "total_issues": 0, "duration_ms": duration_ms}}


def _begin_text_agents_stage(state: ConversationSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    stages = _mark_stage_and_emit(state, "running_text_agents", "running", records_processed=len(ds.records))
    pipeline_payload = build_pipeline_progress_payload(
        stages,
        current_stage_key="running_text_agents",
        records_processed=len(ds.records),
        total_records=len(ds.records),
        started_perf=float(state.get("started_perf") or time.perf_counter()),
    )
    return {
        "pipeline_stages": stages,
        "agent_states": {"_pipeline": pipeline_payload},
    }


def _run_missing_text_node(state: ConversationSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    issues, a_state, a_sum = _execute_single_agent(
        MissingTextAgent.agent_name,
        lambda: MissingTextAgent().detect(state["text_records"], file_type=ds.file_type, config=cfg),
        state=state,
        emit_stage="running_text_agents",
    )
    return {"raw_issues": issues, "agent_states": a_state, "agent_summaries": a_sum}


def _run_duplicate_text_node(state: ConversationSupervisorState) -> Dict[str, Any]:
    cfg = state.get("config") or {}
    issues, a_state, a_sum = _execute_single_agent(
        DuplicateTextAgent.agent_name,
        lambda: DuplicateTextAgent().detect(state["text_records"], config=cfg),
        state=state,
        emit_stage="running_text_agents",
    )
    return {"raw_issues": issues, "agent_states": a_state, "agent_summaries": a_sum}


def _run_text_noise_node(state: ConversationSupervisorState) -> Dict[str, Any]:
    cfg = state.get("config") or {}
    issues, a_state, a_sum = _execute_single_agent(
        TextNoiseAgent.agent_name,
        lambda: TextNoiseAgent().detect(state["text_records"], config=cfg),
        state=state,
        emit_stage="running_text_agents",
    )
    return {"raw_issues": issues, "agent_states": a_state, "agent_summaries": a_sum}


def _run_spelling_grammar_node(state: ConversationSupervisorState) -> Dict[str, Any]:
    cfg = state.get("config") or {}
    issues, a_state, a_sum = _execute_single_agent(
        SpellingGrammarAgent.agent_name,
        lambda: SpellingGrammarAgent().detect(state["text_records"], config=cfg),
        state=state,
        emit_stage="running_text_agents",
    )
    return {"raw_issues": issues, "agent_states": a_state, "agent_summaries": a_sum}


def _complete_text_agents_stage(state: ConversationSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    stages = _mark_stage_and_emit(state, "running_text_agents", "completed", records_processed=len(ds.records))
    pipeline_payload = build_pipeline_progress_payload(
        stages,
        current_stage_key="running_text_agents",
        records_processed=len(ds.records),
        total_records=len(ds.records),
        started_perf=float(state.get("started_perf") or time.perf_counter()),
    )
    return {
        "pipeline_stages": stages,
        "agent_states": {"_pipeline": pipeline_payload},
    }


def _run_structure_stage(state: ConversationSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    _mark_stage_and_emit(state, "checking_structure", "running", records_processed=len(ds.records))

    issues, a_state, a_sum = _execute_single_agent(
        ConversationStructureAgent.agent_name,
        lambda: ConversationStructureAgent().detect(ds, config=cfg),
        state=state,
        emit_stage="checking_structure",
    )
    stage_status = "failed" if a_state[ConversationStructureAgent.agent_name]["status"] == "failed" else "completed"
    err = a_state[ConversationStructureAgent.agent_name].get("error")
    stages = _mark_stage_and_emit(
        state,
        "checking_structure",
        stage_status,
        records_processed=len(ds.records),
        error=err,
        extra_agent_states=a_state,
    )
    if stage_status == "failed":
        raise RuntimeError(err or "Conversation Structure stage failed")
    a_state["_pipeline"] = build_pipeline_progress_payload(
        stages,
        current_stage_key="checking_structure",
        records_processed=len(ds.records),
        total_records=len(ds.records),
        started_perf=float(state.get("started_perf") or time.perf_counter()),
    )
    return {
        "pipeline_stages": stages,
        "raw_issues": issues,
        "agent_states": a_state,
        "agent_summaries": a_sum,
    }


def _run_consistency_stage(state: ConversationSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    _mark_stage_and_emit(state, "checking_consistency", "running", records_processed=len(ds.records))

    issues, a_state, a_sum = _execute_single_agent(
        ConversationConsistencyAgent.agent_name,
        lambda: ConversationConsistencyAgent().detect(ds, config=cfg),
        state=state,
        emit_stage="checking_consistency",
    )
    stage_status = "failed" if a_state[ConversationConsistencyAgent.agent_name]["status"] == "failed" else "completed"
    err = a_state[ConversationConsistencyAgent.agent_name].get("error")
    stages = _mark_stage_and_emit(
        state,
        "checking_consistency",
        stage_status,
        records_processed=len(ds.records),
        error=err,
        extra_agent_states=a_state,
    )
    if stage_status == "failed":
        raise RuntimeError(err or "Conversation Consistency stage failed")
    a_state["_pipeline"] = build_pipeline_progress_payload(
        stages,
        current_stage_key="checking_consistency",
        records_processed=len(ds.records),
        total_records=len(ds.records),
        started_perf=float(state.get("started_perf") or time.perf_counter()),
    )
    return {
        "pipeline_stages": stages,
        "raw_issues": issues,
        "agent_states": a_state,
        "agent_summaries": a_sum,
    }


def _default_confidence_for_text_issue(issue: Dict[str, Any]) -> float:
    cat = str(issue.get("issue_category") or "")
    itype = str(issue.get("issue_type") or "")
    if cat == "missing_text":
        return 0.96
    if cat == "duplicate_text":
        if itype == "exact_duplicate":
            return 0.96
        if itype == "normalized_duplicate":
            return 0.86
        return float(issue.get("similarity_score") or 0.76)
    if cat == "text_noise":
        return 0.90
    if cat == "spelling_grammar":
        return 0.84 if issue.get("suggested_correction") else 0.74
    return 0.80


def _build_occurrence_entry(rec: Any, idx_pos: int) -> Dict[str, Any]:
    return {
        "record_id": rec.record_id,
        "row_number": rec.row_number,
        "conversation_id": rec.conversation_id,
        "turn_number": rec.turn_number,
        "speaker_role": rec.speaker_role,
        "message": rec.message,
        "timestamp": rec.timestamp,
        "is_first": idx_pos == 0,
    }


def _aggregate_and_deduplicate(state: ConversationSupervisorState) -> Dict[str, Any]:
    """Consolidate Text & Conversation agent issues into a single normalized schema without duplicates."""
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    _mark_stage_and_emit(state, "consolidating_issues", "running", records_processed=len(ds.records))

    raw_issues = list(state.get("raw_issues") or [])
    agent_states = dict(state.get("agent_states") or {})
    agent_summaries = dict(state.get("agent_summaries") or {})

    rec_by_row = {r.row_number: r for r in ds.records}
    rec_by_id = {r.record_id: r for r in ds.records}

    # Build exact & normalized occurrence groups for rich duplicate-resolution UX
    exact_text_groups: Dict[str, List[Any]] = defaultdict(list)
    norm_text_groups: Dict[str, List[Any]] = defaultdict(list)
    for rec in ds.records:
        if rec.message is not None and rec.message.strip() != "":
            exact_text_groups[rec.message].append(rec)
            nk = normalize_for_matching(rec.message, cfg)
            if nk:
                norm_text_groups[nk].append(rec)

    empty_row_nums = {
        iss.get("row_number")
        for iss in raw_issues
        if iss.get("issue_category") == "missing_text" and iss.get("row_number") is not None
    }

    seen_keys: set[Tuple[Any, ...]] = set()
    deduped: List[Dict[str, Any]] = []

    for iss in raw_issues:
        cat = str(iss.get("issue_category") or "")
        itype = str(iss.get("issue_type") or "")
        rec_id = str(iss.get("record_id") or "")
        row_num = iss.get("row_number")
        matched_id = iss.get("matched_record_id")
        field_name = iss.get("field_name")

        if cat in {"text_noise", "spelling_grammar"} and row_num in empty_row_nums:
            continue

        dedup_key = (cat, itype, rec_id, row_num, field_name, matched_id)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        rec = rec_by_row.get(row_num) if row_num is not None else rec_by_id.get(rec_id)
        conv_id = iss.get("conversation_id") or (rec.conversation_id if rec else None)
        turn_num = iss.get("turn_number") or (rec.turn_number if rec else None)
        speaker_role = iss.get("speaker_role") or (rec.speaker_role if rec else None)

        orig_val = iss.get("original_value")
        if orig_val is None and "original_text" in iss:
            orig_val = iss.get("original_text")
        matched_val = iss.get("matched_value")
        if matched_val is None and "matched_text" in iss:
            matched_val = iss.get("matched_text")

        details = dict(iss.get("details") or {})
        evidence = dict(iss.get("evidence") or {})
        if not evidence:
            evidence = {
                "rule": f"{cat}:{itype}",
                "details": details,
                "conversation_id": conv_id,
                "turn_number": turn_num,
                "speaker_role": speaker_role,
            }

        # Enrich cross-row duplicates with full occurrence list & original vs copy row IDs
        if cat == "duplicate_text" and details.get("duplicate_method") != "intra_record_sentence":
            group_recs: List[Any] = []
            if itype == "exact_duplicate" and rec and rec.message in exact_text_groups:
                group_recs = sorted(exact_text_groups[rec.message], key=lambda r: r.row_number)
            elif itype == "normalized_duplicate" and rec and rec.message:
                nk = normalize_for_matching(rec.message, cfg)
                if nk in norm_text_groups:
                    group_recs = sorted(norm_text_groups[nk], key=lambda r: r.row_number)
            if len(group_recs) < 2:
                anchor_rec = rec_by_id.get(str(matched_id or "")) or rec_by_row.get(details.get("anchor_row_number"))
                pair_list = []
                if anchor_rec is not None:
                    pair_list.append(anchor_rec)
                if rec is not None and (anchor_rec is None or rec.row_number != anchor_rec.row_number):
                    pair_list.append(rec)
                group_recs = sorted(pair_list, key=lambda r: r.row_number)

            if len(group_recs) >= 2:
                occurrences = [_build_occurrence_entry(r, idx_o) for idx_o, r in enumerate(group_recs)]
                evidence["occurrences"] = occurrences
                evidence["original_row_number"] = occurrences[0]["row_number"]
                evidence["original_record_id"] = occurrences[0]["record_id"]
                evidence["copy_row_numbers"] = [o["row_number"] for o in occurrences[1:]]
                evidence["copy_record_ids"] = [o["record_id"] for o in occurrences[1:]]
                details["anchor_row_number"] = occurrences[0]["row_number"]
                details["anchor_record_id"] = occurrences[0]["record_id"]
                details["group_row_numbers"] = [o["row_number"] for o in occurrences]

        conf = iss.get("confidence")
        confidence = round(float(conf), 3) if conf is not None else _default_confidence_for_text_issue(iss)

        deduped.append(
            {
                "agent_name": iss.get("agent_name", "Conversational Agent"),
                "issue_category": cat,
                "issue_type": itype,
                "severity": str(iss.get("severity") or "medium").lower(),
                "conversation_id": conv_id,
                "record_id": rec_id,
                "row_number": row_num,
                "turn_number": turn_num,
                "speaker_role": speaker_role,
                "field_name": field_name,
                "original_value": None if orig_val is None else str(orig_val),
                "original_text": iss.get("original_text"),
                "matched_record_id": matched_id,
                "matched_value": None if matched_val is None else str(matched_val),
                "matched_text": iss.get("matched_text"),
                "similarity_score": iss.get("similarity_score"),
                "suggested_correction": iss.get("suggested_correction"),
                "confidence": confidence,
                "explanation": str(iss.get("explanation") or ""),
                "evidence": evidence,
                "details": details,
            }
        )

    category_counts = {
        "conversation_structure": 0,
        "conversation_consistency": 0,
        "missing_text": 0,
        "duplicate_text": 0,
        "text_noise": 0,
        "spelling_grammar": 0,
    }
    severity_counts = {"high": 0, "medium": 0, "low": 0}
    affected_conversations: set[str] = set()
    affected_rows: set[int] = set()

    for item in deduped:
        c = item["issue_category"]
        category_counts[c] = category_counts.get(c, 0) + 1
        sev = item["severity"]
        severity_counts[sev] = severity_counts.get(sev, 0) + 1
        if item.get("conversation_id"):
            affected_conversations.add(str(item["conversation_id"]))
        if item.get("row_number") is not None:
            affected_rows.add(int(item["row_number"]))

    failed_agents = [n for n, st in agent_states.items() if isinstance(st, dict) and st.get("status") == "failed"]

    summary_report = {
        "total_records": len(ds.records),
        "total_conversations": ds.conversation_stats.get("total_conversations", 0),
        "total_issues": len(deduped),
        "deduplicated_removed": len(raw_issues) - len(deduped),
        "affected_conversations": len(affected_conversations),
        "affected_rows": len(affected_rows),
        "category_counts": category_counts,
        "severity_counts": severity_counts,
        "conversation_stats": ds.conversation_stats,
        "agent_summaries": agent_summaries,
        "failed_agents": failed_agents,
        "reused_text_agents": CONVERSATION_REUSED_TEXT_AGENTS,
        "new_conversation_agents": CONVERSATION_NEW_AGENTS,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    stages = _mark_stage_and_emit(state, "consolidating_issues", "completed", records_processed=len(ds.records))
    agent_states["_pipeline"] = build_pipeline_progress_payload(
        stages,
        current_stage_key="consolidating_issues",
        records_processed=len(ds.records),
        total_records=len(ds.records),
        started_perf=float(state.get("started_perf") or time.perf_counter()),
    )
    return {
        "pipeline_stages": stages,
        "deduplicated_issues": deduped,
        "summary_report": summary_report,
        "agent_states": agent_states,
    }


def _run_dqs_stage(state: ConversationSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    issues = state.get("deduplicated_issues") or []
    _mark_stage_and_emit(state, "calculating_dqs", "running", records_processed=len(ds.records))

    before_eval = compute_conversation_quality_scores(
        total_records=len(ds.records),
        total_conversations=ds.conversation_stats.get("total_conversations", 0),
        issues=issues,
        stage="before_correction",
        dataset_version="original",
    )

    stages = _mark_stage_and_emit(state, "calculating_dqs", "completed", records_processed=len(ds.records))
    pipeline_payload = build_pipeline_progress_payload(
        stages,
        current_stage_key="calculating_dqs",
        records_processed=len(ds.records),
        total_records=len(ds.records),
        started_perf=float(state.get("started_perf") or time.perf_counter()),
    )
    return {
        "pipeline_stages": stages,
        "before_eval": before_eval,
        "agent_states": {"_pipeline": pipeline_payload},
    }


def _build_conversation_suggestion(
    issue: Dict[str, Any],
    issue_index: int,
    text_corr_agent: TextCorrectionAgent,
) -> Dict[str, Any]:
    cat = issue["issue_category"]
    itype = issue["issue_type"]

    if cat in {"missing_text", "duplicate_text", "text_noise", "spelling_grammar"}:
        text_issue_payload = {
            "issue_category": cat,
            "issue_type": itype,
            "severity": issue["severity"],
            "record_id": issue["record_id"],
            "row_number": issue.get("row_number"),
            "field_name": issue.get("field_name"),
            "original_text": issue.get("original_value"),
            "matched_record_id": issue.get("matched_record_id"),
            "matched_text": issue.get("matched_value"),
            "similarity_score": issue.get("similarity_score"),
            "suggested_correction": issue.get("suggested_correction"),
            "details": issue.get("details") or {},
            "explanation": issue.get("explanation") or "",
        }
        prop = text_corr_agent._build_suggestion_from_issue(text_issue_payload, issue_index)
        if prop is not None:
            rec_act = prop["recommended_action"]
            suggested_val = prop.get("suggested_text")
            req_manual = bool(prop.get("requires_manual_review", True))

            if cat == "duplicate_text":
                rec_act = "keep_both"
                req_manual = True
                is_intra = (issue.get("details") or {}).get("duplicate_method") == "intra_record_sentence"
                if is_intra:
                    available_actions = [
                        {"key": "edit_value", "label": "Deduplicate Repeated Sentence"},
                        {"key": "keep_both", "label": "Keep Text As-Is"},
                        {"key": "skip_record", "label": "Skip Record"},
                    ]
                else:
                    available_actions = [
                        {"key": "keep_both", "label": "Keep Both (Preserve All)"},
                        {"key": "keep_one", "label": "Keep One (Choose Retained Row)"},
                        {"key": "delete_copies", "label": "Delete Copies (Keep First Occurrence)"},
                        {"key": "skip_record", "label": "Skip Record"},
                    ]
                reasoning = (
                    prop["reasoning"]
                    + " Preserved by default so duplicate turns require explicit user resolution (Keep Both, Keep One, or Delete Copies)."
                )
            elif cat == "missing_text":
                rec_act = "fill_missing_value" if suggested_val else "manual_review"
                req_manual = True
                available_actions = [
                    {"key": "fill_missing_value", "label": "Fill Missing Message"},
                    {"key": "skip_record", "label": "Skip Record"},
                    {"key": "remove_row", "label": "Remove Row (Requires Confirmation)"},
                ]
                reasoning = prop["reasoning"]
            else:
                rec_act = "edit_value" if suggested_val is not None else "manual_review"
                available_actions = [
                    {"key": "edit_value", "label": "Apply Suggested Text Cleanup"},
                    {"key": "skip_record", "label": "Skip Record"},
                ]
                reasoning = prop["reasoning"]

            ev = dict(prop.get("evidence") or {})
            iss_ev = dict(issue.get("evidence") or {})
            for extra_k in (
                "occurrences",
                "original_row_number",
                "original_record_id",
                "copy_row_numbers",
                "copy_record_ids",
            ):
                if extra_k in iss_ev:
                    ev[extra_k] = iss_ev[extra_k]
            ev["available_actions"] = available_actions
            ev["conversation_id"] = issue.get("conversation_id")
            return {
                "issue_index": issue_index,
                "agent_name": issue["agent_name"],
                "issue_category": cat,
                "issue_type": itype,
                "severity": issue["severity"],
                "conversation_id": issue.get("conversation_id"),
                "record_id": issue["record_id"],
                "row_number": issue.get("row_number"),
                "field_name": issue.get("field_name"),
                "original_value": issue.get("original_value"),
                "suggested_value": suggested_val,
                "matched_record_id": issue.get("matched_record_id"),
                "matched_value": issue.get("matched_value"),
                "recommended_action": rec_act,
                "reasoning": reasoning,
                "evidence": ev,
                "confidence": float(prop.get("confidence", issue.get("confidence", 0.75))),
                "requires_manual_review": req_manual,
            }

    suggested_val = issue.get("suggested_correction")
    conf = float(issue.get("confidence") or 0.80)
    req_manual = True
    rec_act = "manual_review"
    available_actions = [
        {"key": "edit_value", "label": "Edit Field Value"},
        {"key": "skip_record", "label": "Skip (Keep Unchanged)"},
    ]

    if itype in {"duplicate_turn_number", "incorrect_turn_sequence", "turn_sequence_gap", "missing_turn_number"}:
        if suggested_val is not None:
            rec_act = "renumber_turn"
            req_manual = itype in {"missing_turn_number", "turn_sequence_gap"}
            available_actions = [
                {"key": "renumber_turn", "label": f"Assign Turn '{suggested_val}'"},
                {"key": "edit_value", "label": "Edit Turn Number"},
                {"key": "skip_record", "label": "Skip (Keep Unchanged)"},
            ]
        else:
            rec_act = "fill_missing_value" if itype == "missing_turn_number" else "manual_review"
            available_actions = [
                {"key": "edit_value", "label": "Enter Turn Number"},
                {"key": "skip_record", "label": "Skip (Keep Unchanged)"},
            ]
    elif itype == "missing_conversation_id":
        rec_act = "fill_missing_value" if suggested_val else "manual_review"
        available_actions = [
            {"key": "fill_missing_value", "label": "Assign Conversation ID"},
            {"key": "skip_record", "label": "Skip (Keep Unchanged)"},
        ]
    elif itype == "invalid_speaker_role":
        if suggested_val is not None:
            rec_act = "normalize_role"
            req_manual = conf < 0.88
            available_actions = [
                {"key": "normalize_role", "label": f"Normalize Role to '{suggested_val}'"},
                {"key": "edit_value", "label": "Edit Speaker Role"},
                {"key": "skip_record", "label": "Skip (Keep Unchanged)"},
            ]
        else:
            rec_act = "manual_review"
            available_actions = [
                {"key": "edit_value", "label": "Edit Speaker Role"},
                {"key": "skip_record", "label": "Skip (Keep Unchanged)"},
            ]
    elif itype in {"missing_timestamp", "invalid_timestamp", "inconsistent_timestamp_ordering"}:
        rec_act = "normalize_timestamp" if suggested_val else "manual_review"
        available_actions = [
            {"key": "normalize_timestamp", "label": "Update / Fix Timestamp"},
            {"key": "skip_record", "label": "Skip (Keep Unchanged)"},
        ]

    evidence = dict(issue.get("evidence") or {})
    evidence["available_actions"] = available_actions
    evidence["conversation_id"] = issue.get("conversation_id")

    return {
        "issue_index": issue_index,
        "agent_name": issue["agent_name"],
        "issue_category": cat,
        "issue_type": itype,
        "severity": issue["severity"],
        "conversation_id": issue.get("conversation_id"),
        "record_id": issue["record_id"],
        "row_number": issue.get("row_number"),
        "field_name": issue.get("field_name"),
        "original_value": issue.get("original_value"),
        "suggested_value": suggested_val,
        "matched_record_id": issue.get("matched_record_id"),
        "matched_value": issue.get("matched_value"),
        "recommended_action": rec_act,
        "reasoning": issue["explanation"],
        "evidence": evidence,
        "confidence": conf,
        "requires_manual_review": req_manual,
    }


def _run_supervisor_finalize_node(state: ConversationSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    if state.get("skip_correction_agent"):
        stages = _mark_stage_and_emit(state, "finalizing_analysis", "completed", records_processed=len(ds.records))
        return {"correction_suggestions": [], "pipeline_stages": stages}

    issues = state.get("deduplicated_issues") or []
    agent_states = dict(state.get("agent_states") or {})
    summary_report = dict(state.get("summary_report") or {})
    t0 = time.perf_counter()
    started_at = datetime.now(timezone.utc)
    _mark_stage_and_emit(state, "finalizing_analysis", "running", records_processed=len(ds.records))

    text_corr = TextCorrectionAgent()
    suggestions: List[Dict[str, Any]] = []
    safe_bulk = 0
    manual_rev = 0
    for idx, issue in enumerate(issues):
        sugg = _build_conversation_suggestion(issue, idx, text_corr)
        suggestions.append(sugg)
        if not sugg["requires_manual_review"] and sugg["confidence"] >= 0.85:
            safe_bulk += 1
        else:
            manual_rev += 1

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    completed_at = datetime.now(timezone.utc)
    sup_summary = {
        "total_suggestions": len(suggestions),
        "safe_bulk_eligible": safe_bulk,
        "manual_review_required": manual_rev,
        "duration_ms": duration_ms,
    }
    agent_states["Conversational Supervisor Agent"] = {
        "status": "completed",
        "issues_found": len(issues),
        "error": None,
        "started_at": started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "duration_ms": duration_ms,
        "summary": sup_summary,
    }
    summary_report["correction_summary"] = sup_summary

    stages = _mark_stage_and_emit(
        state,
        "finalizing_analysis",
        "completed",
        records_processed=len(ds.records),
        extra_agent_states=agent_states,
    )
    agent_states["_pipeline"] = build_pipeline_progress_payload(
        stages,
        current_stage_key="finalizing_analysis",
        records_processed=len(ds.records),
        total_records=len(ds.records),
        started_perf=float(state.get("started_perf") or time.perf_counter()),
    )

    return {
        "pipeline_stages": stages,
        "correction_suggestions": suggestions,
        "agent_states": agent_states,
        "summary_report": summary_report,
    }


class ConversationalSupervisorAgent:
    """Builds and executes the compiled LangGraph Conversational Quality Pipeline."""

    agent_name = "Conversational Supervisor Agent"

    def __init__(self) -> None:
        graph = StateGraph(ConversationSupervisorState)
        graph.add_node("begin_text_agents", _begin_text_agents_stage)
        graph.add_node("missing_text_agent", _run_missing_text_node)
        graph.add_node("duplicate_text_agent", _run_duplicate_text_node)
        graph.add_node("text_noise_agent", _run_text_noise_node)
        graph.add_node("spelling_grammar_agent", _run_spelling_grammar_node)
        graph.add_node("complete_text_agents", _complete_text_agents_stage)
        graph.add_node("checking_structure", _run_structure_stage)
        graph.add_node("checking_consistency", _run_consistency_stage)
        graph.add_node("consolidating_issues", _aggregate_and_deduplicate)
        graph.add_node("calculating_dqs", _run_dqs_stage)
        graph.add_node("finalizing_analysis", _run_supervisor_finalize_node)

        graph.add_edge(START, "begin_text_agents")
        graph.add_edge("begin_text_agents", "missing_text_agent")
        graph.add_edge("begin_text_agents", "duplicate_text_agent")
        graph.add_edge("begin_text_agents", "text_noise_agent")
        graph.add_edge("begin_text_agents", "spelling_grammar_agent")
        graph.add_edge("missing_text_agent", "complete_text_agents")
        graph.add_edge("duplicate_text_agent", "complete_text_agents")
        graph.add_edge("text_noise_agent", "complete_text_agents")
        graph.add_edge("spelling_grammar_agent", "complete_text_agents")
        graph.add_edge("complete_text_agents", "checking_structure")
        graph.add_edge("checking_structure", "checking_consistency")
        graph.add_edge("checking_consistency", "consolidating_issues")
        graph.add_edge("consolidating_issues", "calculating_dqs")
        graph.add_edge("calculating_dqs", "finalizing_analysis")
        graph.add_edge("finalizing_analysis", END)
        self._app = graph.compile()

    def run(
        self,
        *,
        preprocessed: PreprocessedConversationDataset,
        config: Dict[str, Any] | None = None,
        progress_callback: Optional[ProgressCallback] = None,
        skip_correction_agent: bool = False,
        initial_stages: Optional[Dict[str, Dict[str, Any]]] = None,
        started_perf: Optional[float] = None,
    ) -> Dict[str, Any]:
        callback_id: Optional[str] = None
        if progress_callback is not None:
            callback_id = f"conv_{id(preprocessed)}_{time.monotonic_ns()}"
            with _CONV_REGISTRY_LOCK:
                _CONV_CALLBACK_REGISTRY[callback_id] = progress_callback

        try:
            stages = initial_stages or initial_pipeline_stages()
            if stages.get("preprocessing", {}).get("status") != "completed":
                now_iso = datetime.now(timezone.utc).isoformat()
                stages["preprocessing"] = {
                    "key": "preprocessing",
                    "label": "Preprocessing Dataset",
                    "status": "completed",
                    "started_at": now_iso,
                    "completed_at": now_iso,
                    "error": None,
                }
            perf_t0 = started_perf or time.perf_counter()
            init_states = initial_conversation_agent_states(
                total_records=len(preprocessed.records),
                started_perf=perf_t0,
            )
            init_states["_pipeline"] = build_pipeline_progress_payload(
                stages,
                current_stage_key="running_text_agents",
                records_processed=len(preprocessed.records),
                total_records=len(preprocessed.records),
                started_perf=perf_t0,
            )
            final_state = self._app.invoke(
                {
                    "callback_id": callback_id,
                    "preprocessed": preprocessed,
                    "text_records": preprocessed.to_text_records(),
                    "config": dict(config or {}),
                    "started_perf": perf_t0,
                    "pipeline_stages": stages,
                    "agent_states": init_states,
                    "raw_issues": [],
                    "agent_summaries": {},
                    "skip_correction_agent": skip_correction_agent,
                }
            )
            return {
                "agent_states": final_state.get("agent_states") or {},
                "issues": final_state.get("deduplicated_issues") or [],
                "before_eval": final_state.get("before_eval") or {},
                "suggestions": final_state.get("correction_suggestions") or [],
                "summary_report": final_state.get("summary_report") or {},
            }
        finally:
            if callback_id is not None:
                with _CONV_REGISTRY_LOCK:
                    _CONV_CALLBACK_REGISTRY.pop(callback_id, None)


_SUPERVISOR_SINGLETON: Optional[ConversationalSupervisorAgent] = None


def run_conversational_detection_pipeline(
    preprocessed: PreprocessedConversationDataset,
    config: Dict[str, Any] | None = None,
    progress_callback: Optional[ProgressCallback] = None,
    skip_correction_agent: bool = False,
    initial_stages: Optional[Dict[str, Dict[str, Any]]] = None,
    started_perf: Optional[float] = None,
) -> Dict[str, Any]:
    global _SUPERVISOR_SINGLETON
    if _SUPERVISOR_SINGLETON is None:
        _SUPERVISOR_SINGLETON = ConversationalSupervisorAgent()
    return _SUPERVISOR_SINGLETON.run(
        preprocessed=preprocessed,
        config=config,
        progress_callback=progress_callback,
        skip_correction_agent=skip_correction_agent,
        initial_stages=initial_stages,
        started_perf=started_perf,
    )
