"""Conversational Data Quality Analysis, Correction Review, Apply, Undo & DQS Service."""

from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime, timezone
import io
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from fastapi import HTTPException, status
import openpyxl
from sqlalchemy import desc
from sqlalchemy.orm import Session, sessionmaker

from app.agents.conversational.conversational_supervisor import (
    build_pipeline_progress_payload,
    initial_conversation_agent_states,
    initial_pipeline_stages,
    run_conversational_detection_pipeline,
)
from app.evaluation.efficiency_metrics import track_pipeline_resources
from app.models.conversation_dataset import (
    ConversationAnalysisRun,
    ConversationCleanedExport,
    ConversationCorrectionDecision,
    ConversationCorrectionSuggestion,
    ConversationDataset,
    ConversationQualityIssue,
)
from app.models.user import User
from app.services.conversation_evaluation_service import (
    build_conversation_quality_comparison,
    compute_conversation_quality_scores,
)
from app.services.conversation_preprocessing import (
    preprocess_conversation_bytes,
    preprocess_conversation_file,
)
from app.services.file_service import (
    delete_cleaned_file,
    resolve_safe_conversation_path,
    save_cleaned_file,
)

logger = logging.getLogger(__name__)
_CONV_PROGRESS_LOCK = threading.Lock()

CONVERSATION_MEDIA_TYPES = {
    "csv": "text/csv; charset=utf-8",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "json": "application/json; charset=utf-8",
    "jsonl": "application/x-ndjson; charset=utf-8",
}

_KEEP_UNCHANGED_ACTIONS = {"keep_both", "skip_record", "manual_review"}


def make_conversation_session_factory(db: Session) -> Callable[[], Session]:
    bind = db.get_bind()
    return sessionmaker(autocommit=False, autoflush=False, bind=bind)


def compute_conversation_suggestion_counts(
    suggestions: List[ConversationCorrectionSuggestion],
) -> Dict[str, int]:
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
                and s.recommended_action != "remove_row"
            ):
                counts["safe_bulk_pending"] += 1
            else:
                counts["manual_review_pending"] += 1
    return counts


def execute_conversation_analysis_run(
    run_id: int,
    session_factory: Callable[[], Session],
) -> None:
    """Execute Conversational LangGraph Supervisor pipeline with genuine stage progress & Before DQS."""
    started_perf = time.perf_counter()
    with session_factory() as db:
        run = db.query(ConversationAnalysisRun).filter(ConversationAnalysisRun.id == run_id).first()
        if not run:
            return
        dataset = (
            db.query(ConversationDataset)
            .filter(ConversationDataset.id == run.conversation_dataset_id)
            .first()
        )
        if not dataset:
            stages = initial_pipeline_stages()
            stages["preprocessing"]["status"] = "failed"
            stages["preprocessing"]["error"] = "Associated conversational dataset not found."
            agent_states = initial_conversation_agent_states(started_perf=started_perf)
            agent_states["_pipeline"] = build_pipeline_progress_payload(
                stages,
                current_stage_key="preprocessing",
                records_processed=0,
                total_records=0,
                started_perf=started_perf,
            )
            run.status = "failed"
            run.current_stage = "failed"
            run.agent_states = agent_states
            run.error_message = "Associated conversational dataset not found."
            run.completed_at = datetime.now(timezone.utc)
            db.commit()
            return

        stored_filename = dataset.stored_filename
        file_type = dataset.file_type
        run_config = dict(run.config or {})
        conv_col = run.conversation_column
        turn_col = run.turn_column
        speaker_col = run.speaker_column
        msg_col = run.message_column
        ts_col = run.timestamp_column
        expected_total = int(dataset.total_records or 0)

        stages = initial_pipeline_stages()
        stages["preprocessing"]["status"] = "running"
        stages["preprocessing"]["started_at"] = datetime.now(timezone.utc).isoformat()
        init_states = initial_conversation_agent_states(
            total_records=expected_total,
            started_perf=started_perf,
        )
        init_states["_pipeline"] = build_pipeline_progress_payload(
            stages,
            current_stage_key="preprocessing",
            records_processed=0,
            total_records=expected_total,
            started_perf=started_perf,
        )

        run.status = "processing"
        run.current_stage = "preprocessing"
        run.agent_states = init_states
        db.commit()

    def _on_progress(stage: str, agent_updates: Dict[str, Any]) -> None:
        with _CONV_PROGRESS_LOCK:
            try:
                with session_factory() as pdb:
                    prun = pdb.query(ConversationAnalysisRun).filter(ConversationAnalysisRun.id == run_id).first()
                    if prun:
                        prun.current_stage = stage
                        merged = dict(prun.agent_states or {})
                        merged.update(agent_updates)
                        prun.agent_states = merged
                        pdb.commit()
            except Exception:
                pass

    try:
        file_path = resolve_safe_conversation_path(stored_filename)
        preprocessed = preprocess_conversation_file(
            file_path=file_path,
            file_type=file_type,
            selected_conversation_column=conv_col,
            selected_turn_column=turn_col,
            selected_speaker_column=speaker_col,
            selected_message_column=msg_col,
            selected_timestamp_column=ts_col,
        )

        stages["preprocessing"]["status"] = "completed"
        stages["preprocessing"]["completed_at"] = datetime.now(timezone.utc).isoformat()
        _on_progress(
            "preprocessing",
            {
                "_pipeline": build_pipeline_progress_payload(
                    stages,
                    current_stage_key="preprocessing",
                    records_processed=len(preprocessed.records),
                    total_records=len(preprocessed.records),
                    started_perf=started_perf,
                )
            },
        )

        with track_pipeline_resources() as exec_telemetry:
            pipeline_out = run_conversational_detection_pipeline(
                preprocessed=preprocessed,
                config=run_config,
                progress_callback=_on_progress,
                skip_correction_agent=False,
                initial_stages=stages,
                started_perf=started_perf,
            )
        issues_payload = pipeline_out["issues"]
        suggestions_payload = pipeline_out["suggestions"]
        summary_report = dict(pipeline_out["summary_report"] or {})
        final_agent_states = dict(pipeline_out["agent_states"] or {})
        before_eval = dict(pipeline_out.get("before_eval") or {}) or compute_conversation_quality_scores(
            total_records=len(preprocessed.records),
            total_conversations=preprocessed.conversation_stats.get("total_conversations", 0),
            issues=issues_payload,
            stage="before_correction",
            dataset_version="original",
        )
        summary_report["quality_evaluation"] = {
            "before": before_eval,
            "after": None,
            "comparison": None,
            "exports": {},
        }
        summary_report["correction_history"] = []
        summary_report["execution_metrics"] = {
            "wall_clock_ms": exec_telemetry.get("wall_clock_ms"),
            "heap_memory_mb": exec_telemetry.get("heap_memory_mb"),
            "process_memory_mb": exec_telemetry.get("process_memory_mb"),
        }

        with session_factory() as db:
            run = db.query(ConversationAnalysisRun).filter(ConversationAnalysisRun.id == run_id).first()
            if not run:
                return
            dataset_id = run.conversation_dataset_id

            issue_objs = [
                ConversationQualityIssue(
                    conversation_analysis_run_id=run_id,
                    conversation_dataset_id=dataset_id,
                    agent_name=str(iss.get("agent_name", "Conversational Agent"))[:80],
                    issue_category=str(iss.get("issue_category", "conversation_structure"))[:64],
                    issue_type=str(iss.get("issue_type", "unknown"))[:64],
                    severity=str(iss.get("severity", "medium"))[:24],
                    conversation_id=iss.get("conversation_id"),
                    record_id=str(iss.get("record_id", ""))[:128],
                    row_number=iss.get("row_number"),
                    turn_number=None if iss.get("turn_number") is None else str(iss.get("turn_number"))[:64],
                    speaker_role=None if iss.get("speaker_role") is None else str(iss.get("speaker_role"))[:128],
                    field_name=iss.get("field_name"),
                    original_value=iss.get("original_value"),
                    matched_record_id=iss.get("matched_record_id"),
                    matched_value=iss.get("matched_value"),
                    similarity_score=iss.get("similarity_score"),
                    suggested_correction=iss.get("suggested_correction"),
                    confidence=float(iss.get("confidence", 0.75)),
                    explanation=str(iss.get("explanation", "")),
                    evidence=dict(iss.get("evidence") or {}),
                    details=dict(iss.get("details") or {}),
                )
                for iss in issues_payload
            ]
            if issue_objs:
                db.add_all(issue_objs)
                db.flush()

            sugg_objs = [
                ConversationCorrectionSuggestion(
                    conversation_analysis_run_id=run_id,
                    conversation_dataset_id=dataset_id,
                    issue_id=(
                        issue_objs[int(s["issue_index"])].id
                        if s.get("issue_index") is not None and int(s["issue_index"]) < len(issue_objs)
                        else None
                    ),
                    agent_name=str(s.get("agent_name", "Conversational Supervisor Agent"))[:80],
                    issue_category=str(s["issue_category"])[:64],
                    issue_type=str(s["issue_type"])[:64],
                    severity=str(s.get("severity", "medium"))[:24],
                    conversation_id=s.get("conversation_id"),
                    record_id=str(s["record_id"])[:128],
                    row_number=s.get("row_number"),
                    field_name=s.get("field_name"),
                    original_value=s.get("original_value"),
                    suggested_value=s.get("suggested_value"),
                    edited_value=None,
                    matched_record_id=s.get("matched_record_id"),
                    matched_value=s.get("matched_value"),
                    recommended_action=str(s["recommended_action"])[:64],
                    reasoning=str(s["reasoning"]),
                    evidence=dict(s.get("evidence") or {}),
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
            run.total_conversations = preprocessed.conversation_stats.get("total_conversations", 0)
            run.total_issues = len(issue_objs)
            run.error_message = None
            run.completed_at = datetime.now(timezone.utc)
            db.commit()
    except Exception as exc:
        logger.exception("conversation_analysis_run_failed run_id=%s error=%s", run_id, exc)
        with session_factory() as err_db:
            run = err_db.query(ConversationAnalysisRun).filter(ConversationAnalysisRun.id == run_id).first()
            if run:
                cur_states = dict(run.agent_states or {})
                pipe = dict(cur_states.get("_pipeline") or {})
                cur_key = pipe.get("current_stage_key") or run.current_stage or "preprocessing"
                stage_list = list(pipe.get("stages") or [])
                now_iso = datetime.now(timezone.utc).isoformat()
                for st in stage_list:
                    if st.get("key") == cur_key or st.get("status") == "running":
                        st["status"] = "failed"
                        st["completed_at"] = now_iso
                        st["error"] = str(exc)[:500]
                if stage_list:
                    pipe["stages"] = stage_list
                    pipe["current_stage_key"] = cur_key
                    pipe["elapsed_ms"] = round((time.perf_counter() - started_perf) * 1000.0, 1)
                    cur_states["_pipeline"] = pipe
                    run.agent_states = cur_states
                run.status = "failed"
                run.current_stage = "failed"
                run.error_message = str(exc)[:2000]
                run.completed_at = datetime.now(timezone.utc)
                err_db.commit()


def _extract_duplicate_occurrences(suggestion: ConversationCorrectionSuggestion) -> List[Dict[str, Any]]:
    ev = dict(suggestion.evidence or {})
    occurrences = list(ev.get("occurrences") or [])
    if len(occurrences) >= 2:
        return occurrences

    ref = dict(ev.get("reference_values") or {})
    anchor_row = ev.get("original_row_number") or ref.get("anchor_row_number")
    anchor_rec_id = ev.get("original_record_id") or suggestion.matched_record_id
    out: List[Dict[str, Any]] = []
    if anchor_rec_id or anchor_row is not None:
        out.append(
            {
                "record_id": str(anchor_rec_id or f"row_{anchor_row}"),
                "row_number": int(anchor_row) if anchor_row is not None else None,
                "is_first": True,
            }
        )
    if suggestion.row_number is not None or suggestion.record_id:
        if not out or out[0].get("row_number") != suggestion.row_number:
            out.append(
                {
                    "record_id": str(suggestion.record_id),
                    "row_number": int(suggestion.row_number) if suggestion.row_number is not None else None,
                    "is_first": False,
                }
            )
    return sorted(out, key=lambda o: (o.get("row_number") if o.get("row_number") is not None else 10**9))


def decide_conversation_suggestion(
    suggestion: ConversationCorrectionSuggestion,
    current_user: User,
    decision: str,
    edited_value: Optional[str],
    selected_action: Optional[str],
    confirm_destructive: bool,
    notes: Optional[str],
    db: Session,
    retained_record_id: Optional[str] = None,
    retained_row_number: Optional[int] = None,
) -> ConversationCorrectionSuggestion:
    if suggestion.status == "applied":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Already-applied corrections cannot be modified directly. Use Undo first.",
        )

    action = (selected_action or suggestion.recommended_action or "").strip()
    ev = dict(suggestion.evidence or {})

    if decision == "approved":
        if action in {"remove_row", "keep_one", "delete_copies"} and not confirm_destructive:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Action '{action}' deletes row(s) from the cleaned export and requires explicit confirmation (confirm_destructive=true).",
            )
        if action in {"edit_value", "fill_missing_value", "renumber_turn", "normalize_role", "normalize_timestamp"}:
            final_val = edited_value if edited_value is not None else (suggestion.edited_value or suggestion.suggested_value)
            if final_val is None or str(final_val).strip() == "":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Please provide a non-empty value before approving this edit.",
                )

    before_val = suggestion.edited_value or suggestion.suggested_value or suggestion.original_value

    if action in {"keep_both", "keep_one", "delete_copies"}:
        occurrences = _extract_duplicate_occurrences(suggestion)
        if action == "keep_both":
            ev["retained_row_numbers"] = [o["row_number"] for o in occurrences if o.get("row_number") is not None]
            ev["retained_record_ids"] = [o["record_id"] for o in occurrences if o.get("record_id")]
            ev["removed_row_numbers"] = []
            ev["removed_record_ids"] = []
        elif action == "keep_one":
            chosen = None
            for o in occurrences:
                if retained_row_number is not None and o.get("row_number") == retained_row_number:
                    chosen = o
                    break
                if retained_record_id is not None and o.get("record_id") == retained_record_id:
                    chosen = o
                    break
            if chosen is None:
                if retained_row_number is not None or retained_record_id is not None:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Selected retained occurrence does not belong to this duplicate group.",
                    )
                chosen = occurrences[0] if occurrences else None
            if not chosen:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="No duplicate occurrences found to retain.",
                )
            removed = [o for o in occurrences if o is not chosen]
            ev["retained_record_id"] = chosen.get("record_id")
            ev["retained_row_number"] = chosen.get("row_number")
            ev["removed_record_ids"] = [o.get("record_id") for o in removed if o.get("record_id")]
            ev["removed_row_numbers"] = [o.get("row_number") for o in removed if o.get("row_number") is not None]
        elif action == "delete_copies":
            first_occ = occurrences[0] if occurrences else None
            copies = occurrences[1:] if len(occurrences) >= 2 else []
            ev["retained_record_id"] = first_occ.get("record_id") if first_occ else suggestion.matched_record_id
            ev["retained_row_number"] = first_occ.get("row_number") if first_occ else None
            ev["removed_record_ids"] = [o.get("record_id") for o in copies if o.get("record_id")] or [suggestion.record_id]
            ev["removed_row_numbers"] = (
                [o.get("row_number") for o in copies if o.get("row_number") is not None]
                or ([suggestion.row_number] if suggestion.row_number is not None else [])
            )
        ev["affected_record_ids"] = list(ev.get("removed_record_ids") or [])
        ev["affected_row_numbers"] = list(ev.get("removed_row_numbers") or [])

    if selected_action:
        suggestion.recommended_action = action
    if edited_value is not None:
        suggestion.edited_value = edited_value
    suggestion.status = decision

    if selected_action:
        ev["selected_action"] = action
    suggestion.evidence = ev

    if action == "keep_both":
        after_summary = "Keep Both (preserved all duplicate occurrences)"
    elif action == "keep_one":
        after_summary = (
            f"Keep One (retained row {ev.get('retained_row_number')} [{ev.get('retained_record_id')}], "
            f"removed rows {ev.get('removed_row_numbers')})"
        )
    elif action == "delete_copies":
        after_summary = (
            f"Delete Copies (retained original row {ev.get('retained_row_number')} [{ev.get('retained_record_id')}], "
            f"deleted copies {ev.get('removed_row_numbers')})"
        )
    else:
        after_summary = suggestion.edited_value or suggestion.suggested_value or action

    decision_log = (
        action
        if action in {"keep_both", "keep_one", "delete_copies"}
        else ("edit" if edited_value is not None else decision)
    )
    db.add(
        ConversationCorrectionDecision(
            suggestion_id=suggestion.id,
            conversation_analysis_run_id=suggestion.conversation_analysis_run_id,
            user_id=current_user.id,
            decision=decision_log,
            before_value=before_val,
            after_value=after_summary,
            notes=notes,
        )
    )
    db.commit()
    db.refresh(suggestion)
    return suggestion


def bulk_decide_conversation_suggestions(
    run: ConversationAnalysisRun,
    suggestion_ids: List[int],
    decision: str,
    notes: Optional[str],
    current_user: User,
    db: Session,
) -> Dict[str, Any]:
    suggestions = (
        db.query(ConversationCorrectionSuggestion)
        .filter(
            ConversationCorrectionSuggestion.conversation_analysis_run_id == run.id,
            ConversationCorrectionSuggestion.id.in_(suggestion_ids),
            ConversationCorrectionSuggestion.status != "applied",
        )
        .order_by(ConversationCorrectionSuggestion.id.asc())
        .all()
    )

    updated: List[ConversationCorrectionSuggestion] = []
    skipped_manual_ids: List[int] = []

    for sugg in suggestions:
        if decision == "approved" and (
            sugg.requires_manual_review
            or float(sugg.confidence or 0.0) < 0.85
            or sugg.recommended_action == "remove_row"
        ):
            skipped_manual_ids.append(sugg.id)
            continue

        before_val = sugg.edited_value or sugg.suggested_value or sugg.original_value
        sugg.status = decision
        db.add(
            ConversationCorrectionDecision(
                suggestion_id=sugg.id,
                conversation_analysis_run_id=run.id,
                user_id=current_user.id,
                decision=decision,
                before_value=before_val,
                after_value=sugg.edited_value or sugg.suggested_value or sugg.recommended_action,
                notes=notes or "Bulk decision",
            )
        )
        updated.append(sugg)

    db.commit()
    for s in updated:
        db.refresh(s)

    return {
        "message": f"Updated {len(updated)} suggestion(s); skipped {len(skipped_manual_ids)} requiring manual review.",
        "updated_count": len(updated),
        "skipped_manual_review_ids": skipped_manual_ids,
        "suggestions": updated,
    }


def _suggestion_snapshot(s: ConversationCorrectionSuggestion) -> Dict[str, Any]:
    return {
        "id": s.id,
        "record_id": s.record_id,
        "row_number": s.row_number,
        "conversation_id": s.conversation_id,
        "issue_category": s.issue_category,
        "issue_type": s.issue_type,
        "field_name": s.field_name,
        "original_value": s.original_value,
        "suggested_value": s.suggested_value,
        "edited_value": s.edited_value,
        "matched_record_id": s.matched_record_id,
        "matched_value": s.matched_value,
        "recommended_action": s.recommended_action,
        "evidence": dict(s.evidence or {}),
    }


def _serialize_cleaned_rows(
    rows: List[Dict[str, Any]],
    columns: List[str],
    file_type: str,
) -> bytes:
    ext = file_type.lower().lstrip(".")
    cols = list(columns)
    for r in rows:
        for k in r.keys():
            if k not in cols:
                cols.append(k)

    if ext == "json":
        return json.dumps(rows, indent=2, ensure_ascii=False).encode("utf-8")
    if ext == "jsonl":
        content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
        if rows:
            content += "\n"
        return content.encode("utf-8")
    if ext == "xlsx":
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "cleaned_conversations"
        ws.append(cols)
        for r in rows:
            ws.append([r.get(c) for c in cols])
        buf = io.BytesIO()
        wb.save(buf)
        return buf.getvalue()

    # CSV default
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow(r)
    return buf.getvalue().encode("utf-8")


def _materialize_and_evaluate_cleaned(
    dataset: ConversationDataset,
    run: ConversationAnalysisRun,
    active_snaps: List[Dict[str, Any]],
    dataset_version: str,
    export_filename: str,
) -> Tuple[bytes, int, int, int, List[Dict[str, Any]], Dict[str, Any]]:
    raw_path = resolve_safe_conversation_path(dataset.stored_filename)
    preprocessed = preprocess_conversation_file(
        file_path=raw_path,
        file_type=dataset.file_type,
        selected_conversation_column=run.conversation_column,
        selected_turn_column=run.turn_column,
        selected_speaker_column=run.speaker_column,
        selected_message_column=run.message_column,
        selected_timestamp_column=run.timestamp_column,
    )

    drop_rows: Set[int] = set()
    edits_by_row: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    kept_pairs: Set[Tuple[str, str]] = set()
    skipped_ids: Set[str] = set()
    changes_summary: List[Dict[str, Any]] = []

    for s in active_snaps:
        act = s["recommended_action"]
        rnum = s.get("row_number")
        ev = dict(s.get("evidence") or {})
        if act in {"keep_one", "delete_copies"}:
            rem_rows = [int(x) for x in (ev.get("removed_row_numbers") or []) if x is not None]
            if not rem_rows and rnum is not None:
                rem_rows = [int(rnum)]
            for r_rm in rem_rows:
                drop_rows.add(r_rm)
            changes_summary.append(
                {
                    "suggestion_id": s["id"],
                    "record_id": s["record_id"],
                    "row_number": rnum,
                    "action": act,
                    "retained_record_id": ev.get("retained_record_id"),
                    "retained_row_number": ev.get("retained_row_number"),
                    "removed_record_ids": ev.get("removed_record_ids") or [],
                    "removed_row_numbers": rem_rows,
                    "before": s.get("original_value"),
                    "after": (
                        f"[retained row {ev.get('retained_row_number')} ({ev.get('retained_record_id')}); "
                        f"removed rows {rem_rows}]"
                    ),
                }
            )
            continue

        if act == "remove_row":
            if rnum is not None:
                drop_rows.add(int(rnum))
            changes_summary.append(
                {
                    "suggestion_id": s["id"],
                    "record_id": s["record_id"],
                    "row_number": rnum,
                    "action": act,
                    "before": s.get("original_value"),
                    "after": "[row removed from cleaned dataset]",
                }
            )
            continue

        if act in _KEEP_UNCHANGED_ACTIONS:
            skipped_ids.add(str(s.get("record_id") or ""))
            if act == "keep_both" and s.get("issue_category") == "duplicate_text":
                a = str(s.get("original_value") or "").strip()
                b = str(s.get("matched_value") or "").strip()
                if a or b:
                    kept_pairs.add(tuple(sorted((a, b))))
            changes_summary.append(
                {
                    "suggestion_id": s["id"],
                    "record_id": s["record_id"],
                    "row_number": rnum,
                    "action": act,
                    "before": s.get("original_value"),
                    "after": "[kept unchanged per reviewer decision]",
                }
            )
            continue

        if rnum is not None:
            edits_by_row[int(rnum)].append(s)

    cleaned_rows: List[Dict[str, Any]] = []
    removed_count = 0

    for rec in preprocessed.records:
        if rec.row_number in drop_rows:
            removed_count += 1
            continue
        row_dict = dict(rec.raw_record or {})
        for es in edits_by_row.get(rec.row_number, []):
            new_val = es.get("edited_value") if es.get("edited_value") is not None else es.get("suggested_value")
            if new_val is None:
                continue
            target_col = es.get("field_name")
            if not target_col:
                itype = es.get("issue_type") or ""
                if itype == "missing_conversation_id":
                    target_col = run.conversation_column or "conversation_id"
                elif "turn" in itype:
                    target_col = run.turn_column or "turn_number"
                elif "role" in itype or "speaker" in itype:
                    target_col = run.speaker_column or "speaker_role"
                elif "timestamp" in itype:
                    target_col = run.timestamp_column or "timestamp"
                else:
                    target_col = run.message_column or "message"
            before_val = row_dict.get(target_col)
            row_dict[target_col] = str(new_val)
            changes_summary.append(
                {
                    "suggestion_id": es["id"],
                    "record_id": rec.record_id,
                    "row_number": rec.row_number,
                    "field": target_col,
                    "action": es["recommended_action"],
                    "before": None if before_val is None else str(before_val),
                    "after": str(new_val),
                }
            )
        cleaned_rows.append(row_dict)

    cleaned_bytes = _serialize_cleaned_rows(
        rows=cleaned_rows,
        columns=preprocessed.available_columns,
        file_type=dataset.file_type,
    )

    # Re-evaluate Before vs After DQS on materialized cleaned output
    if cleaned_rows:
        eval_prep = preprocess_conversation_bytes(
            raw_bytes=cleaned_bytes,
            file_type=dataset.file_type,
            selected_conversation_column=run.conversation_column,
            selected_turn_column=run.turn_column,
            selected_speaker_column=run.speaker_column,
            selected_message_column=run.message_column,
            selected_timestamp_column=run.timestamp_column,
        )
        eval_out = run_conversational_detection_pipeline(
            preprocessed=eval_prep,
            config=dict(run.config or {}),
            skip_correction_agent=True,
        )
        total_rec_after = len(eval_prep.records)
        total_conv_after = eval_prep.conversation_stats.get("total_conversations", 0)
        issues_after = eval_out["issues"]
    else:
        total_rec_after = 0
        total_conv_after = 0
        issues_after = []

    after_eval = compute_conversation_quality_scores(
        total_records=total_rec_after,
        total_conversations=total_conv_after,
        issues=issues_after,
        stage="after_correction",
        dataset_version=dataset_version,
        policy_kept_pairs=kept_pairs,
        skipped_record_ids=skipped_ids,
        export_filename=export_filename,
        removed_count=removed_count,
    )

    return cleaned_bytes, total_rec_after, total_conv_after, removed_count, changes_summary, after_eval


def apply_approved_conversation_corrections(
    run_id: int,
    user_id: int,
    session_factory: Callable[[], Session],
    db: Session,
) -> Dict[str, Any]:
    approved = (
        db.query(ConversationCorrectionSuggestion)
        .filter(
            ConversationCorrectionSuggestion.conversation_analysis_run_id == run_id,
            ConversationCorrectionSuggestion.status == "approved",
        )
        .order_by(ConversationCorrectionSuggestion.id.asc())
        .all()
    )
    if not approved:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No approved corrections ready to apply. Approve one or more suggestions first.",
        )

    run = (
        db.query(ConversationAnalysisRun)
        .filter(ConversationAnalysisRun.id == run_id, ConversationAnalysisRun.user_id == user_id)
        .first()
    )
    dataset = (
        db.query(ConversationDataset)
        .filter(ConversationDataset.id == run.conversation_dataset_id)
        .first()
        if run
        else None
    )
    if not run or not dataset:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversational run or dataset not found.")

    already_applied = (
        db.query(ConversationCorrectionSuggestion)
        .filter(
            ConversationCorrectionSuggestion.conversation_analysis_run_id == run_id,
            ConversationCorrectionSuggestion.status == "applied",
        )
        .order_by(ConversationCorrectionSuggestion.id.asc())
        .all()
    )
    export_count = (
        db.query(ConversationCleanedExport)
        .filter(ConversationCleanedExport.conversation_analysis_run_id == run_id)
        .count()
    )
    approved_ids = [s.id for s in approved]
    all_snaps = [_suggestion_snapshot(s) for s in already_applied] + [_suggestion_snapshot(s) for s in approved]

    version_num = export_count + 1
    stem = Path(dataset.filename).stem
    clean_display_name = f"cleaned_conv_v{version_num}_{stem}.{dataset.file_type}"[:255]

    run_snapshot = run
    ds_snapshot = dataset
    summary_report = dict(run.summary_report or {})
    db.expunge(run_snapshot)
    db.expunge(ds_snapshot)
    db.rollback()

    (
        cleaned_bytes,
        total_records_after,
        total_convs_after,
        removed_count,
        changes_summary,
        after_eval,
    ) = _materialize_and_evaluate_cleaned(
        dataset=ds_snapshot,
        run=run_snapshot,
        active_snaps=all_snaps,
        dataset_version=f"v{version_num}",
        export_filename=clean_display_name,
    )

    stored_cleaned_name, _ = save_cleaned_file(cleaned_bytes, ds_snapshot.file_type)

    write_db = session_factory()
    try:
        db_run = write_db.query(ConversationAnalysisRun).filter(ConversationAnalysisRun.id == run_id).first()
        if not db_run:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversational analysis run not found.")

        fresh_approved = (
            write_db.query(ConversationCorrectionSuggestion)
            .filter(
                ConversationCorrectionSuggestion.id.in_(approved_ids),
                ConversationCorrectionSuggestion.conversation_analysis_run_id == run_id,
                ConversationCorrectionSuggestion.status == "approved",
            )
            .order_by(ConversationCorrectionSuggestion.id.asc())
            .all()
        )
        if len(fresh_approved) != len(approved_ids):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="One or more corrections were already applied or modified.",
            )

        export_record = ConversationCleanedExport(
            conversation_analysis_run_id=run_id,
            conversation_dataset_id=ds_snapshot.id,
            user_id=user_id,
            filename=clean_display_name,
            stored_filename=stored_cleaned_name,
            file_type=ds_snapshot.file_type,
            file_size=len(cleaned_bytes),
            total_records=total_records_after,
            total_conversations=total_convs_after,
            removed_count=removed_count,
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
            write_db.add(
                ConversationCorrectionDecision(
                    suggestion_id=sugg.id,
                    conversation_analysis_run_id=run_id,
                    user_id=user_id,
                    decision="applied",
                    before_value=sugg.original_value,
                    after_value=sugg.edited_value or sugg.suggested_value or sugg.recommended_action,
                    notes=f"Applied in export '{clean_display_name}'",
                )
            )

        q_eval = dict(summary_report.get("quality_evaluation") or {})
        before_eval = q_eval.get("before")
        after_eval["export_id"] = export_record.id
        comp_eval = build_conversation_quality_comparison(before_eval, after_eval)
        exports_map = dict(q_eval.get("exports") or {})
        exports_map[str(export_record.id)] = {
            "after": after_eval,
            "comparison": comp_eval,
        }
        summary_report["quality_evaluation"] = {
            "before": before_eval,
            "after": after_eval,
            "comparison": comp_eval,
            "exports": exports_map,
        }
        history = list(summary_report.get("correction_history") or [])
        history.append(
            {
                "export_id": export_record.id,
                "filename": clean_display_name,
                "applied_count": len(fresh_approved),
                "suggestion_ids": approved_ids,
                "removed_count": removed_count,
                "status": "applied",
                "applied_at": now.isoformat(),
            }
        )
        summary_report["correction_history"] = history
        db_run.summary_report = summary_report
        write_db.commit()
        write_db.refresh(export_record)

        all_suggs = (
            write_db.query(ConversationCorrectionSuggestion)
            .filter(ConversationCorrectionSuggestion.conversation_analysis_run_id == run_id)
            .order_by(ConversationCorrectionSuggestion.id.asc())
            .all()
        )
        for s in all_suggs:
            write_db.expunge(s)
        write_db.expunge(export_record)

        return {
            "message": f"Applied {len(fresh_approved)} correction(s) into cleaned dataset '{clean_display_name}'.",
            "applied_count": len(fresh_approved),
            "cleaned_export": export_record,
            "suggestions": all_suggs,
            "quality_evaluation": summary_report["quality_evaluation"],
        }
    except Exception:
        write_db.rollback()
        delete_cleaned_file(stored_cleaned_name)
        raise
    finally:
        write_db.close()


def undo_conversation_corrections(
    run_id: int,
    user_id: int,
    export_id: Optional[int],
    suggestion_id: Optional[int],
    target_status: str,
    notes: Optional[str],
    db: Session,
) -> Dict[str, Any]:
    run = (
        db.query(ConversationAnalysisRun)
        .filter(ConversationAnalysisRun.id == run_id, ConversationAnalysisRun.user_id == user_id)
        .first()
    )
    dataset = (
        db.query(ConversationDataset)
        .filter(ConversationDataset.id == run.conversation_dataset_id)
        .first()
        if run
        else None
    )
    if not run or not dataset:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversational run or dataset not found.")

    applied_suggs = (
        db.query(ConversationCorrectionSuggestion)
        .filter(
            ConversationCorrectionSuggestion.conversation_analysis_run_id == run_id,
            ConversationCorrectionSuggestion.status == "applied",
        )
        .order_by(ConversationCorrectionSuggestion.id.asc())
        .all()
    )
    if not applied_suggs:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No applied corrections to undo.")

    target_sugg_ids: Set[int] = set()
    if suggestion_id is not None:
        target_sugg_ids = {s.id for s in applied_suggs if s.id == suggestion_id}
    elif export_id is not None:
        exp = (
            db.query(ConversationCleanedExport)
            .filter(
                ConversationCleanedExport.id == export_id,
                ConversationCleanedExport.conversation_analysis_run_id == run_id,
            )
            .first()
        )
        if not exp or exp.is_reverted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Active cleaned export not found.")
        target_sugg_ids = {int(i) for i in (exp.applied_suggestion_ids or [])}
        exp.is_reverted = True
    else:
        latest_exp = (
            db.query(ConversationCleanedExport)
            .filter(
                ConversationCleanedExport.conversation_analysis_run_id == run_id,
                ConversationCleanedExport.is_reverted == False,  # noqa: E712
            )
            .order_by(desc(ConversationCleanedExport.created_at), desc(ConversationCleanedExport.id))
            .first()
        )
        if latest_exp:
            target_sugg_ids = {int(i) for i in (latest_exp.applied_suggestion_ids or [])}
            latest_exp.is_reverted = True
        else:
            target_sugg_ids = {s.id for s in applied_suggs}

    reverted: List[ConversationCorrectionSuggestion] = []
    for s in applied_suggs:
        if s.id in target_sugg_ids:
            s.status = target_status
            s.applied_at = None
            reverted.append(s)
            db.add(
                ConversationCorrectionDecision(
                    suggestion_id=s.id,
                    conversation_analysis_run_id=run_id,
                    user_id=user_id,
                    decision="undo",
                    before_value="applied",
                    after_value=target_status,
                    notes=notes or f"Reverted to {target_status}",
                )
            )

    if not reverted:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No matching applied suggestions found.")

    remaining_applied = [s for s in applied_suggs if s.id not in target_sugg_ids]
    active_export = (
        db.query(ConversationCleanedExport)
        .filter(
            ConversationCleanedExport.conversation_analysis_run_id == run_id,
            ConversationCleanedExport.is_reverted == False,  # noqa: E712
        )
        .order_by(desc(ConversationCleanedExport.created_at), desc(ConversationCleanedExport.id))
        .first()
    )

    summary_report = dict(run.summary_report or {})
    q_eval = dict(summary_report.get("quality_evaluation") or {})
    before_eval = q_eval.get("before")

    if remaining_applied and active_export is not None:
        _, _, _, _, _, after_eval = _materialize_and_evaluate_cleaned(
            dataset=dataset,
            run=run,
            active_snaps=[_suggestion_snapshot(s) for s in remaining_applied],
            dataset_version="reverted_snapshot",
            export_filename=active_export.filename,
        )
        after_eval["export_id"] = active_export.id
        comp_eval = build_conversation_quality_comparison(before_eval, after_eval)
        q_eval["after"] = after_eval
        q_eval["comparison"] = comp_eval
    else:
        if active_export and not remaining_applied:
            active_export.is_reverted = True
            active_export = None
        q_eval["after"] = None
        q_eval["comparison"] = None

    summary_report["quality_evaluation"] = q_eval
    history = list(summary_report.get("correction_history") or [])
    history.append(
        {
            "action": "undo",
            "reverted_count": len(reverted),
            "reverted_suggestion_ids": [s.id for s in reverted],
            "target_status": target_status,
            "reverted_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    summary_report["correction_history"] = history
    run.summary_report = summary_report
    db.commit()

    all_suggs = (
        db.query(ConversationCorrectionSuggestion)
        .filter(ConversationCorrectionSuggestion.conversation_analysis_run_id == run_id)
        .order_by(ConversationCorrectionSuggestion.id.asc())
        .all()
    )
    return {
        "message": f"Reverted {len(reverted)} applied correction(s) to '{target_status}'.",
        "reverted_count": len(reverted),
        "reverted_suggestion_ids": [s.id for s in reverted],
        "active_export": active_export,
        "suggestions": all_suggs,
        "quality_evaluation": summary_report["quality_evaluation"],
    }
