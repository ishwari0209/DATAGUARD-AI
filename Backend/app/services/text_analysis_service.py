"""Phase 1/2 Text Analysis & Correction Lifecycle Service using short-lived DB sessions."""

from __future__ import annotations

import asyncio
import csv
import html
import io
import json
import logging
import re
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import ftfy
from fastapi import HTTPException, status
from sqlalchemy import desc
from sqlalchemy.orm import Session, sessionmaker

from app.agents.quality_scorer import (
    build_text_quality_comparison,
    compute_text_quality_scores,
)
from app.agents.text.text_correction_agent import _deduplicate_sentences, _to_sentence_case
from app.agents.text.text_supervisor import (
    initial_text_agent_states,
    run_text_detection_pipeline,
)
from app.evaluation.efficiency_metrics import track_pipeline_resources
from app.models.text_dataset import (
    TextAnalysisRun,
    TextCleanedExport,
    TextCorrectionDecision,
    TextCorrectionSuggestion,
    TextDataset,
    TextQualityIssue,
)
from app.models.user import User
from app.services.file_service import (
    delete_cleaned_file,
    resolve_safe_text_path,
    save_cleaned_file,
)
from app.services.text_preprocessing import (
    decode_text_bytes,
    preprocess_text_bytes,
    preprocess_text_file,
)

logger = logging.getLogger(__name__)

_PROGRESS_WRITE_LOCK = threading.Lock()

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s+[^<>]{0,160})?\s*/?>")
_UNUSUAL_SYMBOL_RUN_RE = re.compile(r"[~`@#$%^&*_+=\[\]{}|\\<>¤§¦¬]{3,}")
_REPEATED_WORD_RE = re.compile(r"\b([A-Za-z]{1,24})\s+\1\b", re.IGNORECASE)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,!?;:])")
_LEGIT_DOUBLE_WORDS = {"had", "that", "can", "blah", "bye", "ha", "no"}

_ACTION_PRECEDENCE = {
    "strip_html_and_entities": 10,
    "repair_encoding_corruption": 20,
    "clean_special_chars": 25,
    "repair_ocr_artifacts": 30,
    "collapse_repeated_chars": 35,
    "deduplicate_repeated_sentence": 40,
    "remove_repeated_word": 45,
    "fix_punctuation_spacing": 50,
    "fix_spelling": 55,
    "fix_grammar": 60,
    "normalize_whitespace": 70,
    "normalize_case": 75,
    "clear_null_placeholder": 80,
    "fill_missing_text": 85,
}

TEXT_CORRECTION_MEDIA_TYPES = {
    "txt": "text/plain; charset=utf-8",
    "csv": "text/csv; charset=utf-8",
    "json": "application/json; charset=utf-8",
    "jsonl": "application/x-ndjson; charset=utf-8",
}


def make_text_session_factory(db: Session) -> Callable[[], Session]:
    """Build an independent sessionmaker sharing the caller's bound Engine."""
    bind = db.get_bind()
    return sessionmaker(autocommit=False, autoflush=False, bind=bind)


def compute_text_suggestion_counts(suggestions: List[TextCorrectionSuggestion]) -> Dict[str, int]:
    """Compute persisted status counts consistent with Tabular suggestion lifecycle."""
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
            if not s.requires_manual_review and float(s.confidence or 0.0) >= 0.85:
                counts["safe_bulk_pending"] += 1
            else:
                counts["manual_review_pending"] += 1
    return counts


def execute_text_analysis_run(
    run_id: int,
    session_factory: Callable[[], Session],
) -> None:
    """Run multi-agent Text Detection + Text Correction Agent without holding open DB connections."""
    with session_factory() as db:
        run = db.query(TextAnalysisRun).filter(TextAnalysisRun.id == run_id).first()
        if not run:
            return
        dataset = (
            db.query(TextDataset).filter(TextDataset.id == run.text_dataset_id).first()
        )
        if not dataset:
            run.status = "failed"
            run.current_stage = "failed"
            run.error_message = "Associated text dataset not found."
            run.completed_at = datetime.now(timezone.utc)
            db.commit()
            return

        stored_filename = dataset.stored_filename
        file_type = dataset.file_type
        text_column = run.text_column
        label_column = run.label_column
        config = dict(run.config or {})

        run.status = "running"
        run.current_stage = "preprocessing"
        run.agent_states = initial_text_agent_states()
        db.commit()

    def _on_progress(stage: str, agent_updates: Dict[str, Any]) -> None:
        with _PROGRESS_WRITE_LOCK:
            with session_factory() as progress_db:
                progress_run = (
                    progress_db.query(TextAnalysisRun)
                    .filter(TextAnalysisRun.id == run_id)
                    .first()
                )
                if not progress_run:
                    return
                merged_states = dict(progress_run.agent_states or initial_text_agent_states())
                merged_states.update(agent_updates)
                progress_run.current_stage = stage
                progress_run.agent_states = merged_states
                progress_db.commit()

    try:
        t0 = time.perf_counter()
        file_path = resolve_safe_text_path(stored_filename)
        prep_t0 = time.perf_counter()
        preprocessed = preprocess_text_file(
            file_path=file_path,
            file_type=file_type,
            selected_text_column=text_column,
            selected_label_column=label_column,
        )
        logger.info(
            "text_run_preprocessed run_id=%s records=%d preprocess_ms=%.2f",
            run_id,
            len(preprocessed.records),
            (time.perf_counter() - prep_t0) * 1000.0,
        )

        with track_pipeline_resources() as exec_telemetry:
            pipeline_result = run_text_detection_pipeline(
                preprocessed=preprocessed,
                config=config,
                progress_callback=_on_progress,
            )
        logger.info(
            "text_run_pipeline_finished run_id=%s total_issues=%d total_suggestions=%d total_ms=%.2f",
            run_id,
            len(pipeline_result.get("issues", [])),
            len(pipeline_result.get("correction_suggestions", [])),
            (time.perf_counter() - t0) * 1000.0,
        )

        issues_payload: List[Dict[str, Any]] = pipeline_result.get("issues", [])
        suggestions_payload: List[Dict[str, Any]] = pipeline_result.get("correction_suggestions", [])
        final_agent_states: Dict[str, Any] = pipeline_result.get("agent_states", {})
        summary_report: Dict[str, Any] = pipeline_result.get("summary_report", {})

        before_eval = compute_text_quality_scores(
            total_records=len(preprocessed.records),
            issues=issues_payload,
            stage="before_correction",
            dataset_version="original",
        )
        summary_report["quality_score"] = before_eval
        summary_report["execution_metrics"] = {
            "wall_clock_ms": exec_telemetry.get("wall_clock_ms"),
            "heap_memory_mb": exec_telemetry.get("heap_memory_mb"),
            "process_memory_mb": exec_telemetry.get("process_memory_mb"),
        }
        summary_report["quality_evaluation"] = {
            "before": before_eval,
            "after": None,
            "comparison": None,
            "exports": {},
        }

        with session_factory() as db:
            run = db.query(TextAnalysisRun).filter(TextAnalysisRun.id == run_id).first()
            if not run:
                return

            dataset = (
                db.query(TextDataset).filter(TextDataset.id == run.text_dataset_id).first()
            )
            if dataset:
                dataset.total_records = len(preprocessed.records)
                dataset.empty_records = preprocessed.text_stats.get("empty_records", 0)
                dataset.malformed_records = len(preprocessed.malformed_records)
                dataset.text_stats = preprocessed.text_stats

            db.query(TextCorrectionSuggestion).filter(
                TextCorrectionSuggestion.text_analysis_run_id == run.id
            ).delete(synchronize_session=False)
            db.query(TextQualityIssue).filter(
                TextQualityIssue.text_analysis_run_id == run.id
            ).delete(synchronize_session=False)

            issue_objects = [
                TextQualityIssue(
                    text_analysis_run_id=run.id,
                    text_dataset_id=run.text_dataset_id,
                    agent_name=str(item.get("agent_name", "Unknown Agent"))[:64],
                    issue_category=str(item.get("issue_category", "general"))[:64],
                    issue_type=str(item.get("issue_type", "unknown"))[:64],
                    severity=str(item.get("severity", "medium"))[:24],
                    record_id=str(item.get("record_id", "row_0"))[:128],
                    row_number=item.get("row_number"),
                    field_name=(
                        str(item["field_name"])[:255] if item.get("field_name") else None
                    ),
                    original_text=item.get("original_text"),
                    matched_record_id=(
                        str(item["matched_record_id"])[:128]
                        if item.get("matched_record_id")
                        else None
                    ),
                    matched_text=item.get("matched_text"),
                    similarity_score=item.get("similarity_score"),
                    suggested_correction=item.get("suggested_correction"),
                    explanation=str(item.get("explanation", "Quality issue detected.")),
                    details=item.get("details") or {},
                )
                for item in issues_payload
            ]
            if issue_objects:
                db.add_all(issue_objects)
                db.flush()

            issue_id_by_idx = {idx: obj.id for idx, obj in enumerate(issue_objects)}
            suggestion_objects = [
                TextCorrectionSuggestion(
                    text_analysis_run_id=run.id,
                    text_dataset_id=run.text_dataset_id,
                    issue_id=issue_id_by_idx.get(item.get("issue_index")),
                    agent_name=str(item.get("agent_name", "Text Correction Agent"))[:64],
                    issue_category=str(item.get("issue_category", "general"))[:64],
                    issue_type=str(item.get("issue_type", "unknown"))[:64],
                    severity=str(item.get("severity", "medium"))[:24],
                    record_id=str(item.get("record_id", "row_0"))[:128],
                    row_number=item.get("row_number"),
                    field_name=(
                        str(item["field_name"])[:255] if item.get("field_name") else None
                    ),
                    original_text=item.get("original_text"),
                    suggested_text=item.get("suggested_text"),
                    edited_text=None,
                    matched_record_id=(
                        str(item["matched_record_id"])[:128]
                        if item.get("matched_record_id")
                        else None
                    ),
                    matched_text=item.get("matched_text"),
                    recommended_action=str(item.get("recommended_action", "manual_review"))[:64],
                    reasoning=str(item.get("reasoning", "Correction suggestion.")),
                    evidence=item.get("evidence") or {},
                    confidence=float(item.get("confidence", 0.75)),
                    requires_manual_review=bool(item.get("requires_manual_review", True)),
                    status="pending",
                )
                for item in suggestions_payload
            ]
            if suggestion_objects:
                db.bulk_save_objects(suggestion_objects)

            run.status = "completed"
            run.current_stage = "completed"
            run.agent_states = final_agent_states
            run.summary_report = summary_report
            run.total_records = len(preprocessed.records)
            run.total_issues = len(issue_objects)
            run.error_message = None
            run.completed_at = datetime.now(timezone.utc)
            db.commit()
    except (asyncio.CancelledError, KeyboardInterrupt) as exc:
        logger.warning("Text analysis run %s cancelled during shutdown: %s", run_id, type(exc).__name__)
        try:
            with session_factory() as err_db:
                err_run = (
                    err_db.query(TextAnalysisRun)
                    .filter(TextAnalysisRun.id == run_id)
                    .first()
                )
                if err_run and err_run.status != "completed":
                    err_run.status = "failed"
                    err_run.current_stage = "failed"
                    err_run.error_message = "Text analysis interrupted by server shutdown."
                    err_run.completed_at = datetime.now(timezone.utc)
                    err_db.commit()
        except Exception:
            logger.exception("Failed to record cancellation state for text run %s", run_id)
        raise
    except Exception as exc:
        logger.exception("Text analysis run %s failed: %s", run_id, exc)
        try:
            with session_factory() as err_db:
                err_run = (
                    err_db.query(TextAnalysisRun)
                    .filter(TextAnalysisRun.id == run_id)
                    .first()
                )
                if err_run:
                    err_run.status = "failed"
                    err_run.current_stage = "failed"
                    err_run.error_message = str(exc)
                    err_run.completed_at = datetime.now(timezone.utc)
                    err_db.commit()
        except Exception:
            logger.exception("Failed to record error state for text run %s", run_id)


_DELETE_SINGLE_ACTIONS = {
    "delete_row",
    "remove_empty_record",
    "keep_original_delete_copy",
    "delete_copies",
    "remove_duplicate_record",
}
_MISSING_TEXT_ACTIONS = {"delete_row", "fill_missing_text"}
_DUPLICATE_TEXT_ACTIONS = {
    "keep_original_delete_copy",
    "delete_copies",
    "keep_one",
    "keep_both",
    "delete_both",
}
_ACTION_LABELS = {
    "delete_row": "[row deleted]",
    "remove_empty_record": "[row deleted]",
    "keep_original_delete_copy": "[duplicate copy removed, original preserved]",
    "delete_copies": "[duplicate copy removed, original preserved]",
    "keep_one": "[selected occurrence retained, duplicate copy removed]",
    "remove_duplicate_record": "[duplicate copy removed, original preserved]",
    "delete_both": "[both matched records deleted]",
    "keep_both": "[both records preserved unchanged]",
}


def decide_text_suggestion(
    suggestion: TextCorrectionSuggestion,
    current_user: User,
    decision: str,
    edited_text: Optional[str],
    notes: Optional[str],
    db: Session,
    selected_action: Optional[str] = None,
    confirm_destructive: bool = False,
    retained_record_id: Optional[str] = None,
    retained_row_number: Optional[int] = None,
) -> TextCorrectionSuggestion:
    """Approve or reject an individual TextCorrectionSuggestion with action selection & audit logging."""
    if suggestion.status == "applied":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Already-applied corrections cannot be changed directly. Use Undo to revert.",
        )

    ev = dict(suggestion.evidence or {})
    ref_vals = dict(ev.get("reference_values") or {})
    anchor_row = ref_vals.get("anchor_row_number")

    if selected_action is not None:
        if selected_action in _MISSING_TEXT_ACTIONS and suggestion.issue_category != "missing_text":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Action '{selected_action}' is only valid for Missing Text suggestions.",
            )
        if selected_action in _DUPLICATE_TEXT_ACTIONS and suggestion.issue_category != "duplicate_text":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Action '{selected_action}' is only valid for Duplicate Text suggestions.",
            )
        effective_action = selected_action
    elif (
        decision == "approved"
        and edited_text is not None
        and suggestion.issue_category == "missing_text"
    ):
        effective_action = "fill_missing_text"
    else:
        effective_action = suggestion.recommended_action

    if decision == "approved" and effective_action == "delete_both" and not confirm_destructive:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Deleting both duplicate records is destructive and requires explicit confirmation.",
        )

    if decision == "approved" and effective_action == "fill_missing_text":
        candidate_fill = edited_text if edited_text is not None else (suggestion.edited_text or suggestion.suggested_text)
        if candidate_fill is None or str(candidate_fill).strip() == "":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Please provide replacement text before approving Fill Missing Text.",
            )

    if decision == "approved":
        suggestion.recommended_action = effective_action
        if effective_action in ("delete_row", "keep_original_delete_copy", "delete_copies", "keep_one", "keep_both", "delete_both"):
            suggestion.edited_text = None
        elif edited_text is not None:
            suggestion.edited_text = edited_text
    elif edited_text is not None:
        suggestion.edited_text = edited_text

    if effective_action == "delete_both":
        affected_records = []
        for rid in (suggestion.matched_record_id, suggestion.record_id):
            if rid and rid not in affected_records:
                affected_records.append(rid)
        affected_rows = sorted(
            {
                int(r)
                for r in (anchor_row, suggestion.row_number)
                if r is not None
            }
        )
        if not affected_rows:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot delete both records cleanly because original row references are missing.",
            )
    elif effective_action == "keep_one":
        keep_copy = (
            (retained_row_number is not None and suggestion.row_number == retained_row_number)
            or (retained_record_id is not None and retained_record_id == suggestion.record_id)
        )
        if keep_copy:
            ev["retained_record_id"] = suggestion.record_id
            ev["retained_row_number"] = suggestion.row_number
            affected_records = [suggestion.matched_record_id] if suggestion.matched_record_id else []
            affected_rows = [int(anchor_row)] if anchor_row is not None else []
        else:
            ev["retained_record_id"] = suggestion.matched_record_id
            ev["retained_row_number"] = int(anchor_row) if anchor_row is not None else None
            affected_records = [suggestion.record_id]
            affected_rows = [int(suggestion.row_number)] if suggestion.row_number is not None else []
    elif effective_action in _DELETE_SINGLE_ACTIONS:
        affected_records = [suggestion.record_id]
        affected_rows = [int(suggestion.row_number)] if suggestion.row_number is not None else []
    elif effective_action == "keep_both":
        affected_records = []
        affected_rows = []
    else:
        affected_records = [suggestion.record_id]
        affected_rows = [int(suggestion.row_number)] if suggestion.row_number is not None else []

    ev["selected_action"] = effective_action
    ev["affected_record_ids"] = affected_records
    ev["affected_row_numbers"] = affected_rows
    if suggestion.matched_record_id:
        ev["preserved_record_id"] = (
            suggestion.matched_record_id
            if effective_action == "keep_original_delete_copy"
            else None
        )
    suggestion.evidence = ev
    suggestion.recommended_action = effective_action if decision == "approved" else suggestion.recommended_action

    effective_after = (
        _ACTION_LABELS[effective_action]
        if effective_action in _ACTION_LABELS and decision == "approved"
        else (
            suggestion.edited_text
            if suggestion.edited_text is not None
            else suggestion.suggested_text
        )
    )
    suggestion.status = decision

    audit_note = notes or f"Action: {effective_action}"
    db.add(
        TextCorrectionDecision(
            suggestion_id=suggestion.id,
            text_analysis_run_id=suggestion.text_analysis_run_id,
            user_id=current_user.id,
            decision=decision,
            before_value=suggestion.original_text,
            after_value=effective_after,
            notes=audit_note,
        )
    )
    db.commit()
    db.refresh(suggestion)
    return suggestion


def bulk_decide_text_suggestions(
    run: TextAnalysisRun,
    suggestion_ids: List[int],
    decision: str,
    notes: Optional[str],
    current_user: User,
    db: Session,
) -> Dict[str, Any]:
    """Bulk approve ONLY safe high-confidence items; never bulk-approve semantic duplicates or manual-review items."""
    suggestions = (
        db.query(TextCorrectionSuggestion)
        .filter(
            TextCorrectionSuggestion.text_analysis_run_id == run.id,
            TextCorrectionSuggestion.id.in_(suggestion_ids),
            TextCorrectionSuggestion.status != "applied",
        )
        .order_by(TextCorrectionSuggestion.id.asc())
        .all()
    )

    updated: List[TextCorrectionSuggestion] = []
    skipped_manual: List[int] = []

    for sugg in suggestions:
        is_restricted = (
            sugg.requires_manual_review
            or float(sugg.confidence or 0.0) < 0.85
            or sugg.issue_type == "semantic_duplicate"
        )
        if decision == "approved" and is_restricted:
            skipped_manual.append(sugg.id)
            continue

        sugg.status = decision
        effective_after = (
            sugg.edited_text if sugg.edited_text is not None else sugg.suggested_text
        )
        db.add(
            TextCorrectionDecision(
                suggestion_id=sugg.id,
                text_analysis_run_id=run.id,
                user_id=current_user.id,
                decision=decision,
                before_value=sugg.original_text,
                after_value=effective_after,
                notes=notes or f"Bulk {decision}",
            )
        )
        updated.append(sugg)

    if decision == "approved" and suggestions and not updated and skipped_manual:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Selected suggestion(s) require manual review (such as semantic duplicates or ambiguous changes) "
                "and cannot be bulk-approved."
            ),
        )

    db.commit()
    for item in updated:
        db.refresh(item)

    return {
        "updated": updated,
        "skipped_manual_review_ids": skipped_manual,
    }


def _apply_single_text_transform(
    current_val: Optional[str],
    sugg: Dict[str, Any],
) -> Tuple[Optional[str], bool]:
    """Apply one correction payload safely onto a record text or label value."""
    action = sugg["recommended_action"]
    edited = sugg.get("edited_text")
    suggested = sugg.get("suggested_text")
    orig = sugg.get("original_text")

    if action in _DELETE_SINGLE_ACTIONS or action == "delete_both":
        return current_val, True

    if action in ("keep_both", "manual_review_semantic_duplicate", "manual_review_duplicate") and edited is None:
        return current_val, False

    if edited is not None:
        return edited, False

    base = "" if current_val is None else str(current_val)
    if action == "strip_html_and_entities":
        cleaned = html.unescape(_HTML_TAG_RE.sub(" ", base))
        return re.sub(r" {2,}", " ", cleaned).strip(), False
    if action == "repair_encoding_corruption":
        return _CONTROL_CHAR_RE.sub("", ftfy.fix_encoding(base)), False
    if action == "normalize_whitespace":
        return re.sub(r"\s+", " ", base).strip(), False
    if action == "collapse_repeated_chars":
        rep = re.sub(r"([A-Za-z])\1{2,}", r"\1\1", base)
        return re.sub(r"([!@#$%^&*?~_=+\-])\1{2,}", r"\1", rep), False
    if action == "clean_special_chars":
        cleaned = _UNUSUAL_SYMBOL_RUN_RE.sub(" ", base)
        cleaned = re.sub(r"[^\w\s.,!?;:'\"()\-\/]{2,}", " ", cleaned)
        return (re.sub(r"\s+", " ", cleaned).strip() or base), False
    if action == "repair_ocr_artifacts":
        cleaned_ocr = re.sub(r"[¤¦¬]", "", base)
        cleaned_ocr = re.sub(r"\b([A-Za-z]{2,})\|([A-Za-z]{2,})\b", r"\1l\2", cleaned_ocr)
        return cleaned_ocr, False
    if action == "deduplicate_repeated_sentence":
        return _deduplicate_sentences(base), False
    if action == "remove_repeated_word":
        return (
            _REPEATED_WORD_RE.sub(
                lambda m: m.group(0)
                if m.group(1).lower() in _LEGIT_DOUBLE_WORDS
                else m.group(1),
                base,
            ),
            False,
        )
    if action == "fix_punctuation_spacing":
        fixed = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", base)
        fixed = re.sub(r"([,;!?])([A-Za-z]{2,})", r"\1 \2", fixed)
        fixed = re.sub(r"(?<![A-Z])(\.)([A-Z][a-z]{2,})", r"\1 \2", fixed)
        return fixed, False
    if action == "normalize_case":
        return _to_sentence_case(base), False
    if action == "fix_spelling" and current_val != orig:
        misspellings = (sugg.get("evidence") or {}).get("reference_values", {}).get("misspellings")
        # Fall back cleanly when another edit modified spacing/HTML earlier on the same record
        if isinstance(misspellings, list):
            patched = base
            for entry in misspellings:
                if isinstance(entry, dict) and entry.get("word") and entry.get("suggestion"):
                    patched = re.sub(
                        rf"\b{re.escape(str(entry['word']))}\b",
                        str(entry["suggestion"]),
                        patched,
                        count=1,
                    )
            return patched, False
    if suggested is not None:
        return suggested, False
    return current_val, False


def _materialize_cleaned_text_dataset(
    raw_bytes: bytes,
    file_type: str,
    text_column: str,
    label_column: Optional[str],
    active_suggestions: List[Dict[str, Any]],
) -> Tuple[bytes, int, List[Dict[str, Any]]]:
    """Produce separate cleaned bytes in original TXT/CSV/JSON/JSONL format without touching source."""
    decoded_text, _, _, _ = decode_text_bytes(raw_bytes)
    text_edits_by_row: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    label_edits_by_row: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    drop_rows: Set[int] = set()
    changes_summary: List[Dict[str, Any]] = []

    ordered_suggs = sorted(
        active_suggestions,
        key=lambda s: (_ACTION_PRECEDENCE.get(s["recommended_action"], 65), s["id"]),
    )

    for s in ordered_suggs:
        rnum = s.get("row_number")
        act = s["recommended_action"]
        ev = dict(s.get("evidence") or {})
        ref_vals = dict(ev.get("reference_values") or {})

        if act == "delete_both":
            raw_rows = ev.get("affected_row_numbers") or [
                ref_vals.get("anchor_row_number"),
                rnum,
            ]
            target_rows = [int(rn) for rn in raw_rows if rn is not None]
            for target_rn in target_rows:
                drop_rows.add(target_rn)
            if target_rows:
                changes_summary.append(
                    {
                        "suggestion_id": s["id"],
                        "record_id": f"{s.get('matched_record_id') or 'anchor'} + {s['record_id']}",
                        "row_number": rnum,
                        "field_name": s.get("field_name"),
                        "action": act,
                        "before": s.get("original_text"),
                        "after": "[both matched records deleted]",
                    }
                )
            continue

        if act in _DELETE_SINGLE_ACTIONS or act == "keep_one":
            target_rows = (
                [int(rn) for rn in (ev.get("affected_row_numbers") or []) if rn is not None]
                if act == "keep_one"
                else ([int(rnum)] if rnum is not None else [])
            )
            if not target_rows:
                continue
            for target_rn in target_rows:
                drop_rows.add(target_rn)
            changes_summary.append(
                {
                    "suggestion_id": s["id"],
                    "record_id": s["record_id"],
                    "row_number": target_rows[0],
                    "field_name": s.get("field_name"),
                    "action": act,
                    "before": s.get("original_text"),
                    "after": _ACTION_LABELS.get(act, "[record removed]"),
                }
            )
            continue

        if act == "keep_both":
            changes_summary.append(
                {
                    "suggestion_id": s["id"],
                    "record_id": f"{s.get('matched_record_id') or 'anchor'} + {s['record_id']}",
                    "row_number": int(rnum) if rnum is not None else None,
                    "field_name": s.get("field_name"),
                    "action": act,
                    "before": s.get("original_text"),
                    "after": "[both records preserved unchanged]",
                }
            )
            continue

        if rnum is None:
            continue
        r_int = int(rnum)

        if s["issue_type"] in ("inconsistent_category", "invalid_label", "missing_label") or (
            label_column and s.get("field_name") == label_column
        ):
            label_edits_by_row[r_int].append(s)
        else:
            text_edits_by_row[r_int].append(s)

    def _apply_row_edits(
        r_int: int,
        orig_text_val: Optional[str],
        orig_label_val: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[str]]:
        curr_t = orig_text_val
        for s in text_edits_by_row.get(r_int, []):
            next_t, _ = _apply_single_text_transform(curr_t, s)
            if next_t != curr_t or s.get("edited_text") is not None:
                changes_summary.append(
                    {
                        "suggestion_id": s["id"],
                        "record_id": s["record_id"],
                        "row_number": r_int,
                        "field_name": s.get("field_name") or text_column,
                        "action": s["recommended_action"],
                        "before": curr_t,
                        "after": next_t,
                    }
                )
            curr_t = next_t

        curr_l = orig_label_val
        for s in label_edits_by_row.get(r_int, []):
            next_l, _ = _apply_single_text_transform(curr_l, s)
            if next_l != curr_l or s.get("edited_text") is not None:
                changes_summary.append(
                    {
                        "suggestion_id": s["id"],
                        "record_id": s["record_id"],
                        "row_number": r_int,
                        "field_name": s.get("field_name") or label_column,
                        "action": s["recommended_action"],
                        "before": curr_l,
                        "after": next_l,
                    }
                )
            curr_l = next_l

        return curr_t, curr_l

    if file_type == "txt":
        lines = decoded_text.splitlines()
        if not lines:
            lines = [decoded_text]
        out_lines: List[str] = []
        for row_num, line in enumerate(lines, start=1):
            if row_num in drop_rows:
                continue
            new_line, _ = _apply_row_edits(row_num, line)
            out_lines.append("" if new_line is None else str(new_line))
        cleaned_bytes = "\n".join(out_lines).encode("utf-8")
        return cleaned_bytes, len(out_lines), changes_summary

    if file_type == "csv":
        stream = io.StringIO(decoded_text, newline="")
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        out_buf = io.StringIO(newline="")
        writer = csv.DictWriter(out_buf, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        kept_count = 0
        for row_num, row in enumerate(reader, start=2):
            if row_num in drop_rows:
                continue
            clean_row = {k: row.get(k) for k in fieldnames}
            orig_t = clean_row.get(text_column) if text_column in clean_row else None
            orig_l = (
                clean_row.get(label_column)
                if (label_column and label_column in clean_row)
                else None
            )
            new_t, new_l = _apply_row_edits(row_num, orig_t, orig_l)
            if text_column in clean_row or new_t is not None:
                clean_row[text_column] = new_t
            if label_column and (label_column in clean_row or new_l is not None):
                clean_row[label_column] = new_l
            writer.writerow(clean_row)
            kept_count += 1
        return out_buf.getvalue().encode("utf-8"), kept_count, changes_summary

    if file_type == "json":
        parsed = json.loads(decoded_text)
        wrapper_key: Optional[str] = None
        was_single_dict = False
        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict):
            for key in ("records", "data", "items", "rows", "documents", "texts"):
                if isinstance(parsed.get(key), list):
                    wrapper_key = key
                    items = parsed[key]
                    break
            else:
                was_single_dict = True
                items = [parsed]
        else:
            items = []

        cleaned_items: List[Any] = []
        for row_num, item in enumerate(items, start=1):
            if row_num in drop_rows:
                continue
            if isinstance(item, dict):
                obj = dict(item)
                orig_t = obj.get(text_column)
                orig_l = obj.get(label_column) if label_column else None
                new_t, new_l = _apply_row_edits(
                    row_num,
                    None if orig_t is None else str(orig_t),
                    None if orig_l is None else str(orig_l),
                )
                if text_column in obj or new_t is not None:
                    obj[text_column] = new_t
                if label_column and (label_column in obj or new_l is not None):
                    obj[label_column] = new_l
                cleaned_items.append(obj)
            elif isinstance(item, str) or item is None:
                new_t, _ = _apply_row_edits(row_num, item)
                cleaned_items.append(new_t)
            else:
                cleaned_items.append(item)

        if wrapper_key is not None and isinstance(parsed, dict):
            out_payload: Any = {**parsed, wrapper_key: cleaned_items}
        elif was_single_dict:
            out_payload = cleaned_items[0] if cleaned_items else {}
        else:
            out_payload = cleaned_items

        cleaned_bytes = json.dumps(out_payload, indent=2, ensure_ascii=False).encode("utf-8")
        return cleaned_bytes, len(cleaned_items), changes_summary

    if file_type == "jsonl":
        lines = decoded_text.splitlines()
        out_lines: List[str] = []
        for row_num, line in enumerate(lines, start=1):
            if line.strip() == "":
                continue
            if row_num in drop_rows:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                # Preserve malformed lines untouched unless user edited text directly
                new_raw, _ = _apply_row_edits(row_num, line)
                out_lines.append(line if new_raw is None else str(new_raw))
                continue

            if isinstance(obj, dict):
                entry = dict(obj)
                orig_t = entry.get(text_column)
                orig_l = entry.get(label_column) if label_column else None
                new_t, new_l = _apply_row_edits(
                    row_num,
                    None if orig_t is None else str(orig_t),
                    None if orig_l is None else str(orig_l),
                )
                if text_column in entry or new_t is not None:
                    entry[text_column] = new_t
                if label_column and (label_column in entry or new_l is not None):
                    entry[label_column] = new_l
                out_lines.append(json.dumps(entry, ensure_ascii=False))
            else:
                new_val, _ = _apply_row_edits(
                    row_num, None if obj is None else str(obj)
                )
                out_lines.append(json.dumps(new_val, ensure_ascii=False))
        cleaned_bytes = ("\n".join(out_lines) + ("\n" if out_lines else "")).encode("utf-8")
        return cleaned_bytes, len(out_lines), changes_summary

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=f"Unsupported text export format '{file_type}'.",
    )


def _suggestion_to_snapshot(s: TextCorrectionSuggestion) -> Dict[str, Any]:
    return {
        "id": s.id,
        "record_id": s.record_id,
        "row_number": s.row_number,
        "field_name": s.field_name,
        "issue_type": s.issue_type,
        "original_text": s.original_text,
        "matched_text": s.matched_text,
        "suggested_text": s.suggested_text,
        "edited_text": s.edited_text,
        "recommended_action": s.recommended_action,
        "evidence": dict(s.evidence or {}),
    }


def _extract_keep_both_pairs(active_suggestions: List[Dict[str, Any]]) -> Set[Tuple[str, str]]:
    """Collect normalized/semantic text pairs explicitly preserved under Keep Both duplicate policy."""
    kept: Set[Tuple[str, str]] = set()
    for s in active_suggestions:
        if s.get("recommended_action") == "keep_both" and s.get("issue_type") in (
            "normalized_duplicate",
            "semantic_duplicate",
        ):
            t_a = str(s.get("original_text") or "").strip()
            t_b = str(s.get("matched_text") or "").strip()
            if t_a or t_b:
                kept.add(tuple(sorted((t_a, t_b))))
    return kept


def evaluate_text_bytes_quality(
    raw_bytes: bytes,
    file_type: str,
    text_column: str,
    label_column: Optional[str],
    run_config: Optional[Dict[str, Any]],
    *,
    stage: str,
    dataset_version: str,
    active_suggestions: Optional[List[Dict[str, Any]]] = None,
    export_filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Re-run the read-only 5-agent Text detection pipeline on dataset bytes and compute DQS metrics."""
    if file_type.lower().lstrip(".") == "txt" and not raw_bytes.strip():
        return compute_text_quality_scores(
            total_records=0,
            issues=[],
            stage=stage,
            dataset_version=dataset_version,
            export_filename=export_filename,
        )

    preprocessed = preprocess_text_bytes(
        raw_bytes=raw_bytes,
        file_type=file_type,
        selected_text_column=text_column,
        selected_label_column=label_column,
    )
    if not preprocessed.records:
        return compute_text_quality_scores(
            total_records=0,
            issues=[],
            stage=stage,
            dataset_version=dataset_version,
            export_filename=export_filename,
        )

    eval_config = dict(run_config or {})
    # Re-evaluate using the exact same rules and threshold as initial analysis
    pipeline_out = run_text_detection_pipeline(
        preprocessed=preprocessed,
        config=eval_config,
        skip_correction_agent=True,
    )
    kept_pairs = _extract_keep_both_pairs(active_suggestions or [])
    return compute_text_quality_scores(
        total_records=len(preprocessed.records),
        issues=pipeline_out.get("issues", []),
        stage=stage,
        dataset_version=dataset_version,
        policy_kept_pairs=kept_pairs,
        export_filename=export_filename,
    )


def apply_approved_text_corrections(
    run_id: int,
    current_user: User,
    db: Session,
) -> Tuple[TextCleanedExport, List[TextCorrectionSuggestion]]:
    """Apply approved text corrections onto a separate cleaned file without overwriting the original dataset.

    Marks suggestions 'applied' ONLY AFTER the cleaned file and export DB commit succeed.
    """
    session_factory = make_text_session_factory(db)
    user_id = current_user.id

    # Phase 1: Read approved + already-applied suggestions & metadata, then release DB session
    approved = (
        db.query(TextCorrectionSuggestion)
        .filter(
            TextCorrectionSuggestion.text_analysis_run_id == run_id,
            TextCorrectionSuggestion.status == "approved",
        )
        .order_by(TextCorrectionSuggestion.id.asc())
        .all()
    )
    if not approved:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No approved corrections ready to apply. Approve one or more suggestions first.",
        )

    dataset = (
        db.query(TextDataset)
        .join(TextAnalysisRun, TextDataset.id == TextAnalysisRun.text_dataset_id)
        .filter(TextAnalysisRun.id == run_id, TextAnalysisRun.user_id == user_id)
        .first()
    )
    run = db.query(TextAnalysisRun).filter(TextAnalysisRun.id == run_id).first()
    if not dataset or not run:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Text run or dataset not found.")

    already_applied = (
        db.query(TextCorrectionSuggestion)
        .filter(
            TextCorrectionSuggestion.text_analysis_run_id == run_id,
            TextCorrectionSuggestion.status == "applied",
        )
        .order_by(TextCorrectionSuggestion.id.asc())
        .all()
    )
    existing_export_count = (
        db.query(TextCleanedExport)
        .filter(TextCleanedExport.text_analysis_run_id == run_id)
        .count()
    )

    stored_filename = dataset.stored_filename
    dataset_filename = dataset.filename
    file_type = dataset.file_type
    dataset_id = dataset.id
    text_column = run.text_column
    label_column = run.label_column
    approved_ids = [s.id for s in approved]
    approved_snaps = [_suggestion_to_snapshot(s) for s in approved]
    all_active_snaps = [_suggestion_to_snapshot(s) for s in already_applied] + approved_snaps
    run_config = dict(run.config or {})
    summary_report = dict(run.summary_report or {})
    db.rollback()

    # Phase 2: Disk read + pure in-memory cleaned file generation & re-evaluation (no DB connection held)
    source_path = resolve_safe_text_path(stored_filename)
    if not source_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Original uploaded text dataset file not found on disk.",
        )
    raw_bytes = source_path.read_bytes()

    quality_eval = dict(summary_report.get("quality_evaluation") or {})
    before_eval = quality_eval.get("before")
    if not before_eval:
        before_eval = evaluate_text_bytes_quality(
            raw_bytes=raw_bytes,
            file_type=file_type,
            text_column=text_column,
            label_column=label_column,
            run_config=run_config,
            stage="before_correction",
            dataset_version="original",
        )

    cleaned_bytes, total_cleaned_records, changes_summary = _materialize_cleaned_text_dataset(
        raw_bytes=raw_bytes,
        file_type=file_type,
        text_column=text_column,
        label_column=label_column,
        active_suggestions=all_active_snaps,
    )

    version_num = existing_export_count + 1
    clean_display_name = f"cleaned_v{version_num}_{dataset_filename}"[:255]
    after_eval = evaluate_text_bytes_quality(
        raw_bytes=cleaned_bytes,
        file_type=file_type,
        text_column=text_column,
        label_column=label_column,
        run_config=run_config,
        stage="after_correction",
        dataset_version=f"v{version_num}",
        active_suggestions=all_active_snaps,
        export_filename=clean_display_name,
    )
    stored_cleaned_name, _ = save_cleaned_file(cleaned_bytes, file_type)

    # Phase 3: Commit DB state; ONLY mark suggestions 'applied' if persistence succeeds cleanly
    write_db = session_factory()
    try:
        db_run = write_db.query(TextAnalysisRun).filter(TextAnalysisRun.id == run_id).first()
        if not db_run:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Text analysis run not found.")

        fresh_approved = (
            write_db.query(TextCorrectionSuggestion)
            .filter(
                TextCorrectionSuggestion.id.in_(approved_ids),
                TextCorrectionSuggestion.text_analysis_run_id == run_id,
                TextCorrectionSuggestion.status == "approved",
            )
            .order_by(TextCorrectionSuggestion.id.asc())
            .all()
        )
        if len(fresh_approved) != len(approved_ids):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="One or more corrections were already applied or modified.",
            )

        export_record = TextCleanedExport(
            text_analysis_run_id=run_id,
            text_dataset_id=dataset_id,
            user_id=user_id,
            filename=clean_display_name,
            stored_filename=stored_cleaned_name,
            file_type=file_type,
            file_size=len(cleaned_bytes),
            total_records=total_cleaned_records,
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
            after_val = (
                sugg.edited_text
                if sugg.edited_text is not None
                else _ACTION_LABELS.get(sugg.recommended_action, sugg.suggested_text)
            )
            write_db.add(
                TextCorrectionDecision(
                    suggestion_id=sugg.id,
                    text_analysis_run_id=run_id,
                    user_id=user_id,
                    decision="applied",
                    before_value=sugg.original_text,
                    after_value=after_val,
                    notes=f"Applied in export '{clean_display_name}'",
                )
            )

        after_eval["export_id"] = export_record.id
        comparison_eval = build_text_quality_comparison(before_eval, after_eval)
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
        summary_report["quality_score"] = before_eval

        history = list(summary_report.get("correction_history") or [])
        history.append(
            {
                "export_id": export_record.id,
                "filename": clean_display_name,
                "applied_count": len(fresh_approved),
                "suggestion_ids": approved_ids,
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
        write_db.refresh(db_run)
        write_db.refresh(export_record)
        for s in fresh_approved:
            write_db.refresh(s)
            write_db.expunge(s)
        write_db.expunge(export_record)
        return export_record, fresh_approved, summary_report.get("quality_evaluation")
    except Exception:
        write_db.rollback()
        delete_cleaned_file(stored_cleaned_name)
        raise
    finally:
        write_db.close()


def undo_text_corrections(
    run_id: int,
    current_user: User,
    db: Session,
    export_id: Optional[int] = None,
    suggestion_id: Optional[int] = None,
    target_status: str = "pending",
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    """Undo applied text corrections (by batch export_id, latest batch, or single suggestion_id) cleanly."""
    session_factory = make_text_session_factory(db)
    user_id = current_user.id

    run = db.query(TextAnalysisRun).filter(TextAnalysisRun.id == run_id, TextAnalysisRun.user_id == user_id).first()
    dataset = db.query(TextDataset).filter(TextDataset.id == run.text_dataset_id).first() if run else None
    if not run or not dataset:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Text analysis run not found.")

    target_export: Optional[TextCleanedExport] = None
    target_ids: List[int] = []

    if suggestion_id is not None:
        sugg = (
            db.query(TextCorrectionSuggestion)
            .filter(
                TextCorrectionSuggestion.id == suggestion_id,
                TextCorrectionSuggestion.text_analysis_run_id == run_id,
                TextCorrectionSuggestion.status == "applied",
            )
            .first()
        )
        if not sugg:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Applied correction suggestion not found to undo.",
            )
        target_ids = [sugg.id]
    else:
        q = db.query(TextCleanedExport).filter(
            TextCleanedExport.text_analysis_run_id == run_id,
            TextCleanedExport.is_reverted.is_(False),
        )
        if export_id is not None:
            q = q.filter(TextCleanedExport.id == export_id)
        target_export = q.order_by(desc(TextCleanedExport.created_at), desc(TextCleanedExport.id)).first()
        if not target_export:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No active applied correction batch found to undo.",
            )
        target_ids = [int(sid) for sid in (target_export.applied_suggestion_ids or [])]

    all_applied = (
        db.query(TextCorrectionSuggestion)
        .filter(
            TextCorrectionSuggestion.text_analysis_run_id == run_id,
            TextCorrectionSuggestion.status == "applied",
        )
        .order_by(TextCorrectionSuggestion.id.asc())
        .all()
    )
    remaining_active_snaps = [
        _suggestion_to_snapshot(s) for s in all_applied if s.id not in set(target_ids)
    ]
    existing_export_count = (
        db.query(TextCleanedExport)
        .filter(TextCleanedExport.text_analysis_run_id == run_id)
        .count()
    )
    stored_filename = dataset.stored_filename
    file_type = dataset.file_type
    dataset_filename = dataset.filename
    dataset_id = dataset.id
    text_column = run.text_column
    label_column = run.label_column
    run_config = dict(run.config or {})
    target_export_id = target_export.id if target_export else None
    summary_report = dict(run.summary_report or {})
    db.rollback()

    # Rebuild cleaned file & re-evaluate if other applied suggestions remain active
    new_stored_cleaned: Optional[str] = None
    new_cleaned_bytes: Optional[bytes] = None
    new_total_records = 0
    new_changes_summary: List[Dict[str, Any]] = []
    rebuilt_after_eval: Optional[Dict[str, Any]] = None
    rebuilt_name: Optional[str] = None
    if remaining_active_snaps:
        raw_bytes = resolve_safe_text_path(stored_filename).read_bytes()
        new_cleaned_bytes, new_total_records, new_changes_summary = _materialize_cleaned_text_dataset(
            raw_bytes=raw_bytes,
            file_type=file_type,
            text_column=text_column,
            label_column=label_column,
            active_suggestions=remaining_active_snaps,
        )
        rebuilt_name = f"cleaned_v{existing_export_count + 1}_{dataset_filename}"[:255]
        rebuilt_after_eval = evaluate_text_bytes_quality(
            raw_bytes=new_cleaned_bytes,
            file_type=file_type,
            text_column=text_column,
            label_column=label_column,
            run_config=run_config,
            stage="after_correction",
            dataset_version=f"v{existing_export_count + 1}",
            active_suggestions=remaining_active_snaps,
            export_filename=rebuilt_name,
        )
        new_stored_cleaned, _ = save_cleaned_file(new_cleaned_bytes, file_type)

    write_db = session_factory()
    try:
        db_run = write_db.query(TextAnalysisRun).filter(TextAnalysisRun.id == run_id).first()
        if not db_run:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Text analysis run not found.")

        reverted_rows = (
            write_db.query(TextCorrectionSuggestion)
            .filter(
                TextCorrectionSuggestion.text_analysis_run_id == run_id,
                TextCorrectionSuggestion.id.in_(target_ids),
                TextCorrectionSuggestion.status == "applied",
            )
            .all()
        )
        now = datetime.now(timezone.utc)
        for s in reverted_rows:
            s.status = target_status
            s.applied_at = None
            write_db.add(
                TextCorrectionDecision(
                    suggestion_id=s.id,
                    text_analysis_run_id=run_id,
                    user_id=user_id,
                    decision="reverted",
                    before_value=s.edited_text or s.suggested_text,
                    after_value=s.original_text,
                    notes=notes or f"Reverted to {target_status}",
                )
            )

        # Mark active exports that contained reverted IDs as reverted cleanly
        active_exports = (
            write_db.query(TextCleanedExport)
            .filter(
                TextCleanedExport.text_analysis_run_id == run_id,
                TextCleanedExport.is_reverted.is_(False),
            )
            .all()
        )
        target_id_set = set(target_ids)
        for exp in active_exports:
            exp_ids = set(exp.applied_suggestion_ids or [])
            if (target_export_id and exp.id == target_export_id) or bool(exp_ids & target_id_set):
                exp.is_reverted = True

        new_export_obj: Optional[TextCleanedExport] = None
        quality_eval = dict(summary_report.get("quality_evaluation") or {})
        before_eval = quality_eval.get("before")
        exports_eval_map = dict(quality_eval.get("exports") or {})

        if remaining_active_snaps and new_stored_cleaned and new_cleaned_bytes is not None:
            new_name = rebuilt_name or f"cleaned_v{existing_export_count + 1}_{dataset_filename}"[:255]
            new_export_obj = TextCleanedExport(
                text_analysis_run_id=run_id,
                text_dataset_id=dataset_id,
                user_id=user_id,
                filename=new_name,
                stored_filename=new_stored_cleaned,
                file_type=file_type,
                file_size=len(new_cleaned_bytes),
                total_records=new_total_records,
                applied_corrections_count=len(remaining_active_snaps),
                applied_suggestion_ids=[s["id"] for s in remaining_active_snaps],
                changes_summary=new_changes_summary[-100:],
                is_reverted=False,
            )
            write_db.add(new_export_obj)
            write_db.flush()
            if rebuilt_after_eval is not None:
                rebuilt_after_eval["export_id"] = new_export_obj.id
                rebuilt_comparison = build_text_quality_comparison(before_eval, rebuilt_after_eval)
                exports_eval_map[str(new_export_obj.id)] = {
                    "after": rebuilt_after_eval,
                    "comparison": rebuilt_comparison,
                }
                summary_report["quality_evaluation"] = {
                    "before": before_eval,
                    "after": rebuilt_after_eval,
                    "comparison": rebuilt_comparison,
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
            if (target_export_id and entry.get("export_id") == target_export_id) or bool(
                entry_ids & target_id_set
            ):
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
        raise
    finally:
        write_db.close()
