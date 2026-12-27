"""Conversational Data Quality Scoring Service using DataGuard's canonical DQS formula.

DQS = 0.30 * Completeness + 0.25 * Uniqueness + 0.25 * Validity + 0.20 * Consistency
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from app.agents.quality_scorer import DQS_WEIGHTS, compute_weighted_dqs

CONVERSATION_SCORING_FORMULA_NOTES = (
    "Conversational DQS (0–100) = 0.30 × Completeness + 0.25 × Uniqueness + "
    "0.25 × Validity + 0.20 × Consistency. "
    "Each detected issue maps to one dimension and is deduplicated per message row/record so "
    "overlapping agents never double-penalize a single turn."
)

CONVERSATION_METRIC_DEFINITIONS = {
    "completeness": {
        "label": "Completeness",
        "weight": DQS_WEIGHTS["completeness"],
        "definition": (
            "Percentage of conversation turns with non-empty messages and present structural "
            "metadata (conversation_id, turn_number, speaker_role, and timestamp when configured)."
        ),
    },
    "uniqueness": {
        "label": "Uniqueness",
        "weight": DQS_WEIGHTS["uniqueness"],
        "definition": (
            "Percentage of turns without unintended duplicate messages or duplicate turn numbers "
            "within a conversation (exact=1.0, duplicate_turn=0.7, normalized=0.6, semantic=0.25)."
        ),
    },
    "validity": {
        "label": "Validity",
        "weight": DQS_WEIGHTS["validity"],
        "definition": (
            "Percentage of turns satisfying speaker role taxonomy, parseable timestamps, numeric "
            "turn identifiers, text cleanliness, and spelling/grammar checks."
        ),
    },
    "consistency": {
        "label": "Consistency",
        "weight": DQS_WEIGHTS["consistency"],
        "definition": (
            "Percentage of turns following chronological timestamp ordering, contiguous turn sequences, "
            "valid conversation grouping, speaker-conversation relationships, and spacing consistency."
        ),
    },
}

_CONV_COMPLETENESS_TYPES = {
    "missing_field",
    "null_value",
    "empty_string",
    "empty_document",
    "whitespace_only",
    "null_placeholder",
    "missing_conversation_id",
    "missing_turn_number",
    "missing_speaker_role",
    "missing_timestamp",
}

_CONV_VALIDITY_TYPES = {
    "html_tags",
    "corrupted_text",
    "ocr_artifacts",
    "excessive_special_chars",
    "repeated_characters",
    "spelling_error",
    "grammar_error",
    "malformed_record",
    "encoding_inconsistency",
    "invalid_speaker_role",
    "invalid_timestamp",
    "invalid_turn_number",
}

_CONV_CONSISTENCY_TYPES = {
    "excessive_whitespace",
    "spacing_error",
    "repeated_word",
    "inconsistent_formatting",
    "turn_sequence_gap",
    "incorrect_turn_sequence",
    "invalid_conversation_grouping",
    "inconsistent_timestamp_ordering",
    "invalid_speaker_relationship",
    "conversation_continuity_gap",
}

_CONV_DUP_PENALTIES = {
    "exact_duplicate": 1.0,
    "duplicate_turn_number": 0.7,
    "normalized_duplicate": 0.6,
    "intra_record_sentence": 0.4,
    "semantic_duplicate": 0.25,
}


def _record_key(issue: Dict[str, Any]) -> Tuple[str, str]:
    rn = issue.get("row_number")
    if rn is not None:
        return ("row", str(rn))
    return ("id", str(issue.get("record_id") or "dataset"))


def compute_conversation_quality_scores(
    total_records: int,
    total_conversations: int,
    issues: List[Dict[str, Any]],
    *,
    stage: str = "before_correction",
    dataset_version: str = "original",
    policy_kept_pairs: Optional[Iterable[Tuple[str, str]]] = None,
    skipped_record_ids: Optional[Iterable[str]] = None,
    evaluated_at: Optional[str] = None,
    export_id: Optional[int] = None,
    export_filename: Optional[str] = None,
    removed_count: int = 0,
) -> Dict[str, Any]:
    """Compute canonical 0-100 DQS for Conversational datasets without double-counting."""
    ts = evaluated_at or datetime.now(timezone.utc).isoformat()
    n_records = max(0, int(total_records or 0))
    n_convs = max(0, int(total_conversations or 0))
    kept_pairs: Set[Tuple[str, str]] = set(policy_kept_pairs or ())
    skipped_ids: Set[str] = set(skipped_record_ids or ())

    if n_records == 0:
        return {
            "overall_score": 0.0,
            "completeness_score": 0.0,
            "uniqueness_score": 0.0,
            "validity_score": 0.0,
            "consistency_score": 0.0,
            "total_records": 0,
            "total_conversations": n_convs,
            "total_issues": len(issues),
            "removed_count": removed_count,
            "stage": stage,
            "dataset_version": dataset_version,
            "export_id": export_id,
            "export_filename": export_filename,
            "evaluated_at": ts,
            "formula": "DQS = 0.30 * Completeness + 0.25 * Uniqueness + 0.25 * Validity + 0.20 * Consistency",
            "formula_notes": CONVERSATION_SCORING_FORMULA_NOTES,
            "metric_definitions": CONVERSATION_METRIC_DEFINITIONS,
            "breakdown": {
                "incomplete_records": 0,
                "duplicate_penalty_units": 0.0,
                "invalid_records": 0,
                "inconsistent_records": 0,
                "policy_kept_duplicates": 0,
            },
        }

    incomplete_keys: Set[Tuple[str, str]] = set()
    invalid_keys: Set[Tuple[str, str]] = set()
    inconsistent_keys: Set[Tuple[str, str]] = set()
    dup_penalty_by_key: Dict[Tuple[str, str], float] = {}
    policy_kept_count = 0

    for issue in issues:
        cat = str(issue.get("issue_category") or "")
        itype = str(issue.get("issue_type") or "")
        rec_key = _record_key(issue)
        rec_id_str = str(issue.get("record_id") or "")

        if rec_id_str in skipped_ids and itype not in _CONV_COMPLETENESS_TYPES:
            continue

        if cat == "missing_text" or itype in _CONV_COMPLETENESS_TYPES:
            incomplete_keys.add(rec_key)
        elif cat == "duplicate_text" or itype in _CONV_DUP_PENALTIES:
            details = issue.get("details") or {}
            method = details.get("duplicate_method", "")
            penalty_key = "intra_record_sentence" if (itype == "exact_duplicate" and method == "intra_record_sentence") else itype

            if penalty_key in {"normalized_duplicate", "semantic_duplicate", "exact_duplicate"} and kept_pairs:
                t_a = str(issue.get("original_value") or issue.get("original_text") or "").strip()
                t_b = str(issue.get("matched_value") or issue.get("matched_text") or "").strip()
                if tuple(sorted((t_a, t_b))) in kept_pairs:
                    policy_kept_count += 1
                    continue

            weight = _CONV_DUP_PENALTIES.get(penalty_key, 0.5)
            if weight > dup_penalty_by_key.get(rec_key, 0.0):
                dup_penalty_by_key[rec_key] = weight
        elif itype in _CONV_VALIDITY_TYPES or cat in {"text_noise", "spelling_grammar"}:
            invalid_keys.add(rec_key)
        elif itype in _CONV_CONSISTENCY_TYPES or cat in {"conversation_structure", "conversation_consistency"}:
            inconsistent_keys.add(rec_key)
        else:
            inconsistent_keys.add(rec_key)

    comp_issues = min(n_records, len(incomplete_keys))
    val_issues = min(n_records, len(invalid_keys))
    cons_issues = min(n_records, len(inconsistent_keys))
    dup_sum = min(float(n_records), sum(dup_penalty_by_key.values()))

    completeness = round(max(0.0, min(100.0, 100.0 * (1.0 - comp_issues / n_records))), 1)
    uniqueness = round(max(0.0, min(100.0, 100.0 * (1.0 - dup_sum / n_records))), 1)
    validity = round(max(0.0, min(100.0, 100.0 * (1.0 - val_issues / n_records))), 1)
    consistency = round(max(0.0, min(100.0, 100.0 * (1.0 - cons_issues / n_records))), 1)
    overall = compute_weighted_dqs(completeness, uniqueness, validity, consistency)

    return {
        "overall_score": overall,
        "completeness_score": completeness,
        "uniqueness_score": uniqueness,
        "validity_score": validity,
        "consistency_score": consistency,
        "total_records": n_records,
        "total_conversations": n_convs,
        "total_issues": max(0, len(issues) - policy_kept_count),
        "removed_count": removed_count,
        "stage": stage,
        "dataset_version": dataset_version,
        "export_id": export_id,
        "export_filename": export_filename,
        "evaluated_at": ts,
        "formula": "DQS = 0.30 * Completeness + 0.25 * Uniqueness + 0.25 * Validity + 0.20 * Consistency",
        "formula_notes": CONVERSATION_SCORING_FORMULA_NOTES,
        "metric_definitions": CONVERSATION_METRIC_DEFINITIONS,
        "breakdown": {
            "incomplete_records": comp_issues,
            "duplicate_penalty_units": round(dup_sum, 2),
            "invalid_records": val_issues,
            "inconsistent_records": cons_issues,
            "policy_kept_duplicates": policy_kept_count,
        },
    }


def build_conversation_quality_comparison(
    before_eval: Dict[str, Any],
    after_eval: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Build explicit Before-vs-After Conversational DQS comparison metrics."""
    if not before_eval or not after_eval:
        return None

    dims = []
    for key, field_name in (
        ("completeness", "completeness_score"),
        ("uniqueness", "uniqueness_score"),
        ("validity", "validity_score"),
        ("consistency", "consistency_score"),
    ):
        b_val = round(float(before_eval.get(field_name, 0.0)), 1)
        a_val = round(float(after_eval.get(field_name, 0.0)), 1)
        dims.append(
            {
                "key": key,
                "label": CONVERSATION_METRIC_DEFINITIONS[key]["label"],
                "weight_pct": int(round(CONVERSATION_METRIC_DEFINITIONS[key]["weight"] * 100)),
                "before": b_val,
                "after": a_val,
                "delta": round(a_val - b_val, 1),
                "definition": CONVERSATION_METRIC_DEFINITIONS[key]["definition"],
            }
        )

    b_overall = round(float(before_eval.get("overall_score", 0.0)), 1)
    a_overall = round(float(after_eval.get("overall_score", 0.0)), 1)
    delta = round(a_overall - b_overall, 1)
    outcome = "improved" if delta > 0 else ("declined" if delta < 0 else "unchanged")

    issues_before = int(before_eval.get("total_issues", 0))
    issues_after = int(after_eval.get("total_issues", 0))

    return {
        "overall_before": b_overall,
        "overall_after": a_overall,
        "overall_delta": delta,
        "outcome": outcome,
        "records_before": int(before_eval.get("total_records", 0)),
        "records_after": int(after_eval.get("total_records", 0)),
        "conversations_before": int(before_eval.get("total_conversations", 0)),
        "conversations_after": int(after_eval.get("total_conversations", 0)),
        "issues_before": issues_before,
        "issues_after": issues_after,
        "issues_resolved": issues_before - issues_after,
        "remaining_issues": issues_after,
        "removed_count": int(after_eval.get("removed_count", 0)),
        "dimensions": dims,
        "export_id": after_eval.get("export_id"),
        "export_filename": after_eval.get("export_filename"),
        "evaluated_at": after_eval.get("evaluated_at"),
    }
