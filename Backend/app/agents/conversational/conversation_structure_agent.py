"""Conversation Structure Agent — validates conversation IDs, turn numbering, sequence & grouping."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from app.services.conversation_preprocessing import PreprocessedConversationDataset


def _parse_turn_number(raw_turn: Optional[str]) -> Optional[float]:
    if raw_turn is None:
        return None
    s = str(raw_turn).strip()
    if not s:
        return None
    try:
        val = float(s)
        if val != val:  # NaN
            return None
        return val
    except ValueError:
        return None


class ConversationStructureAgent:
    """Detects missing conversation IDs, missing/invalid/duplicate turn numbers,
    turn sequence gaps/misordering, and invalid conversation grouping."""

    agent_name = "Conversation Structure Agent"
    issue_category = "conversation_structure"

    def detect(
        self,
        dataset: PreprocessedConversationDataset,
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        cfg = dict(config or {})
        expected_step = max(1, int(cfg.get("expected_turn_step", 1) or 1))
        conv_col = dataset.selected_conversation_column
        turn_col = dataset.selected_turn_column

        issues: List[Dict[str, Any]] = []
        counts = {
            "missing_conversation_id": 0,
            "missing_turn_number": 0,
            "invalid_turn_number": 0,
            "duplicate_turn_number": 0,
            "turn_sequence_gap": 0,
            "incorrect_turn_sequence": 0,
            "invalid_conversation_grouping": 0,
            "malformed_record": 0,
        }

        # Include malformed parsing records from preprocessing
        for mal in dataset.malformed_records:
            counts["malformed_record"] += 1
            rnum = mal.get("row_number")
            issues.append(
                {
                    "agent_name": self.agent_name,
                    "issue_category": self.issue_category,
                    "issue_type": "malformed_record",
                    "severity": "high",
                    "conversation_id": None,
                    "record_id": f"malformed_{rnum}",
                    "row_number": rnum,
                    "turn_number": None,
                    "speaker_role": None,
                    "field_name": None,
                    "original_value": mal.get("raw_snippet"),
                    "matched_record_id": None,
                    "matched_value": None,
                    "similarity_score": None,
                    "suggested_correction": None,
                    "confidence": 0.96,
                    "explanation": mal.get("reason") or "Malformed conversational record encountered during parsing.",
                    "evidence": {"rule": "record_parse_validity", "raw_snippet": mal.get("raw_snippet")},
                    "details": mal,
                }
            )

        records = dataset.records
        records_by_conv: Dict[str, List[Any]] = defaultdict(list)

        # Track contiguous blocks for grouping check
        conv_blocks: Dict[str, int] = defaultdict(int)
        prev_conv: Optional[str] = None

        for idx, rec in enumerate(records):
            cid = (rec.conversation_id or "").strip() if rec.conversation_id is not None else ""

            # 1. Missing conversation ID
            if not conv_col or not cid:
                counts["missing_conversation_id"] += 1
                # Heuristic recovery: if row is strictly between two rows of the same conversation ID
                inferred_cid = None
                if idx > 0 and idx + 1 < len(records):
                    left_c = (records[idx - 1].conversation_id or "").strip()
                    right_c = (records[idx + 1].conversation_id or "").strip()
                    if left_c and left_c == right_c:
                        inferred_cid = left_c
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "missing_conversation_id",
                        "severity": "high",
                        "conversation_id": None,
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "turn_number": rec.turn_number,
                        "speaker_role": rec.speaker_role,
                        "field_name": conv_col or "conversation_id",
                        "original_value": rec.conversation_id,
                        "matched_record_id": None,
                        "matched_value": None,
                        "similarity_score": None,
                        "suggested_correction": inferred_cid,
                        "confidence": 0.97 if not inferred_cid else 0.85,
                        "explanation": (
                            f"Row {rec.row_number} is missing a conversation identifier in column '{conv_col or 'conversation_id'}'."
                            + (f" Surrounding rows belong to conversation '{inferred_cid}'." if inferred_cid else "")
                        ),
                        "evidence": {
                            "rule": "required_conversation_id",
                            "column": conv_col or "conversation_id",
                            "inferred_neighbor_conversation_id": inferred_cid,
                        },
                        "details": {"column": conv_col or "conversation_id"},
                    }
                )
            else:
                records_by_conv[cid].append(rec)
                if cid != prev_conv:
                    conv_blocks[cid] += 1
                    prev_conv = cid

            # 2. Missing / Invalid turn number
            if turn_col:
                raw_t = rec.turn_number
                if raw_t is None or str(raw_t).strip() == "":
                    counts["missing_turn_number"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "missing_turn_number",
                            "severity": "high",
                            "conversation_id": cid or None,
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "turn_number": None,
                            "speaker_role": rec.speaker_role,
                            "field_name": turn_col,
                            "original_value": raw_t,
                            "matched_record_id": None,
                            "matched_value": None,
                            "similarity_score": None,
                            "suggested_correction": None,
                            "confidence": 0.95,
                            "explanation": f"Row {rec.row_number} in conversation '{cid or 'unknown'}' has a missing turn number in '{turn_col}'.",
                            "evidence": {"rule": "required_turn_number", "column": turn_col},
                            "details": {"column": turn_col},
                        }
                    )
                else:
                    parsed_t = _parse_turn_number(raw_t)
                    if parsed_t is None or parsed_t < 0:
                        counts["invalid_turn_number"] += 1
                        issues.append(
                            {
                                "agent_name": self.agent_name,
                                "issue_category": self.issue_category,
                                "issue_type": "invalid_turn_number",
                                "severity": "high",
                                "conversation_id": cid or None,
                                "record_id": rec.record_id,
                                "row_number": rec.row_number,
                                "turn_number": str(raw_t),
                                "speaker_role": rec.speaker_role,
                                "field_name": turn_col,
                                "original_value": str(raw_t),
                                "matched_record_id": None,
                                "matched_value": None,
                                "similarity_score": None,
                                "suggested_correction": None,
                                "confidence": 0.94,
                                "explanation": (
                                    f"Turn number '{raw_t}' at row {rec.row_number} is not a valid non-negative numeric turn index."
                                ),
                                "evidence": {"rule": "numeric_turn_number", "observed_turn": str(raw_t)},
                                "details": {"column": turn_col},
                            }
                        )

        # 3. Conversation-level grouping, duplicate turns, sequence order & gaps
        for cid, conv_recs in records_by_conv.items():
            if conv_blocks.get(cid, 1) > 1:
                # Interleaved non-contiguous conversation rows
                counts["invalid_conversation_grouping"] += 1
                anchor = conv_recs[0]
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "invalid_conversation_grouping",
                        "severity": "medium",
                        "conversation_id": cid,
                        "record_id": anchor.record_id,
                        "row_number": anchor.row_number,
                        "turn_number": anchor.turn_number,
                        "speaker_role": anchor.speaker_role,
                        "field_name": conv_col,
                        "original_value": cid,
                        "matched_record_id": None,
                        "matched_value": None,
                        "similarity_score": None,
                        "suggested_correction": None,
                        "confidence": 0.86,
                        "explanation": (
                            f"Conversation '{cid}' appears across {conv_blocks[cid]} disconnected row blocks "
                            f"(rows {[r.row_number for r in conv_recs[:10]]}), indicating interleaved or broken conversation grouping."
                        ),
                        "evidence": {
                            "rule": "contiguous_conversation_grouping",
                            "blocks_count": conv_blocks[cid],
                            "row_numbers": [r.row_number for r in conv_recs],
                        },
                        "details": {"blocks_count": conv_blocks[cid], "row_numbers": [r.row_number for r in conv_recs]},
                    }
                )

            if not turn_col:
                continue

            valid_turn_recs: List[Tuple[int, float, Any]] = []
            for pos, rec in enumerate(conv_recs):
                pt = _parse_turn_number(rec.turn_number)
                if pt is not None and pt >= 0:
                    valid_turn_recs.append((pos, pt, rec))

            if not valid_turn_recs:
                continue

            # 3a. Duplicate turn numbers within the same conversation
            seen_turns: Dict[float, Any] = {}
            max_turn = max(t for _, t, _ in valid_turn_recs)
            next_free = int(max_turn) + expected_step
            for _, pt, rec in valid_turn_recs:
                if pt in seen_turns:
                    anchor_rec = seen_turns[pt]
                    counts["duplicate_turn_number"] += 1
                    suggested_next = str(next_free)
                    next_free += expected_step
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "duplicate_turn_number",
                            "severity": "high",
                            "conversation_id": cid,
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "turn_number": rec.turn_number,
                            "speaker_role": rec.speaker_role,
                            "field_name": turn_col,
                            "original_value": rec.turn_number,
                            "matched_record_id": anchor_rec.record_id,
                            "matched_value": anchor_rec.turn_number,
                            "similarity_score": 1.0,
                            "suggested_correction": suggested_next,
                            "confidence": 0.94,
                            "explanation": (
                                f"Conversation '{cid}' contains duplicate turn number '{rec.turn_number}' "
                                f"at row {rec.row_number} (already used at row {anchor_rec.row_number})."
                            ),
                            "evidence": {
                                "rule": "unique_turn_per_conversation",
                                "anchor_row_number": anchor_rec.row_number,
                                "duplicate_turn": rec.turn_number,
                            },
                            "details": {"anchor_row_number": anchor_rec.row_number},
                        }
                    )
                else:
                    seen_turns[pt] = rec

            # 3b. Incorrect turn sequence (decreasing relative to row order)
            prev_t: Optional[float] = None
            prev_rec = None
            for _, pt, rec in valid_turn_recs:
                if prev_t is not None and pt < prev_t:
                    counts["incorrect_turn_sequence"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "incorrect_turn_sequence",
                            "severity": "medium",
                            "conversation_id": cid,
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "turn_number": rec.turn_number,
                            "speaker_role": rec.speaker_role,
                            "field_name": turn_col,
                            "original_value": rec.turn_number,
                            "matched_record_id": prev_rec.record_id if prev_rec else None,
                            "matched_value": prev_rec.turn_number if prev_rec else None,
                            "similarity_score": None,
                            "suggested_correction": str(int(prev_t) + expected_step),
                            "confidence": 0.90,
                            "explanation": (
                                f"Conversation '{cid}' turn sequence goes backwards at row {rec.row_number}: "
                                f"turn '{rec.turn_number}' follows turn '{prev_rec.turn_number if prev_rec else prev_t}'."
                            ),
                            "evidence": {
                                "rule": "monotonic_turn_order",
                                "previous_turn": prev_t,
                                "current_turn": pt,
                                "previous_row_number": prev_rec.row_number if prev_rec else None,
                            },
                            "details": {"previous_turn": prev_t, "current_turn": pt},
                        }
                    )
                prev_t = pt
                prev_rec = rec

            # 3c. Turn sequence gaps in sorted unique turns
            unique_turns_map: Dict[float, Any] = {}
            for _, pt, rec in valid_turn_recs:
                unique_turns_map.setdefault(pt, rec)
            sorted_turns = sorted(unique_turns_map.items(), key=lambda x: x[0])
            for idx_s in range(1, len(sorted_turns)):
                prev_val, _ = sorted_turns[idx_s - 1]
                curr_val, curr_rec = sorted_turns[idx_s]
                gap = curr_val - prev_val
                if gap > expected_step + 1e-9:
                    missing_turns = [
                        int(t) if float(t).is_integer() else t
                        for t in range(int(prev_val) + expected_step, int(curr_val), expected_step)
                    ]
                    counts["turn_sequence_gap"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "turn_sequence_gap",
                            "severity": "medium",
                            "conversation_id": cid,
                            "record_id": curr_rec.record_id,
                            "row_number": curr_rec.row_number,
                            "turn_number": curr_rec.turn_number,
                            "speaker_role": curr_rec.speaker_role,
                            "field_name": turn_col,
                            "original_value": curr_rec.turn_number,
                            "matched_record_id": None,
                            "matched_value": str(int(prev_val) if prev_val.is_integer() else prev_val),
                            "similarity_score": None,
                            "suggested_correction": str(int(prev_val) + expected_step),
                            "confidence": 0.91,
                            "explanation": (
                                f"Conversation '{cid}' has a turn sequence gap before row {curr_rec.row_number}: "
                                f"jumps from turn {int(prev_val) if prev_val.is_integer() else prev_val} "
                                f"to {int(curr_val) if curr_val.is_integer() else curr_val} "
                                f"(missing turn(s): {missing_turns[:5]})."
                            ),
                            "evidence": {
                                "rule": "contiguous_turn_sequence",
                                "previous_turn": prev_val,
                                "current_turn": curr_val,
                                "missing_turns": missing_turns[:10],
                            },
                            "details": {"missing_turns": missing_turns[:20]},
                        }
                    )

        return {
            "agent_name": self.agent_name,
            "issues": issues,
            "summary": {
                "total_issues": len(issues),
                "total_conversations_checked": len(records_by_conv),
                "counts": counts,
            },
        }
