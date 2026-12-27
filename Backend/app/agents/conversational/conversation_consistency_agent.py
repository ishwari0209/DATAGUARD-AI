"""Conversation Consistency Agent — validates speaker roles, timestamps, ordering & continuity."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from dateutil import parser as date_parser

from app.services.conversation_preprocessing import PreprocessedConversationDataset

DEFAULT_SPEAKER_ROLE_ALIASES: Dict[str, str] = {
    "user": "user",
    "usr": "user",
    "human": "user",
    "customer": "customer",
    "cust": "customer",
    "client": "client",
    "caller": "caller",
    "patient": "patient",
    "student": "student",
    "assistant": "assistant",
    "asst": "assistant",
    "ai": "assistant",
    "bot": "assistant",
    "chatbot": "assistant",
    "model": "assistant",
    "agent": "agent",
    "support": "support",
    "rep": "agent",
    "representative": "agent",
    "advisor": "advisor",
    "doctor": "doctor",
    "teacher": "teacher",
    "moderator": "moderator",
    "system": "system",
    "sys": "system",
    "developer": "developer",
    "tool": "tool",
}

KNOWN_VALID_ROLES: Set[str] = {
    "user",
    "assistant",
    "system",
    "human",
    "ai",
    "bot",
    "agent",
    "customer",
    "support",
    "client",
    "moderator",
    "developer",
    "tool",
    "caller",
    "patient",
    "doctor",
    "student",
    "teacher",
    "participant",
    "narrator",
    "speaker_1",
    "speaker_2",
}

_ASSISTANT_LIKE_ROLES = {"assistant", "ai", "bot", "chatbot", "model", "agent", "support"}
_USER_LIKE_ROLES = {"user", "human", "customer", "client", "caller", "patient", "student"}
_ROLE_BAD_SYMBOLS_RE = re.compile(r"[^A-Za-z0-9_\-\s]")


def _parse_timestamp(raw_ts: Optional[str]) -> Optional[datetime]:
    if raw_ts is None:
        return None
    s = str(raw_ts).strip()
    if not s:
        return None
    if re.fullmatch(r"\d{10}(?:\.\d+)?", s):
        try:
            return datetime.fromtimestamp(float(s), tz=timezone.utc)
        except Exception:
            return None
    if re.fullmatch(r"\d{13}", s):
        try:
            return datetime.fromtimestamp(int(s) / 1000.0, tz=timezone.utc)
        except Exception:
            return None
    try:
        dt = date_parser.parse(s, fuzzy=False)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _parse_turn_for_sort(raw_turn: Optional[str], fallback_row: int) -> Tuple[float, int]:
    if raw_turn is not None:
        try:
            val = float(str(raw_turn).strip())
            if val == val:
                return (val, fallback_row)
        except ValueError:
            pass
    return (float(fallback_row), fallback_row)


class ConversationConsistencyAgent:
    """Validates speaker roles, timestamps, timestamp ordering, speaker relationships & continuity."""

    agent_name = "Conversation Consistency Agent"
    issue_category = "conversation_consistency"

    def detect(
        self,
        dataset: PreprocessedConversationDataset,
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        cfg = dict(config or {})
        raw_valid_roles = [str(r).strip() for r in (cfg.get("valid_roles") or []) if str(r).strip()]
        explicit_valid_lower = {r.lower(): r for r in raw_valid_roles}
        enforce_alternation = bool(cfg.get("enforce_turn_alternation", False))

        speaker_col = dataset.selected_speaker_column
        ts_col = dataset.selected_timestamp_column
        records = dataset.records

        issues: List[Dict[str, Any]] = []
        counts = {
            "missing_speaker_role": 0,
            "invalid_speaker_role": 0,
            "missing_timestamp": 0,
            "invalid_timestamp": 0,
            "inconsistent_timestamp_ordering": 0,
            "invalid_speaker_relationship": 0,
            "conversation_continuity_gap": 0,
        }

        # Infer dominant role format for casing normalization suggestions
        role_counter: Counter[str] = Counter()
        lower_to_canonical_observed: Dict[str, str] = {}
        for rec in records:
            if rec.speaker_role and rec.speaker_role.strip():
                r_str = rec.speaker_role.strip()
                role_counter[r_str] += 1
        for role_str, _ in role_counter.most_common():
            lower_to_canonical_observed.setdefault(role_str.lower(), role_str)

        parsed_ts_by_row: Dict[int, datetime] = {}
        records_by_conv: Dict[str, List[Any]] = defaultdict(list)

        for rec in records:
            cid = (rec.conversation_id or "").strip() if rec.conversation_id else ""
            if cid:
                records_by_conv[cid].append(rec)

            # 1. Speaker role presence & validity
            if speaker_col:
                raw_role = (rec.speaker_role or "").strip() if rec.speaker_role is not None else ""
                if not raw_role:
                    counts["missing_speaker_role"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "missing_speaker_role",
                            "severity": "high",
                            "conversation_id": cid or None,
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "turn_number": rec.turn_number,
                            "speaker_role": None,
                            "field_name": speaker_col,
                            "original_value": rec.speaker_role,
                            "matched_record_id": None,
                            "matched_value": None,
                            "similarity_score": None,
                            "suggested_correction": None,
                            "confidence": 0.95,
                            "explanation": f"Row {rec.row_number} is missing a speaker role in column '{speaker_col}'.",
                            "evidence": {"rule": "required_speaker_role", "column": speaker_col},
                            "details": {"column": speaker_col},
                        }
                    )
                else:
                    norm_role = raw_role.lower().replace("-", "_").replace(" ", "_")
                    canonical_alias = DEFAULT_SPEAKER_ROLE_ALIASES.get(norm_role)

                    if explicit_valid_lower:
                        if raw_role.lower() not in explicit_valid_lower:
                            suggested_role = None
                            if canonical_alias and canonical_alias in explicit_valid_lower:
                                suggested_role = explicit_valid_lower[canonical_alias]
                            counts["invalid_speaker_role"] += 1
                            issues.append(
                                {
                                    "agent_name": self.agent_name,
                                    "issue_category": self.issue_category,
                                    "issue_type": "invalid_speaker_role",
                                    "severity": "high",
                                    "conversation_id": cid or None,
                                    "record_id": rec.record_id,
                                    "row_number": rec.row_number,
                                    "turn_number": rec.turn_number,
                                    "speaker_role": raw_role,
                                    "field_name": speaker_col,
                                    "original_value": raw_role,
                                    "matched_record_id": None,
                                    "matched_value": None,
                                    "similarity_score": None,
                                    "suggested_correction": suggested_role,
                                    "confidence": 0.93,
                                    "explanation": (
                                        f"Speaker role '{raw_role}' at row {rec.row_number} is not in allowed roles "
                                        f"{raw_valid_roles}."
                                    ),
                                    "evidence": {
                                        "rule": "allowed_speaker_roles",
                                        "allowed_roles": raw_valid_roles,
                                        "observed_role": raw_role,
                                    },
                                    "details": {"allowed_roles": raw_valid_roles},
                                }
                            )
                        elif raw_role != explicit_valid_lower[raw_role.lower()]:
                            canonical_target = explicit_valid_lower[raw_role.lower()]
                            counts["invalid_speaker_role"] += 1
                            issues.append(
                                {
                                    "agent_name": self.agent_name,
                                    "issue_category": self.issue_category,
                                    "issue_type": "invalid_speaker_role",
                                    "severity": "low",
                                    "conversation_id": cid or None,
                                    "record_id": rec.record_id,
                                    "row_number": rec.row_number,
                                    "turn_number": rec.turn_number,
                                    "speaker_role": raw_role,
                                    "field_name": speaker_col,
                                    "original_value": raw_role,
                                    "matched_record_id": None,
                                    "matched_value": canonical_target,
                                    "similarity_score": None,
                                    "suggested_correction": canonical_target,
                                    "confidence": 0.91,
                                    "explanation": (
                                        f"Speaker role casing '{raw_role}' at row {rec.row_number} differs from "
                                        f"configured canonical role '{canonical_target}'."
                                    ),
                                    "evidence": {"rule": "speaker_role_casing", "expected": canonical_target},
                                    "details": {"expected_role": canonical_target},
                                }
                            )
                    else:
                        # Auto validation against known dialogue roles + dataset role consistency
                        is_numeric_only = norm_role.isdigit()
                        has_bad_chars = bool(_ROLE_BAD_SYMBOLS_RE.search(raw_role))
                        looks_known = (
                            norm_role in KNOWN_VALID_ROLES
                            or norm_role in DEFAULT_SPEAKER_ROLE_ALIASES
                            or re.fullmatch(r"(?:speaker|participant|user|agent)_?\d+", norm_role) is not None
                        )
                        dominant_form = lower_to_canonical_observed.get(raw_role.lower())

                        if is_numeric_only or has_bad_chars or (len(norm_role) > 32) or (
                            not looks_known and role_counter.get(raw_role, 0) == 1 and len(role_counter) >= 3
                        ):
                            counts["invalid_speaker_role"] += 1
                            issues.append(
                                {
                                    "agent_name": self.agent_name,
                                    "issue_category": self.issue_category,
                                    "issue_type": "invalid_speaker_role",
                                    "severity": "medium",
                                    "conversation_id": cid or None,
                                    "record_id": rec.record_id,
                                    "row_number": rec.row_number,
                                    "turn_number": rec.turn_number,
                                    "speaker_role": raw_role,
                                    "field_name": speaker_col,
                                    "original_value": raw_role,
                                    "matched_record_id": None,
                                    "matched_value": None,
                                    "similarity_score": None,
                                    "suggested_correction": canonical_alias,
                                    "confidence": 0.87,
                                    "explanation": (
                                        f"Speaker role '{raw_role}' at row {rec.row_number} appears invalid or unexpected "
                                        "compared to standard conversational roles."
                                    ),
                                    "evidence": {
                                        "rule": "speaker_role_taxonomy",
                                        "observed_role": raw_role,
                                        "observed_dataset_roles": dict(role_counter.most_common(10)),
                                    },
                                    "details": {"observed_role": raw_role},
                                }
                            )
                        elif canonical_alias and norm_role != canonical_alias and canonical_alias in {
                            r.lower() for r in role_counter
                        }:
                            counts["invalid_speaker_role"] += 1
                            issues.append(
                                {
                                    "agent_name": self.agent_name,
                                    "issue_category": self.issue_category,
                                    "issue_type": "invalid_speaker_role",
                                    "severity": "low",
                                    "conversation_id": cid or None,
                                    "record_id": rec.record_id,
                                    "row_number": rec.row_number,
                                    "turn_number": rec.turn_number,
                                    "speaker_role": raw_role,
                                    "field_name": speaker_col,
                                    "original_value": raw_role,
                                    "matched_record_id": None,
                                    "matched_value": canonical_alias,
                                    "similarity_score": None,
                                    "suggested_correction": canonical_alias,
                                    "confidence": 0.89,
                                    "explanation": (
                                        f"Speaker role '{raw_role}' at row {rec.row_number} is an alias variant of '{canonical_alias}'."
                                    ),
                                    "evidence": {"rule": "speaker_role_normalization", "canonical": canonical_alias},
                                    "details": {"canonical_role": canonical_alias},
                                }
                            )
                        elif dominant_form and raw_role != dominant_form:
                            counts["invalid_speaker_role"] += 1
                            issues.append(
                                {
                                    "agent_name": self.agent_name,
                                    "issue_category": self.issue_category,
                                    "issue_type": "invalid_speaker_role",
                                    "severity": "low",
                                    "conversation_id": cid or None,
                                    "record_id": rec.record_id,
                                    "row_number": rec.row_number,
                                    "turn_number": rec.turn_number,
                                    "speaker_role": raw_role,
                                    "field_name": speaker_col,
                                    "original_value": raw_role,
                                    "matched_record_id": None,
                                    "matched_value": dominant_form,
                                    "similarity_score": None,
                                    "suggested_correction": dominant_form,
                                    "confidence": 0.90,
                                    "explanation": (
                                        f"Speaker role '{raw_role}' at row {rec.row_number} has inconsistent casing "
                                        f"compared to dataset norm '{dominant_form}'."
                                    ),
                                    "evidence": {"rule": "speaker_casing_consistency", "canonical": dominant_form},
                                    "details": {"canonical_role": dominant_form},
                                }
                            )

            # 2. Timestamp presence & validity
            if ts_col:
                raw_ts = (rec.timestamp or "").strip() if rec.timestamp is not None else ""
                if not raw_ts:
                    counts["missing_timestamp"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "missing_timestamp",
                            "severity": "medium",
                            "conversation_id": cid or None,
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "turn_number": rec.turn_number,
                            "speaker_role": rec.speaker_role,
                            "field_name": ts_col,
                            "original_value": rec.timestamp,
                            "matched_record_id": None,
                            "matched_value": None,
                            "similarity_score": None,
                            "suggested_correction": None,
                            "confidence": 0.94,
                            "explanation": f"Row {rec.row_number} is missing a timestamp value in column '{ts_col}'.",
                            "evidence": {"rule": "required_timestamp", "column": ts_col},
                            "details": {"column": ts_col},
                        }
                    )
                else:
                    parsed_dt = _parse_timestamp(raw_ts)
                    if parsed_dt is None:
                        counts["invalid_timestamp"] += 1
                        issues.append(
                            {
                                "agent_name": self.agent_name,
                                "issue_category": self.issue_category,
                                "issue_type": "invalid_timestamp",
                                "severity": "high",
                                "conversation_id": cid or None,
                                "record_id": rec.record_id,
                                "row_number": rec.row_number,
                                "turn_number": rec.turn_number,
                                "speaker_role": rec.speaker_role,
                                "field_name": ts_col,
                                "original_value": raw_ts,
                                "matched_record_id": None,
                                "matched_value": None,
                                "similarity_score": None,
                                "suggested_correction": None,
                                "confidence": 0.95,
                                "explanation": f"Timestamp '{raw_ts}' at row {rec.row_number} could not be parsed as a valid date/time.",
                                "evidence": {"rule": "parseable_timestamp", "observed_timestamp": raw_ts},
                                "details": {"column": ts_col},
                            }
                        )
                    else:
                        parsed_ts_by_row[rec.row_number] = parsed_dt

        # 3. Conversation-level timestamp ordering, speaker relationships & continuity
        for cid, conv_recs in records_by_conv.items():
            ordered_recs = (
                sorted(conv_recs, key=lambda r: _parse_turn_for_sort(r.turn_number, r.row_number))
                if dataset.selected_turn_column
                else conv_recs
            )

            # 3a. Chronological timestamp ordering across turn sequence
            if ts_col:
                prev_dt: Optional[datetime] = None
                prev_dt_rec = None
                for rec in ordered_recs:
                    dt = parsed_ts_by_row.get(rec.row_number)
                    if dt is None:
                        continue
                    if prev_dt is not None and dt < prev_dt:
                        counts["inconsistent_timestamp_ordering"] += 1
                        delta_sec = round((dt - prev_dt).total_seconds(), 2)
                        issues.append(
                            {
                                "agent_name": self.agent_name,
                                "issue_category": self.issue_category,
                                "issue_type": "inconsistent_timestamp_ordering",
                                "severity": "high",
                                "conversation_id": cid,
                                "record_id": rec.record_id,
                                "row_number": rec.row_number,
                                "turn_number": rec.turn_number,
                                "speaker_role": rec.speaker_role,
                                "field_name": ts_col,
                                "original_value": rec.timestamp,
                                "matched_record_id": prev_dt_rec.record_id if prev_dt_rec else None,
                                "matched_value": prev_dt_rec.timestamp if prev_dt_rec else None,
                                "similarity_score": None,
                                "suggested_correction": None,
                                "confidence": 0.94,
                                "explanation": (
                                    f"Timestamp '{rec.timestamp}' at row {rec.row_number} (turn {rec.turn_number or '?'}) "
                                    f"occurs {abs(delta_sec)}s BEFORE previous turn timestamp '{prev_dt_rec.timestamp if prev_dt_rec else prev_dt}' "
                                    f"in conversation '{cid}'."
                                ),
                                "evidence": {
                                    "rule": "chronological_timestamp_ordering",
                                    "previous_timestamp": prev_dt.isoformat(),
                                    "current_timestamp": dt.isoformat(),
                                    "delta_seconds": delta_sec,
                                    "previous_row_number": prev_dt_rec.row_number if prev_dt_rec else None,
                                },
                                "details": {"delta_seconds": delta_sec},
                            }
                        )
                    prev_dt = dt
                    prev_dt_rec = rec

            # 3b. Speaker-to-conversation relationship & continuity
            if speaker_col and len(ordered_recs) >= 2:
                distinct_non_system_roles = {
                    (r.speaker_role or "").strip().lower()
                    for r in ordered_recs
                    if r.speaker_role and (r.speaker_role or "").strip().lower() != "system"
                }

                # Flag conversations where all turns come from a single non-system speaker (broken dialogue mapping)
                if len(distinct_non_system_roles) == 1:
                    anchor = ordered_recs[1]
                    sole_role = next(iter(distinct_non_system_roles))
                    counts["invalid_speaker_relationship"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "invalid_speaker_relationship",
                            "severity": "medium",
                            "conversation_id": cid,
                            "record_id": anchor.record_id,
                            "row_number": anchor.row_number,
                            "turn_number": anchor.turn_number,
                            "speaker_role": anchor.speaker_role,
                            "field_name": speaker_col,
                            "original_value": sole_role,
                            "matched_record_id": ordered_recs[0].record_id,
                            "matched_value": ordered_recs[0].speaker_role,
                            "similarity_score": None,
                            "suggested_correction": None,
                            "confidence": 0.80,
                            "explanation": (
                                f"Conversation '{cid}' ({len(ordered_recs)} turns) contains only a single active speaker role "
                                f"'{sole_role}' with no responder turns."
                            ),
                            "evidence": {
                                "rule": "multi_party_speaker_relationship",
                                "conversation_turns": len(ordered_recs),
                                "roles_present": sorted(distinct_non_system_roles),
                            },
                            "details": {"roles_present": sorted(distinct_non_system_roles)},
                        }
                    )

                # Optional strict alternation / consecutive identical speaker check
                if enforce_alternation:
                    for idx_r in range(1, len(ordered_recs)):
                        prev_r = ordered_recs[idx_r - 1]
                        curr_r = ordered_recs[idx_r]
                        pr = (prev_r.speaker_role or "").strip().lower()
                        cr = (curr_r.speaker_role or "").strip().lower()
                        if pr and cr and pr == cr and pr != "system":
                            counts["invalid_speaker_relationship"] += 1
                            issues.append(
                                {
                                    "agent_name": self.agent_name,
                                    "issue_category": self.issue_category,
                                    "issue_type": "invalid_speaker_relationship",
                                    "severity": "low",
                                    "conversation_id": cid,
                                    "record_id": curr_r.record_id,
                                    "row_number": curr_r.row_number,
                                    "turn_number": curr_r.turn_number,
                                    "speaker_role": curr_r.speaker_role,
                                    "field_name": speaker_col,
                                    "original_value": curr_r.speaker_role,
                                    "matched_record_id": prev_r.record_id,
                                    "matched_value": prev_r.speaker_role,
                                    "similarity_score": None,
                                    "suggested_correction": None,
                                    "confidence": 0.78,
                                    "explanation": (
                                        f"Conversation '{cid}' has consecutive turns by the same speaker '{curr_r.speaker_role}' "
                                        f"at rows {prev_r.row_number} and {curr_r.row_number}."
                                    ),
                                    "evidence": {
                                        "rule": "speaker_turn_alternation",
                                        "previous_row": prev_r.row_number,
                                        "current_row": curr_r.row_number,
                                    },
                                    "details": {"previous_row": prev_r.row_number},
                                }
                            )

                # Continuity check: opening turn starts with an assistant/agent reply without initial prompt
                first_rec = ordered_recs[0]
                first_role = (first_rec.speaker_role or "").strip().lower()
                if first_role in _ASSISTANT_LIKE_ROLES and any(
                    (r.speaker_role or "").strip().lower() in _USER_LIKE_ROLES for r in ordered_recs
                ):
                    counts["conversation_continuity_gap"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "conversation_continuity_gap",
                            "severity": "low",
                            "conversation_id": cid,
                            "record_id": first_rec.record_id,
                            "row_number": first_rec.row_number,
                            "turn_number": first_rec.turn_number,
                            "speaker_role": first_rec.speaker_role,
                            "field_name": speaker_col,
                            "original_value": first_rec.speaker_role,
                            "matched_record_id": None,
                            "matched_value": None,
                            "similarity_score": None,
                            "suggested_correction": None,
                            "confidence": 0.76,
                            "explanation": (
                                f"Conversation '{cid}' begins at row {first_rec.row_number} with responder role "
                                f"'{first_rec.speaker_role}' without a preceding initiating user/customer turn."
                            ),
                            "evidence": {
                                "rule": "opening_turn_continuity",
                                "first_role": first_rec.speaker_role,
                                "first_turn": first_rec.turn_number,
                            },
                            "details": {"first_role": first_rec.speaker_role},
                        }
                    )

        return {
            "agent_name": self.agent_name,
            "issues": issues,
            "summary": {
                "total_issues": len(issues),
                "counts": counts,
                "observed_roles": dict(role_counter.most_common(20)),
            },
        }
