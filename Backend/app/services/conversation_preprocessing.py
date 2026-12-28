"""Conversational Dataset Preprocessing & Schema Mapping Service.

Supports CSV, XLSX, JSON, and JSONL conversational datasets while preserving
raw uploaded bytes verbatim. Exposes `.to_text_records()` so existing Text
agents (MissingTextAgent, DuplicateTextAgent, TextNoiseAgent, SpellingGrammarAgent)
execute directly without duplicating any text-processing logic.
"""

from __future__ import annotations

import codecs
import csv
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import openpyxl

from app.core.config import get_settings
from app.services.text_preprocessing import (
    PreprocessedTextRecord,
    decode_text_bytes,
)
from app.utils.validators import (
    DatasetValidationError,
    validate_csv_structure,
    validate_file_size,
    validate_xlsx_structure,
)

SUPPORTED_CONVERSATION_EXTENSIONS = {"csv", "xlsx", "json", "jsonl"}

ALLOWED_CONVERSATION_MIME_TYPES = {
    "csv": {
        "text/csv",
        "application/csv",
        "text/plain",
        "application/vnd.ms-excel",
        "application/octet-stream",
        "",
    },
    "xlsx": {
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/zip",
        "application/octet-stream",
        "",
    },
    "json": {"application/json", "text/json", "text/plain", "application/octet-stream", ""},
    "jsonl": {
        "application/jsonl",
        "application/x-ndjson",
        "application/json",
        "text/plain",
        "application/octet-stream",
        "",
    },
}

CONVERSATION_ID_HINTS = (
    "conversation_id",
    "conv_id",
    "session_id",
    "chat_id",
    "thread_id",
    "dialogue_id",
    "dialog_id",
    "ticket_id",
    "case_id",
    "conversation",
    "session",
    "chat",
    "thread",
)
TURN_NUMBER_HINTS = (
    "turn_number",
    "turn_id",
    "turn_idx",
    "turn_index",
    "turn",
    "sequence",
    "seq",
    "sequence_number",
    "message_index",
    "step",
    "order",
    "position",
)
SPEAKER_ROLE_HINTS = (
    "speaker_role",
    "speaker",
    "role",
    "participant",
    "sender",
    "author",
    "actor",
    "from",
    "agent_or_user",
    "party",
)
MESSAGE_HINTS = (
    "message",
    "utterance",
    "content",
    "text",
    "body",
    "transcript",
    "response",
    "prompt",
    "reply",
    "msg",
    "comment",
)
TIMESTAMP_HINTS = (
    "timestamp",
    "created_at",
    "sent_at",
    "message_time",
    "event_time",
    "datetime",
    "time",
    "date",
    "ts",
)


@dataclass
class PreprocessedConversationRecord:
    record_id: str
    row_number: int
    conversation_id: Optional[str]
    turn_number: Optional[str]
    speaker_role: Optional[str]
    message: Optional[str]
    timestamp: Optional[str]
    has_conversation_field: bool = True
    has_turn_field: bool = True
    has_speaker_field: bool = True
    has_message_field: bool = True
    has_timestamp_field: bool = True
    is_empty_message: bool = False
    is_malformed: bool = False
    raw_record: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PreprocessedConversationDataset:
    file_type: str
    detected_encoding: str
    has_bom: bool
    encoding_issues: List[Dict[str, Any]]
    available_columns: List[str]
    selected_conversation_column: Optional[str]
    selected_turn_column: Optional[str]
    selected_speaker_column: Optional[str]
    selected_message_column: str
    selected_timestamp_column: Optional[str]
    records: List[PreprocessedConversationRecord]
    malformed_records: List[Dict[str, Any]]
    conversation_stats: Dict[str, Any]

    def to_text_records(self) -> List[PreprocessedTextRecord]:
        """Adapt conversational utterances to PreprocessedTextRecord for direct Text agent reuse."""
        out: List[PreprocessedTextRecord] = []
        field_name = self.selected_message_column or "message"
        for rec in self.records:
            out.append(
                PreprocessedTextRecord(
                    record_id=rec.record_id,
                    row_number=rec.row_number,
                    field_name=field_name,
                    original_text=rec.message,
                    label=rec.speaker_role,
                    has_label_field=rec.has_speaker_field,
                    is_missing_field=not rec.has_message_field,
                    is_empty=rec.is_empty_message,
                    is_malformed=rec.is_malformed,
                    raw_record=rec.raw_record,
                )
            )
        return out


def validate_conversation_upload(filename: str, content_type: Optional[str], content: bytes) -> str:
    """Validate conversational dataset extension, MIME type, binary signatures, and size."""
    if not filename or "." not in filename:
        raise DatasetValidationError("Invalid filename. Supported formats: CSV, XLSX, JSON, JSONL.")

    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in SUPPORTED_CONVERSATION_EXTENSIONS:
        raise DatasetValidationError(
            f"Unsupported conversational dataset format '.{ext}'. Allowed: CSV, XLSX, JSON, JSONL."
        )

    settings = get_settings()
    validate_file_size(
        content,
        max_bytes=settings.max_upload_size_bytes,
        max_mb=settings.MAX_UPLOAD_SIZE_MB,
    )

    if content_type:
        norm_ct = content_type.split(";")[0].strip().lower()
        if norm_ct not in ALLOWED_CONVERSATION_MIME_TYPES[ext]:
            raise DatasetValidationError(
                f"MIME type '{norm_ct}' does not match '{ext.upper()}' conversational dataset format."
            )

    if ext == "xlsx":
        validate_xlsx_structure(content)
    else:
        if len(content.strip()) == 0:
            raise DatasetValidationError("Uploaded conversational dataset is empty.")
        if ext == "csv":
            validate_csv_structure(content)

    return ext


def _clean_cell_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, float) and str(val) == "nan":
        return None
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val)


def _norm_col(col: str) -> str:
    return col.strip().lower().replace("-", "_").replace(" ", "_")


def _find_column_by_hints(
    columns: List[str],
    hints: Tuple[str, ...],
    exclude: Optional[set[str]] = None,
) -> Optional[str]:
    excluded = exclude or set()
    norm_to_orig: Dict[str, str] = {}
    for c in columns:
        if c not in excluded:
            norm_to_orig.setdefault(_norm_col(c), c)
    for hint in hints:
        if hint in norm_to_orig:
            return norm_to_orig[hint]
    for c in columns:
        if c in excluded:
            continue
        nc = _norm_col(c)
        if any(hint in nc for hint in hints):
            return c
    return None


def detect_conversation_columns(
    columns: List[str],
    *,
    selected_conversation_column: Optional[str] = None,
    selected_turn_column: Optional[str] = None,
    selected_speaker_column: Optional[str] = None,
    selected_message_column: Optional[str] = None,
    selected_timestamp_column: Optional[str] = None,
) -> Dict[str, Optional[str]]:
    """Resolve configurable schema column mappings cleanly."""
    col_set = set(columns)

    def _pick(explicit: Optional[str], hints: Tuple[str, ...], used: set[str]) -> Optional[str]:
        if explicit is not None:
            cleaned = explicit.strip()
            if cleaned == "":
                return None
            if cleaned not in col_set:
                raise DatasetValidationError(
                    f"Configured column '{cleaned}' not found. Available columns: {', '.join(columns)}"
                )
            return cleaned
        return _find_column_by_hints(columns, hints, exclude=used)

    used: set[str] = set()
    conv_col = _pick(selected_conversation_column, CONVERSATION_ID_HINTS, used)
    if conv_col:
        used.add(conv_col)

    msg_col = _pick(selected_message_column, MESSAGE_HINTS, used)
    if not msg_col and columns:
        remaining = [c for c in columns if c not in used]
        msg_col = remaining[-1] if remaining else columns[0]
    if msg_col:
        used.add(msg_col)

    turn_col = _pick(selected_turn_column, TURN_NUMBER_HINTS, used)
    if turn_col:
        used.add(turn_col)

    speaker_col = _pick(selected_speaker_column, SPEAKER_ROLE_HINTS, used)
    if speaker_col:
        used.add(speaker_col)

    ts_col = _pick(selected_timestamp_column, TIMESTAMP_HINTS, used)

    return {
        "conversation_column": conv_col,
        "turn_column": turn_col,
        "speaker_column": speaker_col,
        "message_column": msg_col,
        "timestamp_column": ts_col,
    }


def _flatten_nested_conversation_object(obj: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """Flatten nested JSON conversation objects like {conversation_id, turns/messages: [...]}."""
    list_key = None
    for candidate in ("messages", "turns", "utterances", "dialogue", "conversation", "events"):
        if isinstance(obj.get(candidate), list):
            list_key = candidate
            break
    if list_key is None:
        return None

    parent_meta = {k: v for k, v in obj.items() if k != list_key}
    rows: List[Dict[str, Any]] = []
    for idx, item in enumerate(obj.get(list_key) or [], start=1):
        if isinstance(item, dict):
            merged = dict(parent_meta)
            merged.update(item)
            if not any(k in merged for k in TURN_NUMBER_HINTS):
                merged.setdefault("turn_number", idx)
            rows.append(merged)
        elif item is not None:
            merged = dict(parent_meta)
            merged["turn_number"] = idx
            merged["message"] = str(item)
            rows.append(merged)
    return rows


def _parse_conversation_rows(
    raw_bytes: bytes,
    file_type: str,
) -> Tuple[str, bool, List[Dict[str, Any]], List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Parse CSV, XLSX, JSON, or JSONL into row dicts + encoding & malformed metadata."""
    malformed_records: List[Dict[str, Any]] = []
    encoding_issues: List[Dict[str, Any]] = []
    detected_enc = "utf-8"
    has_bom = False

    if file_type == "xlsx":
        validate_xlsx_structure(raw_bytes)
        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        try:
            ws = wb.active
            row_iter = ws.iter_rows(values_only=True)
            header_row = next(row_iter, None)
            if not header_row:
                raise DatasetValidationError("XLSX file has no header row.")
            columns = [
                str(c).strip() if c is not None and str(c).strip() else f"column_{idx + 1}"
                for idx, c in enumerate(header_row)
            ]
            raw_rows: List[Dict[str, Any]] = []
            for row in row_iter:
                vals = list(row)
                if all(v is None or str(v).strip() == "" for v in vals):
                    continue
                d: Dict[str, Any] = {}
                for idx, col in enumerate(columns):
                    v = vals[idx] if idx < len(vals) else None
                    if hasattr(v, "isoformat"):
                        v = v.isoformat()
                    d[col] = v
                raw_rows.append(d)
        finally:
            wb.close()
        return detected_enc, has_bom, encoding_issues, columns, raw_rows, malformed_records

    decoded, detected_enc, has_bom, encoding_issues = decode_text_bytes(raw_bytes)

    if file_type == "csv":
        from app.utils.validators import detect_csv_delimiter_from_text

        det = detect_csv_delimiter_from_text(decoded)
        reader = csv.DictReader(
            io.StringIO(decoded, newline=""),
            delimiter=det.delimiter,
            quotechar='"',
            doublequote=True,
        )
        if not reader.fieldnames:
            raise DatasetValidationError("CSV file has no header columns.")
        columns = [c for c in reader.fieldnames if c is not None and c != ""]
        raw_rows = []
        for idx, row in enumerate(reader, start=1):
            if None in row and row[None]:
                malformed_records.append(
                    {
                        "row_number": idx,
                        "reason": "Extra unmapped CSV columns encountered.",
                        "raw_snippet": str(row)[:200],
                    }
                )
            clean_row = {k: v for k, v in row.items() if k is not None}
            raw_rows.append(clean_row)
        return detected_enc, has_bom, encoding_issues, columns, raw_rows, malformed_records

    if file_type == "json":
        try:
            parsed = json.loads(decoded)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(f"Invalid JSON structure: {exc}") from exc

        if isinstance(parsed, dict):
            for key in ("conversations", "records", "data", "items", "rows", "examples"):
                if isinstance(parsed.get(key), list):
                    parsed = parsed[key]
                    break
            else:
                flattened = _flatten_nested_conversation_object(parsed)
                parsed = flattened if flattened is not None else [parsed]

        if not isinstance(parsed, list):
            raise DatasetValidationError("JSON conversational dataset must be a list or object of conversation items.")

        raw_rows = []
        seen_cols: List[str] = []
        col_set: set[str] = set()
        for idx, item in enumerate(parsed, start=1):
            if not isinstance(item, dict):
                malformed_records.append(
                    {
                        "row_number": idx,
                        "reason": f"Expected JSON object at element {idx}, got {type(item).__name__}.",
                        "raw_snippet": str(item)[:200],
                    }
                )
                continue
            nested_rows = _flatten_nested_conversation_object(item)
            expanded = nested_rows if nested_rows is not None else [item]
            for row_obj in expanded:
                raw_rows.append(row_obj)
                for k in row_obj.keys():
                    ks = str(k)
                    if ks not in col_set:
                        col_set.add(ks)
                        seen_cols.append(ks)
        return detected_enc, has_bom, encoding_issues, seen_cols, raw_rows, malformed_records

    # JSONL
    raw_rows = []
    seen_cols = []
    col_set = set()
    for line_no, raw_line in enumerate(decoded.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            item = json.loads(stripped)
        except json.JSONDecodeError as exc:
            malformed_records.append(
                {
                    "row_number": line_no,
                    "reason": f"Malformed JSONL line {line_no}: {exc.msg}",
                    "raw_snippet": stripped[:200],
                }
            )
            continue
        if not isinstance(item, dict):
            malformed_records.append(
                {
                    "row_number": line_no,
                    "reason": f"Expected JSON object on JSONL line {line_no}.",
                    "raw_snippet": stripped[:200],
                }
            )
            continue
        nested_rows = _flatten_nested_conversation_object(item)
        expanded = nested_rows if nested_rows is not None else [item]
        for row_obj in expanded:
            raw_rows.append(row_obj)
            for k in row_obj.keys():
                ks = str(k)
                if ks not in col_set:
                    col_set.add(ks)
                    seen_cols.append(ks)

    return detected_enc, has_bom, encoding_issues, seen_cols, raw_rows, malformed_records


def preprocess_conversation_bytes(
    raw_bytes: bytes,
    file_type: str,
    *,
    selected_conversation_column: Optional[str] = None,
    selected_turn_column: Optional[str] = None,
    selected_speaker_column: Optional[str] = None,
    selected_message_column: Optional[str] = None,
    selected_timestamp_column: Optional[str] = None,
) -> PreprocessedConversationDataset:
    """Parse and map a conversational dataset without mutating underlying text or structure."""
    ext = file_type.lower().lstrip(".")
    if ext not in SUPPORTED_CONVERSATION_EXTENSIONS:
        raise DatasetValidationError(f"Unsupported conversational file format '.{ext}'.")

    detected_enc, has_bom, encoding_issues, columns, raw_rows, malformed_records = _parse_conversation_rows(
        raw_bytes, ext
    )
    if not raw_rows and not malformed_records:
        raise DatasetValidationError("Conversational dataset contains no records.")

    mapping = detect_conversation_columns(
        columns,
        selected_conversation_column=selected_conversation_column,
        selected_turn_column=selected_turn_column,
        selected_speaker_column=selected_speaker_column,
        selected_message_column=selected_message_column,
        selected_timestamp_column=selected_timestamp_column,
    )
    conv_col = mapping["conversation_column"]
    turn_col = mapping["turn_column"]
    speaker_col = mapping["speaker_column"]
    msg_col = mapping["message_column"] or "message"
    ts_col = mapping["timestamp_column"]

    records: List[PreprocessedConversationRecord] = []
    conv_turn_counts: Dict[str, int] = defaultdict(int)
    role_counts: Counter[str] = Counter()
    empty_messages = 0
    missing_conv_ids = 0
    missing_turns = 0
    missing_timestamps = 0

    for idx, row in enumerate(raw_rows, start=1):
        rec_id = f"conv_row_{idx}"
        for id_key in ("record_id", "id", "_id", "uuid"):
            if id_key in row and row[id_key] not in (None, ""):
                rec_id = str(row[id_key])
                break

        has_conv = bool(conv_col and conv_col in row)
        has_turn = bool(turn_col and turn_col in row)
        has_speaker = bool(speaker_col and speaker_col in row)
        has_msg = bool(msg_col and msg_col in row)
        has_ts = bool(ts_col and ts_col in row)

        conv_val = _clean_cell_str(row.get(conv_col)) if conv_col else None
        turn_val = _clean_cell_str(row.get(turn_col)) if turn_col else None
        speaker_val = _clean_cell_str(row.get(speaker_col)) if speaker_col else None
        msg_val = _clean_cell_str(row.get(msg_col)) if msg_col else None
        ts_val = _clean_cell_str(row.get(ts_col)) if ts_col else None

        conv_clean = conv_val.strip() if conv_val else None
        turn_clean = turn_val.strip() if turn_val else None
        speaker_clean = speaker_val.strip() if speaker_val else None
        ts_clean = ts_val.strip() if ts_val else None

        is_empty_msg = msg_val is None or msg_val.strip() == ""
        if is_empty_msg:
            empty_messages += 1

        if conv_col is None or not conv_clean:
            missing_conv_ids += 1
        else:
            conv_turn_counts[conv_clean] += 1

        if turn_col is None or not turn_clean:
            missing_turns += 1

        if ts_col is None or not ts_clean:
            missing_timestamps += 1

        if speaker_clean:
            role_counts[speaker_clean] += 1

        records.append(
            PreprocessedConversationRecord(
                record_id=rec_id,
                row_number=idx,
                conversation_id=conv_clean,
                turn_number=turn_clean,
                speaker_role=speaker_clean,
                message=msg_val,
                timestamp=ts_clean,
                has_conversation_field=has_conv,
                has_turn_field=has_turn,
                has_speaker_field=has_speaker,
                has_message_field=has_msg,
                has_timestamp_field=has_ts,
                is_empty_message=is_empty_msg,
                is_malformed=False,
                raw_record=dict(row),
            )
        )

    turn_lengths = list(conv_turn_counts.values())
    total_convs = len(conv_turn_counts)
    stats = {
        "total_records": len(records),
        "total_conversations": total_convs,
        "avg_turns_per_conversation": round(sum(turn_lengths) / total_convs, 2) if total_convs else 0.0,
        "min_turns_per_conversation": min(turn_lengths) if turn_lengths else 0,
        "max_turns_per_conversation": max(turn_lengths) if turn_lengths else 0,
        "empty_messages": empty_messages,
        "missing_conversation_ids": missing_conv_ids,
        "missing_turn_numbers": missing_turns,
        "missing_timestamps": missing_timestamps,
        "malformed_records": len(malformed_records),
        "speaker_roles": dict(role_counts.most_common(30)),
    }

    return PreprocessedConversationDataset(
        file_type=ext,
        detected_encoding=detected_enc,
        has_bom=has_bom,
        encoding_issues=encoding_issues,
        available_columns=columns,
        selected_conversation_column=conv_col,
        selected_turn_column=turn_col,
        selected_speaker_column=speaker_col,
        selected_message_column=msg_col,
        selected_timestamp_column=ts_col,
        records=records,
        malformed_records=malformed_records,
        conversation_stats=stats,
    )


def preprocess_conversation_file(
    file_path: Path,
    file_type: str,
    **column_overrides: Optional[str],
) -> PreprocessedConversationDataset:
    raw_bytes = file_path.read_bytes()
    return preprocess_conversation_bytes(raw_bytes, file_type, **column_overrides)
