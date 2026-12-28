"""Dedicated Phase 1 text dataset validation & preprocessing service.

Preserves original uploaded text verbatim without automatic lowercasing,
punctuation stripping, or mutation. Temporary normalized representations are
only created inside detection algorithms when requested.
"""

from __future__ import annotations

import codecs
import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from charset_normalizer import from_bytes

from app.core.config import get_settings
from app.utils.validators import (
    BINARY_SIGNATURES,
    DatasetValidationError,
    validate_file_size,
)

SUPPORTED_TEXT_EXTENSIONS = {"txt", "csv", "json", "jsonl"}

ALLOWED_TEXT_MIME_TYPES = {
    "txt": {"text/plain", "application/octet-stream", ""},
    "csv": {
        "text/csv",
        "application/csv",
        "text/plain",
        "application/vnd.ms-excel",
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

PREFERRED_TEXT_COLUMNS = (
    "text",
    "content",
    "review",
    "comment",
    "message",
    "description",
    "body",
    "sentence",
    "document",
    "feedback",
    "summary",
    "note",
    "tweet",
    "article",
    "title",
)

PREFERRED_LABEL_COLUMNS = (
    "label",
    "labels",
    "category",
    "categories",
    "sentiment",
    "class",
    "tag",
    "topic",
)

ID_COLUMN_CANDIDATES = ("id", "record_id", "doc_id", "_id", "uuid")

BOM_MAP = (
    (codecs.BOM_UTF8, "utf-8-sig", "UTF-8 BOM"),
    (codecs.BOM_UTF32_LE, "utf-32-le", "UTF-32 LE BOM"),
    (codecs.BOM_UTF32_BE, "utf-32-be", "UTF-32 BE BOM"),
    (codecs.BOM_UTF16_LE, "utf-16-le", "UTF-16 LE BOM"),
    (codecs.BOM_UTF16_BE, "utf-16-be", "UTF-16 BE BOM"),
)


@dataclass
class PreprocessedTextRecord:
    record_id: str
    row_number: int
    field_name: str
    original_text: Optional[str]
    label: Optional[str] = None
    has_label_field: bool = False
    is_missing_field: bool = False
    is_empty: bool = False
    is_malformed: bool = False
    raw_record: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PreprocessedTextDataset:
    file_type: str
    detected_encoding: str
    has_bom: bool
    encoding_issues: List[Dict[str, Any]]
    available_columns: List[str]
    selected_text_column: str
    selected_label_column: Optional[str]
    records: List[PreprocessedTextRecord]
    malformed_records: List[Dict[str, Any]]
    text_stats: Dict[str, Any]


def validate_text_upload(filename: str, content_type: Optional[str], content: bytes) -> str:
    """Validate text dataset extension, MIME type, binary signatures, and size."""
    if not filename or "." not in filename:
        raise DatasetValidationError(
            "Invalid filename. Supported text formats are TXT, CSV, JSON, and JSONL."
        )

    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in SUPPORTED_TEXT_EXTENSIONS:
        raise DatasetValidationError(
            f"Unsupported text dataset format '.{ext}'. Allowed formats: TXT, CSV, JSON, JSONL."
        )

    normalized_mime = (content_type or "").split(";")[0].strip().lower()
    allowed_mimes = ALLOWED_TEXT_MIME_TYPES.get(ext, set())
    if normalized_mime and normalized_mime not in allowed_mimes:
        raise DatasetValidationError(
            f"Invalid MIME type '{normalized_mime}' for .{ext} file."
        )

    if len(content) == 0:
        raise DatasetValidationError("Uploaded file is empty (0 bytes).")

    settings = get_settings()
    validate_file_size(
        content,
        max_bytes=settings.max_upload_size_bytes,
        max_mb=settings.MAX_UPLOAD_SIZE_MB,
    )

    head = content[:32]
    for signature in BINARY_SIGNATURES:
        if head.startswith(signature):
            raise DatasetValidationError(
                "Binary or archive file content detected. Please upload a valid UTF/text dataset."
            )

    # Reject files with dense NUL bytes unless UTF-16/UTF-32 BOM is present.
    has_wide_bom = any(
        content.startswith(bom) for bom, enc, _ in BOM_MAP if "16" in enc or "32" in enc
    )
    if not has_wide_bom and b"\x00" in content[:4096]:
        raise DatasetValidationError(
            "Null binary bytes detected in uploaded file. Please upload a valid text file."
        )

    return ext


def decode_text_bytes(raw_bytes: bytes) -> Tuple[str, str, bool, List[Dict[str, Any]]]:
    """Decode bytes using BOM detection and charset-normalizer while logging encoding problems."""
    encoding_issues: List[Dict[str, Any]] = []
    has_bom = False
    bom_encoding: Optional[str] = None
    payload = raw_bytes

    for bom, enc_name, label in BOM_MAP:
        if raw_bytes.startswith(bom):
            has_bom = True
            bom_encoding = enc_name
            payload = raw_bytes[len(bom):]
            encoding_issues.append(
                {
                    "issue_type": "bom_detected",
                    "severity": "low",
                    "description": f"{label} marker detected and handled during decoding.",
                }
            )
            break

    if bom_encoding:
        try:
            enc_to_decode = "utf-8" if bom_encoding == "utf-8-sig" else bom_encoding
            text = payload.decode(enc_to_decode)
            detected_encoding = bom_encoding
        except UnicodeDecodeError as exc:
            encoding_issues.append(
                {
                    "issue_type": "bom_decode_mismatch",
                    "severity": "medium",
                    "description": f"Failed strict decode as {bom_encoding}: {exc}. Fell back to replacement decoding.",
                }
            )
            text = payload.decode("utf-8", errors="replace")
            detected_encoding = "utf-8-lossy"
    else:
        try:
            text = payload.decode("utf-8")
            detected_encoding = "utf-8"
        except UnicodeDecodeError:
            # Sample first 256 KB for charset detection so multi-MB files do not stall pure-Python detection
            best = from_bytes(payload[:262144]).best()
            candidate_enc = best.encoding if best and best.encoding else None
            text = None
            detected_encoding = "utf-8-lossy"
            for fallback in [c for c in [candidate_enc, "cp1252", "latin-1"] if c]:
                try:
                    text = payload.decode(fallback)
                    detected_encoding = fallback
                    encoding_issues.append(
                        {
                            "issue_type": "non_utf8_encoding",
                            "severity": "medium",
                            "description": f"File is encoded as {fallback} rather than UTF-8.",
                        }
                    )
                    break
                except (UnicodeDecodeError, LookupError):
                    continue
            if text is None:
                text = payload.decode("utf-8", errors="replace")
                encoding_issues.append(
                    {
                        "issue_type": "corrupted_byte_sequence",
                        "severity": "high",
                        "description": "Undecodable byte sequences were replaced with Unicode replacement characters.",
                    }
                )

    if "\ufffd" in text:
        replacement_count = text.count("\ufffd")
        encoding_issues.append(
            {
                "issue_type": "replacement_character",
                "severity": "high",
                "description": f"Detected {replacement_count} Unicode replacement character(s) (U+FFFD) indicating prior encoding corruption.",
                "count": replacement_count,
            }
        )

    if "\r\n" in text and "\n" in text.replace("\r\n", ""):
        encoding_issues.append(
            {
                "issue_type": "mixed_line_endings",
                "severity": "low",
                "description": "Mixed CRLF and LF line endings detected in source file.",
            }
        )

    return text, detected_encoding, has_bom, encoding_issues


def _choose_text_column(
    available_columns: List[str],
    sample_dicts: List[Dict[str, Any]],
    requested_column: Optional[str],
) -> str:
    if requested_column and requested_column in available_columns:
        return requested_column

    lower_map = {col.lower(): col for col in available_columns}
    for candidate in PREFERRED_TEXT_COLUMNS:
        if candidate in lower_map:
            return lower_map[candidate]

    # Score columns by average non-empty string length, deprioritizing ID-like columns.
    best_col = available_columns[0] if available_columns else "text"
    best_score = -1.0
    for col in available_columns:
        if col.lower() in ID_COLUMN_CANDIDATES:
            continue
        lengths = [
            len(str(row[col]))
            for row in sample_dicts[:50]
            if isinstance(row, dict) and row.get(col) is not None
        ]
        avg_len = sum(lengths) / len(lengths) if lengths else 0.0
        if avg_len > best_score:
            best_score = avg_len
            best_col = col

    return best_col


def _choose_label_column(
    available_columns: List[str],
    text_column: str,
    requested_label_column: Optional[str],
) -> Optional[str]:
    if requested_label_column is not None:
        if requested_label_column == "":
            return None
        if requested_label_column in available_columns and requested_label_column != text_column:
            return requested_label_column
        return None

    lower_map = {col.lower(): col for col in available_columns if col != text_column}
    for candidate in PREFERRED_LABEL_COLUMNS:
        if candidate in lower_map:
            return lower_map[candidate]
    return None


def _extract_record_id(row_dict: Optional[Dict[str, Any]], row_number: int, seen_ids: set[str]) -> str:
    candidate_id: Optional[str] = None
    if isinstance(row_dict, dict):
        lower_keys = {str(k).lower(): k for k in row_dict.keys() if k is not None}
        for key in ID_COLUMN_CANDIDATES:
            if key in lower_keys:
                raw_val = row_dict.get(lower_keys[key])
                if raw_val is not None and str(raw_val).strip() != "":
                    candidate_id = str(raw_val).strip()
                    break

    base_id = candidate_id or f"row_{row_number}"
    resolved = base_id
    if resolved in seen_ids:
        resolved = f"{base_id}__r{row_number}"
    seen_ids.add(resolved)
    return resolved


def _coerce_text_value(value: Any) -> Tuple[Optional[str], bool, bool]:
    """Return (original_text, is_missing_field, is_empty) without mutating text."""
    if value is None:
        return None, False, True
    text = value if isinstance(value, str) else str(value)
    if text == "" or text.strip() == "":
        return text, False, True
    return text, False, False


def _parse_txt(raw_text: str) -> Tuple[List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
    available_columns = ["text"]
    lines = raw_text.splitlines()
    if not lines:
        return available_columns, [{"text": raw_text}], []
    rows = [{"text": line} for line in lines]
    return available_columns, rows, []


def _parse_csv(
    raw_text: str,
    explicit_delimiter: Optional[str] = None,
) -> Tuple[List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
    from app.utils.validators import detect_csv_delimiter_from_text

    det = detect_csv_delimiter_from_text(raw_text, explicit_delimiter=explicit_delimiter)
    stream = io.StringIO(raw_text, newline="")
    reader = csv.DictReader(
        stream,
        delimiter=det.delimiter,
        quotechar='"',
        doublequote=True,
    )
    fieldnames = [f for f in (reader.fieldnames or []) if f is not None]
    rows: List[Dict[str, Any]] = []
    malformed: List[Dict[str, Any]] = []

    if not fieldnames:
        malformed.append(
            {
                "row_number": 1,
                "error": "CSV header row is missing or empty.",
                "raw_snippet": raw_text[:200],
            }
        )
        return ["text"], rows, malformed

    for idx, row in enumerate(reader, start=2):
        # Record extra unkeyed CSV cells or truncated columns as malformed rows while retaining row data.
        clean_row: Dict[str, Any] = {}
        extra_cells = row.get(None)
        if extra_cells:
            malformed.append(
                {
                    "row_number": idx,
                    "error": f"CSV row has {len(extra_cells)} extra unaligned column(s) beyond header.",
                    "raw_snippet": str(row)[:200],
                }
            )
        missing_cols = [col for col in fieldnames if row.get(col) is None]
        if missing_cols and len(missing_cols) == len(fieldnames):
            malformed.append(
                {
                    "row_number": idx,
                    "error": "CSV row has no aligned values.",
                    "raw_snippet": str(row)[:200],
                }
            )
        for col in fieldnames:
            clean_row[col] = row.get(col)
        clean_row["__row_number__"] = idx
        rows.append(clean_row)

    return fieldnames, rows, malformed


def _normalize_json_container(parsed: Any) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    malformed: List[Dict[str, Any]] = []

    if isinstance(parsed, list):
        items = parsed
    elif isinstance(parsed, dict):
        items = None
        for wrapper_key in ("records", "data", "items", "rows", "documents", "texts"):
            if isinstance(parsed.get(wrapper_key), list):
                items = parsed[wrapper_key]
                break
        if items is None:
            items = [parsed]
    else:
        malformed.append(
            {
                "row_number": 1,
                "error": f"Top-level JSON value must be an array or object, got {type(parsed).__name__}.",
                "raw_snippet": str(parsed)[:200],
            }
        )
        return rows, malformed

    for idx, item in enumerate(items, start=1):
        if isinstance(item, dict):
            entry = dict(item)
            entry["__row_number__"] = idx
            rows.append(entry)
        elif isinstance(item, str) or item is None:
            rows.append({"text": item, "__row_number__": idx})
        else:
            malformed.append(
                {
                    "row_number": idx,
                    "error": f"Expected JSON object or string at item {idx}, got {type(item).__name__}.",
                    "raw_snippet": str(item)[:200],
                }
            )
    return rows, malformed


def _parse_json(raw_text: str) -> Tuple[List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    malformed: List[Dict[str, Any]] = []
    stripped = raw_text.strip()
    if not stripped:
        malformed.append(
            {"row_number": 1, "error": "JSON document is empty.", "raw_snippet": ""}
        )
        return ["text"], rows, malformed

    try:
        parsed = json.loads(raw_text)
        rows, malformed = _normalize_json_container(parsed)
    except json.JSONDecodeError as exc:
        malformed.append(
            {
                "row_number": exc.lineno,
                "error": f"Malformed JSON syntax at line {exc.lineno}, column {exc.colno}: {exc.msg}",
                "raw_snippet": raw_text[:240],
            }
        )
        # Attempt line-by-line salvage in case file is JSONL saved with .json extension.
        salvage_rows, _ = _salvage_json_lines(raw_text)
        if salvage_rows:
            rows.extend(salvage_rows)

    columns = _collect_columns(rows) or ["text"]
    return columns, rows, malformed


def _salvage_json_lines(raw_text: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    malformed: List[Dict[str, Any]] = []
    lines = raw_text.splitlines()
    for idx, line in enumerate(lines, start=1):
        if line == "":
            # Trailing newline split artifacts are ignored; internal blank lines noted only if empty line inside stream.
            continue
        if line.strip() == "":
            malformed.append(
                {
                    "row_number": idx,
                    "error": "Whitespace-only line in JSONL stream.",
                    "raw_snippet": repr(line),
                }
            )
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                entry = dict(obj)
                entry["__row_number__"] = idx
                rows.append(entry)
            elif isinstance(obj, str) or obj is None:
                rows.append({"text": obj, "__row_number__": idx})
            else:
                malformed.append(
                    {
                        "row_number": idx,
                        "error": f"JSONL record at line {idx} is {type(obj).__name__}, expected JSON object or string.",
                        "raw_snippet": line[:200],
                    }
                )
        except json.JSONDecodeError as exc:
            malformed.append(
                {
                    "row_number": idx,
                    "error": f"Malformed JSONL record at line {idx}: {exc.msg}",
                    "raw_snippet": line[:200],
                }
            )
    return rows, malformed


def _parse_jsonl(raw_text: str) -> Tuple[List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not raw_text.strip():
        return ["text"], [], [
            {"row_number": 1, "error": "JSONL file contains no records.", "raw_snippet": ""}
        ]
    rows, malformed = _salvage_json_lines(raw_text)
    columns = _collect_columns(rows) or ["text"]
    return columns, rows, malformed


def _collect_columns(rows: List[Dict[str, Any]]) -> List[str]:
    ordered: List[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key == "__row_number__":
                continue
            key_str = str(key)
            if key_str not in seen:
                seen.add(key_str)
                ordered.append(key_str)
    return ordered


def compute_text_statistics(
    records: List[PreprocessedTextRecord],
    malformed_count: int = 0,
) -> Dict[str, Any]:
    total_records = len(records)
    empty_records = sum(1 for r in records if r.is_empty or r.is_missing_field)
    non_empty_records = total_records - empty_records

    lengths = [len(r.original_text or "") for r in records]
    word_counts = [
        len((r.original_text or "").split())
        for r in records
        if not (r.is_empty or r.is_missing_field)
    ]
    total_characters = sum(lengths)
    total_words = sum(word_counts)
    avg_words = round(total_words / non_empty_records, 2) if non_empty_records > 0 else 0.0

    return {
        "total_characters": total_characters,
        "total_words": total_words,
        "avg_words_per_record": avg_words,
        "min_length": min(lengths) if lengths else 0,
        "max_length": max(lengths) if lengths else 0,
        "empty_records": empty_records,
        "non_empty_records": non_empty_records,
        "malformed_records": malformed_count,
    }


def preprocess_text_bytes(
    raw_bytes: bytes,
    file_type: str,
    selected_text_column: Optional[str] = None,
    selected_label_column: Optional[str] = None,
    explicit_delimiter: Optional[str] = None,
) -> PreprocessedTextDataset:
    """Decode and parse TXT/CSV/JSON/JSONL bytes while keeping original text intact."""
    ext = file_type.lower().lstrip(".")
    if ext not in SUPPORTED_TEXT_EXTENSIONS:
        raise DatasetValidationError(f"Unsupported text format '{file_type}'.")

    decoded_text, detected_encoding, has_bom, encoding_issues = decode_text_bytes(raw_bytes)

    if ext == "txt":
        available_columns, raw_rows, malformed_records = _parse_txt(decoded_text)
    elif ext == "csv":
        available_columns, raw_rows, malformed_records = _parse_csv(
            decoded_text,
            explicit_delimiter=explicit_delimiter,
        )
    elif ext == "json":
        available_columns, raw_rows, malformed_records = _parse_json(decoded_text)
    else:
        available_columns, raw_rows, malformed_records = _parse_jsonl(decoded_text)

    chosen_text_col = _choose_text_column(available_columns, raw_rows, selected_text_column)
    chosen_label_col = _choose_label_column(
        available_columns, chosen_text_col, selected_label_column
    )

    records: List[PreprocessedTextRecord] = []
    seen_ids: set[str] = set()
    for idx, row in enumerate(raw_rows, start=1):
        row_num = int(row.get("__row_number__", idx))
        raw_clean = {k: v for k, v in row.items() if k != "__row_number__"}
        record_id = _extract_record_id(raw_clean, row_num, seen_ids)

        if chosen_text_col not in raw_clean:
            original_text, is_missing_field, is_empty = None, True, True
        else:
            original_text, is_missing_field, is_empty = _coerce_text_value(
                raw_clean.get(chosen_text_col)
            )

        label_val: Optional[str] = None
        has_label_field = False
        if chosen_label_col:
            has_label_field = chosen_label_col in raw_clean
            raw_lbl = raw_clean.get(chosen_label_col)
            if raw_lbl is not None:
                label_val = raw_lbl if isinstance(raw_lbl, str) else str(raw_lbl)

        records.append(
            PreprocessedTextRecord(
                record_id=record_id,
                row_number=row_num,
                field_name=chosen_text_col,
                original_text=original_text,
                label=label_val,
                has_label_field=has_label_field,
                is_missing_field=is_missing_field,
                is_empty=is_empty,
                is_malformed=False,
                raw_record=raw_clean,
            )
        )

    stats = compute_text_statistics(records, malformed_count=len(malformed_records))
    return PreprocessedTextDataset(
        file_type=ext,
        detected_encoding=detected_encoding,
        has_bom=has_bom,
        encoding_issues=encoding_issues,
        available_columns=available_columns,
        selected_text_column=chosen_text_col,
        selected_label_column=chosen_label_col,
        records=records,
        malformed_records=malformed_records,
        text_stats=stats,
    )


def preprocess_text_file(
    file_path: Path,
    file_type: str,
    selected_text_column: Optional[str] = None,
    selected_label_column: Optional[str] = None,
) -> PreprocessedTextDataset:
    raw_bytes = file_path.read_bytes()
    return preprocess_text_bytes(
        raw_bytes=raw_bytes,
        file_type=file_type,
        selected_text_column=selected_text_column,
        selected_label_column=selected_label_column,
    )
