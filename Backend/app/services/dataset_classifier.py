"""Intelligent Dataset Type Detection & Classification Service.

Determines whether an uploaded dataset is Tabular, Text, or Ambiguous by
inspecting structure, columns, value distributions, text/numeric density,
and JSON/JSONL shape rather than relying solely on file extensions.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

from app.core.config import get_settings
from app.services.text_preprocessing import (
    PREFERRED_LABEL_COLUMNS,
    PREFERRED_TEXT_COLUMNS,
    decode_text_bytes,
    preprocess_text_bytes,
)
from app.utils.validators import (
    BINARY_SIGNATURES,
    DatasetValidationError,
    sanitize_display_filename,
    validate_csv_structure,
    validate_file_size,
    validate_xls_structure,
    validate_xlsx_structure,
)

UNIFIED_ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls", "txt", "json", "jsonl"}
TABULAR_SUPPORTED_EXTENSIONS = {"csv", "xlsx", "xls"}
TEXT_SUPPORTED_EXTENSIONS = {"txt", "csv", "json", "jsonl"}

ID_HINT_NAMES = {"id", "_id", "row_id", "user_id", "record_id", "doc_id", "uuid", "index"}
TABULAR_HINT_COLUMNS = {
    "age",
    "price",
    "amount",
    "salary",
    "income",
    "revenue",
    "cost",
    "total",
    "quantity",
    "qty",
    "score",
    "grade",
    "gpa",
    "attendance",
    "marks",
    "year",
    "month",
    "date",
    "dob",
    "email",
    "phone",
    "zip",
    "postal",
    "status",
    "department",
    "gender",
    "country",
    "city",
    "state",
    "product_id",
    "customer_id",
    "order_id",
    "student_id",
}

_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_DATE_RE = re.compile(
    r"^(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})(?:[T\s]\d{1,2}:\d{2}(?::\d{2})?)?$"
)
_BOOL_TOKENS = {"true", "false", "yes", "no", "0", "1"}

TABULAR_PIPELINE_AGENTS = [
    "Missing Value Detection Agent",
    "Duplicate Detection Agent",
    "Anomaly Detection Agent",
    "Data Correction Agent",
    "Supervisor Verification Agent",
]

TEXT_PIPELINE_AGENTS = [
    "Missing Text Detection Agent",
    "Duplicate Text Detection Agent",
    "Text Noise Detection Agent",
    "Spelling & Grammar Detection Agent",
    "Text Structure & Label Validation Agent",
    "Text Supervisor Agent",
]


@dataclass
class DatasetClassificationResult:
    filename: str
    file_type: str
    file_size: int
    detected_type: str  # "tabular" | "text" | "ambiguous"
    confidence: Optional[float]  # None when ambiguous or unreliable
    is_ambiguous: bool
    is_mixed: bool
    classification_reason: str
    supported_types: List[str]
    recommended_text_column: Optional[str] = None
    recommended_label_column: Optional[str] = None
    available_columns: List[str] = field(default_factory=list)
    signals: Dict[str, Any] = field(default_factory=dict)
    sample_preview: List[Dict[str, Any]] = field(default_factory=list)


def _validate_unified_bytes(raw_filename: Optional[str], content: bytes) -> tuple[str, str]:
    display_name = sanitize_display_filename(raw_filename)
    if "." not in display_name:
        raise DatasetValidationError(
            "Invalid filename. Supported formats: CSV, XLSX, XLS, TXT, JSON, JSONL."
        )
    ext = Path(display_name).suffix.lower().lstrip(".")
    if ext not in UNIFIED_ALLOWED_EXTENSIONS:
        raise DatasetValidationError(
            f"Unsupported file format '.{ext}'. Allowed formats: CSV, XLSX, XLS, TXT, JSON, JSONL."
        )

    settings = get_settings()
    validate_file_size(
        content,
        max_bytes=settings.max_upload_size_bytes,
        max_mb=settings.MAX_UPLOAD_SIZE_MB,
    )

    if ext == "xlsx":
        if not (content.startswith(b"PK\x03\x04") or content.startswith(b"PK\x05\x06")):
            raise DatasetValidationError(
                "Invalid .xlsx file content. File does not match Excel archive structure."
            )
    elif ext == "xls":
        if not content.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
            raise DatasetValidationError(
                "Invalid .xls file content. File does not match legacy Excel format."
            )
    else:
        for sig in BINARY_SIGNATURES:
            if content.startswith(sig):
                raise DatasetValidationError(
                    f"Binary file signature detected. Please upload a valid .{ext} file."
                )
        has_wide_bom = content.startswith((b"\xff\xfe", b"\xfe\xff", b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff"))
        if not has_wide_bom and b"\x00" in content[:8192]:
            raise DatasetValidationError(
                f"Null binary bytes detected in uploaded .{ext} file."
            )

    return display_name, ext


def validate_unified_upload_only(raw_filename: Optional[str], content: bytes) -> tuple[str, str, List[str]]:
    """Fast synchronous upload pre-check (<2ms) independent of heavy parsing & classification."""
    display_name, ext = _validate_unified_bytes(raw_filename, content)
    if ext in {"xlsx", "xls"}:
        supported = ["tabular"]
    elif ext in {"txt", "json", "jsonl"}:
        supported = ["text"]
    else:
        supported = ["tabular", "text"]
    return display_name, ext, supported


def _profile_column_values(col_name: str, values: List[Any]) -> Dict[str, Any]:
    non_empty: List[str] = []
    for v in values:
        if v is None:
            continue
        if isinstance(v, float) and pd.isna(v):
            continue
        s = str(v).strip()
        if s != "":
            non_empty.append(s)

    n = len(non_empty)
    col_low = col_name.strip().lower()
    is_id_name = col_low in ID_HINT_NAMES or (
        col_low.endswith("_id") and col_low not in PREFERRED_TEXT_COLUMNS
    )

    if n == 0:
        return {
            "column": col_name,
            "role": "empty",
            "numeric_ratio": 0.0,
            "avg_words": 0.0,
            "avg_chars": 0.0,
            "long_text_ratio": 0.0,
            "unique_ratio": 0.0,
        }

    numeric_hits = sum(1 for s in non_empty if _NUMBER_RE.match(s))
    date_hits = sum(1 for s in non_empty if _DATE_RE.match(s))
    bool_hits = sum(1 for s in non_empty if s.lower() in _BOOL_TOKENS)

    word_counts = [len(s.split()) for s in non_empty]
    char_lengths = [len(s) for s in non_empty]
    avg_words = sum(word_counts) / n
    avg_chars = sum(char_lengths) / n
    long_text_hits = sum(
        1 for s, wc in zip(non_empty, word_counts) if (" " in s and wc >= 4 and len(s) >= 20)
    )
    long_text_ratio = long_text_hits / n
    unique_ratio = len(set(non_empty)) / n

    num_ratio = numeric_hits / n
    date_ratio = date_hits / n
    bool_ratio = bool_hits / n

    if is_id_name and num_ratio >= 0.7 or (is_id_name and avg_words <= 1.2):
        role = "id"
    elif bool_ratio >= 0.85:
        role = "boolean"
    elif num_ratio >= 0.75:
        role = "numeric"
    elif date_ratio >= 0.70:
        role = "datetime"
    elif (
        avg_words >= 4.5
        or long_text_ratio >= 0.35
        or (col_low in PREFERRED_TEXT_COLUMNS and avg_words >= 2.5 and num_ratio < 0.25)
    ):
        role = "free_text"
    else:
        role = "short_categorical"

    return {
        "column": col_name,
        "role": role,
        "numeric_ratio": round(num_ratio, 3),
        "avg_words": round(avg_words, 2),
        "avg_chars": round(avg_chars, 2),
        "long_text_ratio": round(long_text_ratio, 3),
        "unique_ratio": round(unique_ratio, 3),
    }


def _classify_dataframe_columns(
    columns: List[str],
    rows: List[Dict[str, Any]],
    file_type: str,
) -> Dict[str, Any]:
    col_profiles = [
        _profile_column_values(col, [row.get(col) for row in rows[:200]])
        for col in columns
    ]
    free_text_cols = [p for p in col_profiles if p["role"] == "free_text"]
    numeric_cols = [p for p in col_profiles if p["role"] in {"numeric", "datetime", "boolean"}]
    short_cat_cols = [p for p in col_profiles if p["role"] == "short_categorical"]
    id_cols = [p for p in col_profiles if p["role"] == "id"]

    # Choose best text and optional label candidates
    best_text_col: Optional[str] = None
    if free_text_cols:
        best_text_col = max(
            free_text_cols,
            key=lambda p: (
                1 if p["column"].lower() in PREFERRED_TEXT_COLUMNS else 0,
                p["avg_words"],
                p["avg_chars"],
            ),
        )["column"]
    elif columns:
        non_id_cols = [c for c in columns if c.lower() not in ID_HINT_NAMES]
        target_pool = non_id_cols or columns
        lower_map = {c.lower(): c for c in target_pool}
        for hint in PREFERRED_TEXT_COLUMNS:
            if hint in lower_map:
                best_text_col = lower_map[hint]
                break
        if best_text_col is None:
            best_text_col = max(
                [p for p in col_profiles if p["column"] in target_pool],
                key=lambda p: p["avg_chars"],
            )["column"]

    best_label_col: Optional[str] = None
    lower_cols = {c.lower(): c for c in columns if c != best_text_col}
    for lbl_hint in PREFERRED_LABEL_COLUMNS:
        if lbl_hint in lower_cols:
            best_label_col = lower_cols[lbl_hint]
            break

    max_avg_words = max((p["avg_words"] for p in col_profiles), default=0.0)
    total_cols = len(columns)
    tabular_hint_hits = sum(
        1 for c in columns if c.lower() in TABULAR_HINT_COLUMNS
    )
    text_hint_hits = sum(
        1 for c in columns if c.lower() in PREFERRED_TEXT_COLUMNS
    )

    is_mixed = bool(free_text_cols and len(numeric_cols) >= 2)
    is_ambiguous = False
    confidence: Optional[float] = None
    detected_type = "tabular"
    reason = ""

    if file_type in {"xlsx", "xls"}:
        # Spreadsheets naturally belong to Tabular, but we still inspect column composition
        if free_text_cols and not numeric_cols and total_cols <= 2:
            detected_type = "tabular"
            confidence = 0.72
            reason = (
                f"Excel workbook ({len(rows)} rows, {total_cols} columns) holds free-text content "
                f"without numeric metrics; defaulting to Tabular spreadsheet pipeline."
            )
        else:
            detected_type = "tabular"
            struct_ratio = (len(numeric_cols) + len(short_cat_cols) + len(id_cols)) / max(total_cols, 1)
            confidence = round(min(0.98, 0.80 + 0.16 * struct_ratio), 2)
            reason = (
                f"Structured Excel workbook ({len(rows)} sampled rows, {total_cols} columns) with "
                f"{len(numeric_cols)} numeric/date/boolean and {len(short_cat_cols)} categorical column(s)."
            )
        return {
            "detected_type": detected_type,
            "confidence": confidence,
            "is_ambiguous": is_ambiguous,
            "is_mixed": is_mixed,
            "classification_reason": reason,
            "recommended_text_column": best_text_col,
            "recommended_label_column": best_label_col,
            "signals": {
                "total_columns": total_cols,
                "free_text_columns": [p["column"] for p in free_text_cols],
                "numeric_like_columns": [p["column"] for p in numeric_cols],
                "categorical_columns": [p["column"] for p in short_cat_cols],
                "max_avg_words": round(max_avg_words, 2),
                "column_profiles": col_profiles,
            },
        }

    # CSV classification based on content & column structure
    if len(rows) < 2 and total_cols <= 2 and not numeric_cols and not free_text_cols:
        is_ambiguous = True
        detected_type = "ambiguous"
        confidence = None
        reason = (
            "Dataset contains very few records and short non-numeric values; please select Tabular or Text manually."
        )
    elif free_text_cols and len(numeric_cols) == 0:
        detected_type = "text"
        top_text = max(free_text_cols, key=lambda p: p["avg_words"])
        confidence = round(min(0.97, 0.82 + 0.02 * min(top_text["avg_words"], 7.0)), 2)
        reason = (
            f"Contains free-text field '{best_text_col}' (avg {top_text['avg_words']} words, "
            f"{top_text['avg_chars']} chars/record) with no structured numeric metric columns."
        )
    elif free_text_cols and len(numeric_cols) == 1 and (
        max_avg_words >= 4.5 or text_hint_hits >= 1
    ):
        # Classic text dataset with a single rating/helpful-votes numeric column alongside reviews
        detected_type = "text"
        top_text = max(free_text_cols, key=lambda p: p["avg_words"])
        confidence = round(min(0.94, 0.78 + 0.02 * min(top_text["avg_words"], 7.0)), 2)
        reason = (
            f"Dataset is text-heavy: '{best_text_col}' averages {top_text['avg_words']} words/record "
            f"with only 1 numeric column."
        )
    elif free_text_cols and len(numeric_cols) >= 2:
        # Mixed CSV with both structured numeric columns and long text fields
        is_mixed = True
        if len(numeric_cols) >= 4 and len(free_text_cols) == 1 and tabular_hint_hits >= 2:
            detected_type = "tabular"
            confidence = 0.74
            reason = (
                f"Mixed CSV dataset: {len(numeric_cols)} structured numeric/date columns plus free-text "
                f"column '{best_text_col}'. Structured metrics outnumber text columns; you may override to Text."
            )
        else:
            is_ambiguous = True
            detected_type = "ambiguous"
            confidence = None
            reason = (
                f"Mixed dataset detected: contains {len(numeric_cols)} numeric/metric columns AND "
                f"free-text field '{best_text_col}' (avg {max_avg_words:.1f} words). "
                "Please confirm whether to run Tabular or Text analysis."
            )
    elif not free_text_cols and (len(numeric_cols) >= 1 or (total_cols >= 3 and tabular_hint_hits >= 1) or len(short_cat_cols) >= 2):
        detected_type = "tabular"
        struct_strength = (len(numeric_cols) + 0.6 * len(short_cat_cols)) / max(total_cols, 1)
        confidence = round(min(0.97, 0.80 + 0.16 * min(1.0, struct_strength)), 2)
        reason = (
            f"Structured tabular schema ({total_cols} columns): {len(numeric_cols)} numeric/date/boolean "
            f"and {len(short_cat_cols)} categorical column(s), max average {max_avg_words:.1f} words/cell."
        )
    else:
        is_ambiguous = True
        detected_type = "ambiguous"
        confidence = None
        reason = (
            f"Columns ({', '.join(columns[:5])}) contain short values (avg {max_avg_words:.1f} words) "
            "without clear numeric or long-form text dominance. Please confirm dataset type manually."
        )

    return {
        "detected_type": detected_type,
        "confidence": confidence,
        "is_ambiguous": is_ambiguous,
        "is_mixed": is_mixed,
        "classification_reason": reason,
        "recommended_text_column": best_text_col,
        "recommended_label_column": best_label_col,
        "signals": {
            "total_columns": total_cols,
            "free_text_columns": [p["column"] for p in free_text_cols],
            "numeric_like_columns": [p["column"] for p in numeric_cols],
            "categorical_columns": [p["column"] for p in short_cat_cols],
            "max_avg_words": round(max_avg_words, 2),
            "column_profiles": col_profiles,
        },
    }


def classify_dataset_bytes(
    raw_filename: Optional[str],
    content: bytes,
) -> DatasetClassificationResult:
    """Validate and intelligently classify an uploaded dataset from bytes without modifying bytes."""
    total_t0 = time.perf_counter()
    display_name, ext = _validate_unified_bytes(raw_filename, content)

    if ext == "txt":
        # Decode bounded sample (up to 1 MB) for ultra-fast TXT classification without parsing huge corpora inline
        sample_bytes = content[:1048576]
        decoded_text, detected_enc, has_bom, _ = decode_text_bytes(sample_bytes)
        lines = [line for line in decoded_text.splitlines() if line.strip() != ""]
        if not decoded_text.strip() and not content.strip():
            raise DatasetValidationError("Uploaded TXT file contains no text content.")

        avg_words = (
            sum(len(l.split()) for l in lines) / len(lines) if lines else 0.0
        )
        # Check if TXT secretly holds delimiter-separated tabular records (e.g., TSV/CSV disguised as .txt)
        comma_counts = [line.count(",") for line in lines[:20]]
        tab_counts = [line.count("\t") for line in lines[:20]]
        looks_delimited = (
            len(lines) >= 3
            and (
                (min(comma_counts) >= 2 and len(set(comma_counts)) == 1 and avg_words <= 4.0)
                or (min(tab_counts) >= 2 and len(set(tab_counts)) == 1 and avg_words <= 4.0)
            )
        )
        preview = [
            {"row_number": idx + 1, "text": line[:300]}
            for idx, line in enumerate(lines[:10])
        ]
        if looks_delimited:
            return DatasetClassificationResult(
                filename=display_name,
                file_type="txt",
                file_size=len(content),
                detected_type="ambiguous",
                confidence=None,
                is_ambiguous=True,
                is_mixed=False,
                classification_reason=(
                    "Plain-text (.txt) file appears to contain uniformly delimited multi-column rows. "
                    "Confirm Text pipeline or upload as CSV if Tabular modeling is intended."
                ),
                supported_types=["text"],
                recommended_text_column="text",
                available_columns=["text"],
                signals={
                    "encoding": detected_enc,
                    "has_bom": has_bom,
                    "line_count": len(lines),
                    "avg_words_per_line": round(avg_words, 2),
                },
                sample_preview=preview,
            )

        confidence = round(min(0.98, 0.86 + 0.10 * min(1.0, avg_words / 8.0)), 2)
        return DatasetClassificationResult(
            filename=display_name,
            file_type="txt",
            file_size=len(content),
            detected_type="text",
            confidence=confidence,
            is_ambiguous=False,
            is_mixed=False,
            classification_reason=(
                f"Unstructured plain-text corpus ({len(lines)} non-empty line(s), "
                f"avg {avg_words:.1f} words/line) encoded as {detected_enc}."
            ),
            supported_types=["text"],
            recommended_text_column="text",
            available_columns=["text"],
            signals={
                "encoding": detected_enc,
                "has_bom": has_bom,
                "line_count": len(lines),
                "avg_words_per_line": round(avg_words, 2),
            },
            sample_preview=preview,
        )

    if ext in {"json", "jsonl"}:
        # Bound JSONL sample to ~1 MB / complete lines so multi-MB streams classify in milliseconds
        if ext == "jsonl" and len(content) > 1048576:
            cut = content[:1048576].rfind(b"\n")
            sample_payload = content[: cut + 1] if cut > 0 else content[:1048576]
        else:
            sample_payload = content
        prep = preprocess_text_bytes(raw_bytes=sample_payload, file_type=ext)
        sample_dicts = [rec.raw_record for rec in prep.records[:200] if rec.raw_record]
        col_profiles = [
            _profile_column_values(col, [d.get(col) for d in sample_dicts])
            for col in prep.available_columns
        ]
        free_text_cols = [p for p in col_profiles if p["role"] == "free_text"]
        numeric_cols = [p for p in col_profiles if p["role"] in {"numeric", "datetime", "boolean"}]
        avg_text_words = prep.text_stats.get("avg_words_per_record", 0.0)

        preview = [
            {
                "record_id": rec.record_id,
                "row_number": rec.row_number,
                prep.selected_text_column: (rec.original_text or "")[:300],
            }
            for rec in prep.records[:10]
        ]

        # Numeric-only flat JSON without free-text fields: be honest rather than faking high text confidence
        if not prep.malformed_records and not free_text_cols and numeric_cols and avg_text_words < 2.5:
            return DatasetClassificationResult(
                filename=display_name,
                file_type=ext,
                file_size=len(content),
                detected_type="ambiguous",
                confidence=None,
                is_ambiguous=True,
                is_mixed=True,
                classification_reason=(
                    f"{ext.upper()} records contain primarily numeric/structured keys ({len(numeric_cols)} numeric) "
                    "and minimal prose text. Confirm Text Structure/Detection analysis if you want to inspect these JSON records."
                ),
                supported_types=["text"],
                recommended_text_column=prep.selected_text_column,
                recommended_label_column=prep.selected_label_column,
                available_columns=prep.available_columns,
                signals={
                    "total_records": len(prep.records),
                    "malformed_records": len(prep.malformed_records),
                    "avg_words_per_record": avg_text_words,
                    "free_text_columns": [],
                    "numeric_like_columns": [p["column"] for p in numeric_cols],
                },
                sample_preview=preview,
            )

        confidence = round(min(0.97, 0.84 + 0.08 * min(1.0, avg_text_words / 6.0)), 2) if prep.records else 0.78
        mal_note = (
            f" ({len(prep.malformed_records)} malformed record(s) flagged)"
            if prep.malformed_records
            else ""
        )
        return DatasetClassificationResult(
            filename=display_name,
            file_type=ext,
            file_size=len(content),
            detected_type="text",
            confidence=confidence,
            is_ambiguous=False,
            is_mixed=bool(free_text_cols and numeric_cols),
            classification_reason=(
                f"{ext.upper()} document collection ({len(prep.records)} parsed records, "
                f"primary text field '{prep.selected_text_column}', avg {avg_text_words} words/record){mal_note}."
            ),
            supported_types=["text"],
            recommended_text_column=prep.selected_text_column,
            recommended_label_column=prep.selected_label_column,
            available_columns=prep.available_columns,
            signals={
                "total_records": len(prep.records),
                "malformed_records": len(prep.malformed_records),
                "avg_words_per_record": avg_text_words,
                "free_text_columns": [p["column"] for p in free_text_cols],
                "numeric_like_columns": [p["column"] for p in numeric_cols],
            },
            sample_preview=preview,
        )

    if ext in {"xlsx", "xls"}:
        if ext == "xlsx":
            validate_xlsx_structure(content)
            df = pd.read_excel(io.BytesIO(content), engine="openpyxl", nrows=200)
        else:
            validate_xls_structure(content)
            df = pd.read_excel(io.BytesIO(content), engine="xlrd", nrows=200)

        trailing_unnamed = []
        for col in reversed(list(df.columns)):
            if str(col).startswith("Unnamed:") and df[col].isna().all():
                trailing_unnamed.append(col)
            else:
                break
        if trailing_unnamed:
            df = df.drop(columns=trailing_unnamed)

        cols = [str(c) for c in df.columns]
        rows = df.where(pd.notna(df), None).to_dict(orient="records")
        verdict = _classify_dataframe_columns(cols, rows, file_type=ext)
        return DatasetClassificationResult(
            filename=display_name,
            file_type=ext,
            file_size=len(content),
            detected_type=verdict["detected_type"],
            confidence=verdict["confidence"],
            is_ambiguous=verdict["is_ambiguous"],
            is_mixed=verdict["is_mixed"],
            classification_reason=verdict["classification_reason"],
            supported_types=["tabular"],
            recommended_text_column=verdict["recommended_text_column"],
            recommended_label_column=verdict["recommended_label_column"],
            available_columns=cols,
            signals=verdict["signals"],
            sample_preview=[
                {k: (None if v is None else str(v)[:180]) for k, v in r.items()}
                for r in rows[:8]
            ],
        )

    # CSV: inspect headers + sampled values deeply (supports both Tabular and Text)
    encoding = validate_csv_structure(content)
    try:
        df = pd.read_csv(io.BytesIO(content), encoding=encoding, nrows=200, on_bad_lines="error")
        cols = [str(c) for c in df.columns]
        rows = df.where(pd.notna(df), None).to_dict(orient="records")
    except Exception:
        decoded = content[:1048576].decode(encoding, errors="replace")
        reader = csv.DictReader(io.StringIO(decoded, newline=""))
        cols = [c for c in (reader.fieldnames or []) if c]
        rows = [row for _, row in zip(range(200), reader)]

    verdict = _classify_dataframe_columns(cols, rows, file_type="csv")
    logger.info(
        "classify_dataset_bytes completed: filename=%s ext=%s size=%d detected_type=%s elapsed_ms=%.1f",
        display_name,
        ext,
        len(content),
        verdict["detected_type"],
        (time.perf_counter() - total_t0) * 1000.0,
    )
    return DatasetClassificationResult(
        filename=display_name,
        file_type="csv",
        file_size=len(content),
        detected_type=verdict["detected_type"],
        confidence=verdict["confidence"],
        is_ambiguous=verdict["is_ambiguous"],
        is_mixed=verdict["is_mixed"],
        classification_reason=verdict["classification_reason"],
        supported_types=["tabular", "text"],
        recommended_text_column=verdict["recommended_text_column"],
        recommended_label_column=verdict["recommended_label_column"],
        available_columns=cols,
        signals=verdict["signals"],
        sample_preview=[
            {k: (None if v is None else str(v)[:180]) for k, v in r.items()}
            for r in rows[:8]
        ],
    )
