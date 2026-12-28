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
import posixpath
import re
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from urllib.parse import parse_qs, urlsplit

import pandas as pd
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

from app.core.config import get_settings
from app.services.audio_preprocessing import (
    PREFERRED_AUDIO_COLUMNS,
    PREFERRED_SPEAKER_COLUMNS,
    PREFERRED_TRANSCRIPT_COLUMNS,
    detect_audio_columns,
)
from app.services.conversation_preprocessing import (
    CONVERSATION_ID_HINTS,
    MESSAGE_HINTS,
    SPEAKER_ROLE_HINTS,
    TIMESTAMP_HINTS,
    TURN_NUMBER_HINTS,
    detect_conversation_columns,
    preprocess_conversation_bytes,
)
from app.services.audio_url_service import (
    SUPPORTED_AUDIO_EXTENSIONS,
    detect_audio_signature,
    validate_audio_magic_bytes,
    validate_url_syntax,
)
from app.services.image_preprocessing import (
    METADATA_EXTENSIONS,
    SUPPORTED_IMAGE_EXTENSIONS,
    detect_multimodal_columns,
    inspect_zip_manifest,
)
from app.services.image_url_service import is_http_or_https_url, validate_url_and_resolve
from app.services.text_preprocessing import (
    PREFERRED_LABEL_COLUMNS,
    PREFERRED_TEXT_COLUMNS,
    decode_text_bytes,
    preprocess_text_bytes,
)
from app.utils.validators import (
    BINARY_SIGNATURES,
    DatasetValidationError,
    inspect_csv_structure,
    sanitize_display_filename,
    validate_csv_structure,
    validate_file_size,
    validate_xls_structure,
    validate_xlsx_structure,
)

UNIFIED_ALLOWED_EXTENSIONS = {
    "csv",
    "xlsx",
    "xls",
    "txt",
    "json",
    "jsonl",
    "zip",
    "bundle",
    *SUPPORTED_IMAGE_EXTENSIONS,
    *SUPPORTED_AUDIO_EXTENSIONS,
}
TABULAR_SUPPORTED_EXTENSIONS = {"csv", "xlsx", "xls"}
TEXT_SUPPORTED_EXTENSIONS = {"txt", "csv", "json", "jsonl"}
IMAGE_SUPPORTED_EXTENSIONS = {*SUPPORTED_IMAGE_EXTENSIONS, "zip", "bundle", "csv", "xlsx", "xls", "json", "jsonl"}
AUDIO_SUPPORTED_EXTENSIONS = {*SUPPORTED_AUDIO_EXTENSIONS, "zip", "bundle", "csv", "xlsx", "xls", "json", "jsonl"}
MULTIMODAL_SUPPORTED_EXTENSIONS = {"zip", "bundle", "csv", "xlsx", "xls", "json", "jsonl"}
CONVERSATIONAL_SUPPORTED_EXTENSIONS = {"csv", "xlsx", "json", "jsonl"}

VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm", "wmv", "flv"}

AUDIO_URL_EXPLICIT_NAMES = {
    "audio_url",
    "sound_url",
    "recording_url",
    "clip_url",
    "speech_url",
    "voice_url",
    "mp3_url",
    "wav_url",
    "flac_url",
    "audio_link",
    "sound_link",
    "recording_link",
    "track_url",
    "podcast_url",
}
AUDIO_URL_WEAK_NAMES = {
    "audio",
    "audio_file",
    "audio_path",
    "audio_src",
    "sound",
    "recording",
    "recording_path",
    "clip",
    "clip_path",
    "speech",
    "speech_path",
    "voice",
    "track",
    "wav_path",
    "mp3_path",
    "media_url",
}
_AUDIO_PATH_SEGMENTS = (
    "/audio/",
    "/audios/",
    "/sounds/",
    "/sound/",
    "/speech/",
    "/recordings/",
    "/recording/",
    "/clips/",
    "/voice/",
    "/voices/",
    "/podcasts/",
    "/tracks/",
)

# Meaningful speaker metadata columns (non-technical attributes that make an audio dataset multimodal)
SPEAKER_METADATA_COLUMNS = {
    *PREFERRED_SPEAKER_COLUMNS,
    "speaker_name",
    "speaker_gender",
    "speaker_age",
    "speaker_accent",
    "accent",
    "age_group",
    "gender",
    "dialect",
    "voice",
    "voice_name",
    "actor",
    "actor_name",
    "narrator_name",
    "speaker_role",
    "emotion",
    "language",
    "lang",
    "locale",
}

# Purely technical identifiers / file references / signal specs (must NOT trigger multimodal on their own)
TECHNICAL_METADATA_COLUMNS = {
    "id",
    "_id",
    "row_id",
    "record_id",
    "doc_id",
    "file_id",
    "audio_id",
    "clip_id",
    "recording_id",
    "sample_id",
    "item_id",
    "uuid",
    "guid",
    "index",
    "idx",
    "filename",
    "file_name",
    "filepath",
    "file_path",
    "path",
    "rel_path",
    "relative_path",
    "url",
    "src",
    "format",
    "ext",
    "extension",
    "mime",
    "mime_type",
    "mimetype",
    "content_type",
    "file_size",
    "size",
    "size_bytes",
    "bytes",
    "sha256",
    "md5",
    "hash",
    "checksum",
    "duration",
    "duration_sec",
    "duration_seconds",
    "duration_ms",
    "length",
    "length_seconds",
    "sample_rate",
    "samplerate",
    "sr",
    "channels",
    "num_channels",
    "bit_depth",
    "bitrate",
    "bit_rate",
    "codec",
    "encoding",
    "created_at",
    "updated_at",
    "timestamp",
    "split",
}

IMAGE_URL_EXPLICIT_NAMES = {
    "image_url",
    "img_url",
    "photo_url",
    "thumbnail_url",
    "thumb_url",
    "avatar_url",
    "picture_url",
    "media_url",
    "image_link",
    "img_link",
    "poster_url",
    "icon_url",
    "banner_url",
}
IMAGE_URL_WEAK_NAMES = {
    "image",
    "img",
    "photo",
    "picture",
    "thumbnail",
    "thumb",
    "avatar",
    "poster",
    "artwork",
    "image_src",
    "img_src",
    "src",
    "media",
}
WEBSITE_URL_NAMES = {
    "website",
    "homepage",
    "site",
    "web_url",
    "page_url",
    "article_url",
    "blog_url",
    "docs_url",
    "repo_url",
    "profile_url",
    "source_url",
    "landing_url",
    "referer",
    "referrer",
    "wiki_url",
    "github_url",
}
_WEB_PAGE_EXTENSIONS = {"html", "htm", "php", "asp", "aspx", "jsp", "shtml", "cgi", "cfm", "pdf", "md"}
_IMAGE_PATH_SEGMENTS = ("/images/", "/image/", "/img/", "/imgs/", "/photos/", "/photo/", "/pics/", "/thumbnails/", "/thumb/", "/avatars/", "/avatar/", "/posters/", "/artwork/")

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

IMAGE_PIPELINE_AGENTS = [
    "Missing Image Detection Agent",
    "Duplicate Image Detection Agent",
    "Image Quality Detection Agent",
    "Image Format & Consistency Agent",
    "Image Label Validation Agent",
    "Image Correction Agent",
    "Image Supervisor Agent",
]

AUDIO_PIPELINE_AGENTS = [
    "Audio Integrity Agent",
    "Audio Duplicate Agent",
    "Audio Signal Quality Agent",
    "Audio Metadata Agent",
    "Audio Correction Agent",
    "Audio Supervisor Agent",
]

MULTIMODAL_PIPELINE_AGENTS = [
    "Missing Image Detection Agent",
    "Duplicate Image Detection Agent",
    "Image Quality Detection Agent",
    "Image Format & Consistency Agent",
    "Image Label Validation Agent",
    "Duplicate Text Detection Agent",
    "Tabular Duplicate & Metadata Agents",
    "Image & Multimodal Correction Agent",
    "Multimodal Supervisor Agent",
]

CONVERSATIONAL_PIPELINE_AGENTS = [
    "Missing Text Agent (Reused)",
    "Duplicate Text Agent (Reused)",
    "Text Noise Agent (Reused)",
    "Spelling & Grammar Agent (Reused)",
    "Conversation Structure Agent",
    "Conversation Consistency Agent",
    "Conversational Supervisor Agent",
]


@dataclass
class DatasetClassificationResult:
    filename: str
    file_type: str
    file_size: int
    detected_type: str  # "tabular" | "text" | "image" | "audio" | "multimodal" | "ambiguous"
    confidence: Optional[float]  # None when ambiguous or unreliable
    is_ambiguous: bool
    is_mixed: bool
    classification_reason: str
    supported_types: List[str]
    recommended_text_column: Optional[str] = None
    recommended_label_column: Optional[str] = None
    recommended_image_column: Optional[str] = None
    recommended_audio_column: Optional[str] = None
    available_columns: List[str] = field(default_factory=list)
    signals: Dict[str, Any] = field(default_factory=dict)
    sample_preview: List[Dict[str, Any]] = field(default_factory=list)


def _validate_unified_bytes(raw_filename: Optional[str], content: bytes) -> tuple[str, str]:
    display_name = sanitize_display_filename(raw_filename)
    if "." not in display_name:
        raise DatasetValidationError(
            "Invalid filename. Supported formats: CSV, XLSX, XLS, TXT, JSON, JSONL, ZIP, JPG, PNG, WebP, BMP, TIFF, GIF, WAV, MP3, FLAC, OGG, M4A, AAC, WMA, AIFF, OPUS."
        )
    ext = Path(display_name).suffix.lower().lstrip(".")
    if ext not in UNIFIED_ALLOWED_EXTENSIONS:
        raise DatasetValidationError(
            f"Unsupported file format '.{ext}'. Allowed formats: CSV, XLSX, XLS, TXT, JSON, JSONL, ZIP, JPG, PNG, WebP, BMP, TIFF, GIF, WAV, MP3, FLAC, OGG, M4A, AAC, WMA, AIFF, OPUS."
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
    elif ext in {"zip", "bundle"}:
        if not (content.startswith(b"PK\x03\x04") or content.startswith(b"PK\x05\x06")):
            raise DatasetValidationError(
                "Invalid .zip archive content. File does not match ZIP signature."
            )
        inspect_zip_manifest(content)
    elif ext in SUPPORTED_IMAGE_EXTENSIONS:
        # Image bytes are binary; size validation already passed. Integrity is inspected during classification/preprocessing.
        pass
    elif ext in SUPPORTED_AUDIO_EXTENSIONS:
        # Audio bytes are binary; size validation already passed. Signature is inspected during classification.
        pass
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
    elif ext in SUPPORTED_IMAGE_EXTENSIONS:
        supported = ["image"]
    elif ext in SUPPORTED_AUDIO_EXTENSIONS:
        supported = ["audio"]
    elif ext in {"zip", "bundle"}:
        supported = ["audio", "image", "multimodal", "tabular", "text"]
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
        or (
            (col_low in PREFERRED_TEXT_COLUMNS or col_low in PREFERRED_TRANSCRIPT_COLUMNS)
            and avg_words >= 2.5
            and num_ratio < 0.25
        )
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


def _classify_url_cell(val: Any) -> str:
    """Classify a non-empty cell value into image URL, website URL, generic HTTP URL, or non-URL."""
    s = "" if val is None else str(val).strip()
    if not s:
        return "empty"
    low = s.lower()
    if not (low.startswith("http://") or low.startswith("https://")):
        if "://" in low or low.startswith(("www.", "//")):
            return "non_http_url"
        return "non_url"
    try:
        parsed = urlsplit(s)
    except Exception:
        return "malformed_url"
    if not parsed.netloc:
        return "malformed_url"

    path_low = (parsed.path or "").lower()
    ext = Path(path_low).suffix.lower().lstrip(".")
    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        return "explicit_image_url"
    if ext in _WEB_PAGE_EXTENSIONS:
        return "website_url"

    qs = parse_qs(parsed.query or "")
    for param in ("format", "fm", "ext", "image_format"):
        vals = [v.lower() for v in qs.get(param, [])]
        if any(v in SUPPORTED_IMAGE_EXTENSIONS for v in vals):
            return "image_query_url"
    if ("auto" in qs and "format" in qs.get("auto", [])) or ("fit" in qs and ("w" in qs or "h" in qs)):
        return "image_query_url"

    if any(seg in path_low for seg in _IMAGE_PATH_SEGMENTS):
        return "image_path_url"

    if path_low in {"", "/"} and not parsed.query:
        return "website_url"
    return "generic_http_url"


def _quick_probe_url_is_image(sample_urls: List[str]) -> bool:
    """Optional ultra-fast bounded header probe only for ambiguous extensionless URL columns."""
    import httpx

    for u in sample_urls[:2]:
        ok, _, _, _ = validate_url_and_resolve(u)
        if not ok:
            continue
        try:
            with httpx.Client(follow_redirects=False, timeout=httpx.Timeout(1.5), trust_env=False) as client:
                with client.stream("GET", u) as resp:
                    if resp.status_code == 200:
                        ct = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                        if ct.startswith("image/") and "svg" not in ct:
                            return True
        except Exception:
            continue
    return False


def detect_url_image_columns(
    columns: List[str],
    rows: List[Dict[str, Any]],
    *,
    allow_content_probe: bool = False,
) -> Optional[Dict[str, Any]]:
    """Detect whether structured records contain an HTTP/HTTPS image URL column (distinguishing websites)."""
    if not columns or not rows:
        return None

    best: Optional[Dict[str, Any]] = None
    sample_rows = rows[:200]

    for col in columns:
        col_low = col.strip().lower()
        non_empty = [
            str(r.get(col)).strip()
            for r in sample_rows
            if r.get(col) is not None and str(r.get(col)).strip() != ""
        ]
        if not non_empty:
            continue

        counts: Dict[str, int] = {
            "explicit_image_url": 0,
            "image_query_url": 0,
            "image_path_url": 0,
            "generic_http_url": 0,
            "website_url": 0,
            "non_http_url": 0,
            "malformed_url": 0,
            "non_url": 0,
        }
        generic_http_samples: List[str] = []
        for s in non_empty:
            kind = _classify_url_cell(s)
            counts[kind] = counts.get(kind, 0) + 1
            if kind == "generic_http_url" and len(generic_http_samples) < 2 and is_http_or_https_url(s):
                generic_http_samples.append(s)

        n = len(non_empty)
        http_count = (
            counts["explicit_image_url"]
            + counts["image_query_url"]
            + counts["image_path_url"]
            + counts["generic_http_url"]
            + counts["website_url"]
        )
        if http_count == 0:
            continue

        explicit_ratio = counts["explicit_image_url"] / n
        pattern_count = counts["explicit_image_url"] + counts["image_query_url"] + counts["image_path_url"]
        pattern_ratio = pattern_count / n
        website_ratio = counts["website_url"] / n
        is_explicit_col = col_low in IMAGE_URL_EXPLICIT_NAMES
        is_weak_col = col_low in IMAGE_URL_WEAK_NAMES
        is_website_col = col_low in WEBSITE_URL_NAMES

        if is_website_col and explicit_ratio < 0.50:
            continue

        qualified = False
        probe_confirmed = False
        if is_explicit_col and website_ratio < 0.70 and (http_count >= 1):
            qualified = True
        elif is_weak_col and website_ratio < 0.50 and (pattern_count >= 1 or (http_count / n >= 0.40)):
            qualified = True
        elif (explicit_ratio >= 0.50 or pattern_ratio >= 0.60) and website_ratio < 0.30:
            qualified = True
        elif allow_content_probe and not is_website_col and generic_http_samples and website_ratio < 0.30:
            if _quick_probe_url_is_image(generic_http_samples):
                qualified = True
                probe_confirmed = True

        if not qualified:
            continue

        score = (
            explicit_ratio * 5.0
            + pattern_ratio * 3.0
            + (2.5 if is_explicit_col else (1.5 if is_weak_col else 0.0))
            + (2.0 if probe_confirmed else 0.0)
            - website_ratio * 4.0
        )
        if best is None or score > best["score"]:
            best = {
                "column": col,
                "score": round(score, 3),
                "non_empty_count": n,
                "http_count": http_count,
                "explicit_image_count": counts["explicit_image_url"],
                "pattern_image_count": pattern_count,
                "website_count": counts["website_url"],
                "malformed_or_other_url_count": counts["non_http_url"] + counts["malformed_url"] + counts["non_url"],
                "probe_confirmed": probe_confirmed,
            }

    return best


def _classify_url_image_dataset(
    *,
    display_name: str,
    ext: str,
    file_size: int,
    columns: List[str],
    rows: List[Dict[str, Any]],
    fallback_supported: List[str],
) -> Optional[DatasetClassificationResult]:
    """Classify structured CSV/XLSX/JSON/JSONL datasets with image URLs into IMAGE or MULTIMODAL."""
    url_info = detect_url_image_columns(columns, rows, allow_content_probe=False)
    if not url_info:
        return None

    img_col = url_info["column"]
    col_detect = detect_multimodal_columns(
        columns=columns,
        rows=rows,
        available_image_paths=[],
        requested_image_col=img_col,
    )
    txt_col = col_detect.get("text_column")
    lbl_col = col_detect.get("label_column")

    meaningful_other_cols: List[str] = []
    for c in columns:
        if c == img_col:
            continue
        clow = c.strip().lower()
        if clow in ID_HINT_NAMES or (clow.endswith("_id") and clow not in PREFERRED_TEXT_COLUMNS):
            continue
        # Only count columns that hold meaningful metadata values (or explicit text/label fields)
        has_vals = any(r.get(c) is not None and str(r.get(c)).strip() != "" for r in rows[:200])
        if has_vals or c in {txt_col, lbl_col}:
            meaningful_other_cols.append(c)

    if meaningful_other_cols:
        detected_type = "multimodal"
        supported_ordered = ["multimodal", "image", *[t for t in fallback_supported if t not in {"multimodal", "image"}]]
        reason = (
            f"Detected image URL column '{img_col}' ({url_info['http_count']} HTTP/HTTPS URL(s) across "
            f"{len(rows)} sampled row(s)) paired with metadata column(s): {', '.join(meaningful_other_cols[:6])}."
        )
    else:
        detected_type = "image"
        supported_ordered = ["image", "multimodal", *[t for t in fallback_supported if t not in {"multimodal", "image"}]]
        reason = (
            f"Detected URL-based image collection in column '{img_col}' "
            f"({url_info['http_count']} HTTP/HTTPS URL(s)) with no meaningful additional metadata columns."
        )

    valid_http_ratio = url_info["http_count"] / max(1, url_info["non_empty_count"])
    pattern_bonus = 0.06 if (url_info["explicit_image_count"] > 0 or url_info["pattern_image_count"] > 0) else 0.0
    confidence = round(min(0.96, max(0.76, 0.80 + 0.10 * valid_http_ratio + pattern_bonus)), 2)

    preview = [
        {k: (None if v is None else str(v)[:180]) for k, v in r.items()}
        for r in rows[:8]
    ]
    return DatasetClassificationResult(
        filename=display_name,
        file_type=ext,
        file_size=file_size,
        detected_type=detected_type,
        confidence=confidence,
        is_ambiguous=False,
        is_mixed=bool(meaningful_other_cols),
        classification_reason=reason,
        supported_types=supported_ordered,
        recommended_image_column=img_col,
        recommended_text_column=txt_col,
        recommended_label_column=lbl_col,
        available_columns=columns,
        signals={
            "is_url_dataset": True,
            "image_url_column": img_col,
            "image_count": len(rows),
            "http_url_count": url_info["http_count"],
            "explicit_image_url_count": url_info["explicit_image_count"],
            "metadata_columns": meaningful_other_cols,
            "formats": ["URL"],
        },
        sample_preview=preview,
    )


def _is_speaker_metadata_column(col_name: str) -> bool:
    clow = col_name.strip().lower()
    if clow in SPEAKER_METADATA_COLUMNS:
        return True
    return any(tok in clow for tok in ("speaker", "narrator", "accent", "voice_id", "actor_id"))


def _is_technical_audio_column(col_name: str) -> bool:
    """Return True for pure technical identifiers, file references, and audio signal specs."""
    clow = col_name.strip().lower()
    if _is_speaker_metadata_column(clow):
        return False
    if clow in TECHNICAL_METADATA_COLUMNS or clow in ID_HINT_NAMES:
        return True
    if clow.endswith("_id") and clow not in PREFERRED_TEXT_COLUMNS and clow not in PREFERRED_TRANSCRIPT_COLUMNS:
        return True
    return False


def _classify_audio_url_cell(val: Any) -> str:
    """Classify a non-empty cell value into audio URL, image URL, website URL, generic HTTP URL, or non-URL."""
    s = "" if val is None else str(val).strip()
    if not s:
        return "empty"
    low = s.lower()
    if not (low.startswith("http://") or low.startswith("https://")):
        if "://" in low or low.startswith(("www.", "//")):
            return "non_http_url"
        return "non_url"
    try:
        parsed = urlsplit(s)
    except Exception:
        return "malformed_url"
    if not parsed.netloc:
        return "malformed_url"

    path_low = (parsed.path or "").lower()
    ext = Path(path_low).suffix.lower().lstrip(".")
    if ext in SUPPORTED_AUDIO_EXTENSIONS:
        return "explicit_audio_url"
    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        return "image_url"
    if ext in VIDEO_EXTENSIONS:
        return "video_url"
    if ext in _WEB_PAGE_EXTENSIONS:
        return "website_url"

    qs = parse_qs(parsed.query or "")
    for param in ("format", "fm", "ext", "audio_format"):
        vals = [v.lower() for v in qs.get(param, [])]
        if any(v in SUPPORTED_AUDIO_EXTENSIONS for v in vals):
            return "audio_query_url"

    if any(seg in path_low for seg in _AUDIO_PATH_SEGMENTS):
        return "audio_path_url"

    if path_low in {"", "/"} and not parsed.query:
        return "website_url"
    return "generic_http_url"


def detect_url_audio_columns(
    columns: List[str],
    rows: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Detect whether structured records contain an HTTP/HTTPS audio URL column.

    Distinguishes audio URLs from ordinary website URLs and image URLs without downloading
    files during classification. Validates URL syntax using Phase 1 audio_url_service.
    """
    if not columns or not rows:
        return None

    best: Optional[Dict[str, Any]] = None
    sample_rows = rows[:200]

    for col in columns:
        col_low = col.strip().lower()
        non_empty = [
            str(r.get(col)).strip()
            for r in sample_rows
            if r.get(col) is not None and str(r.get(col)).strip() != ""
        ]
        if not non_empty:
            continue

        counts: Dict[str, int] = {
            "explicit_audio_url": 0,
            "audio_query_url": 0,
            "audio_path_url": 0,
            "image_url": 0,
            "video_url": 0,
            "generic_http_url": 0,
            "website_url": 0,
            "non_http_url": 0,
            "malformed_url": 0,
            "non_url": 0,
        }
        seen_urls: set[str] = set()
        valid_syntax_count = 0
        invalid_syntax_count = 0

        for s in non_empty:
            kind = _classify_audio_url_cell(s)
            counts[kind] = counts.get(kind, 0) + 1
            if kind in {
                "explicit_audio_url",
                "audio_query_url",
                "audio_path_url",
                "generic_http_url",
            } and s not in seen_urls:
                seen_urls.add(s)
                ok, _, _ = validate_url_syntax(s)
                if ok:
                    valid_syntax_count += 1
                else:
                    invalid_syntax_count += 1

        n = len(non_empty)
        audio_http_count = (
            counts["explicit_audio_url"]
            + counts["audio_query_url"]
            + counts["audio_path_url"]
            + counts["generic_http_url"]
        )
        total_http = audio_http_count + counts["website_url"] + counts["image_url"] + counts["video_url"]
        if total_http == 0 or audio_http_count == 0:
            continue

        explicit_ratio = counts["explicit_audio_url"] / n
        pattern_count = counts["explicit_audio_url"] + counts["audio_query_url"] + counts["audio_path_url"]
        pattern_ratio = pattern_count / n
        website_ratio = counts["website_url"] / n
        image_ratio = counts["image_url"] / n
        is_explicit_col = col_low in AUDIO_URL_EXPLICIT_NAMES
        is_weak_col = col_low in AUDIO_URL_WEAK_NAMES
        is_website_col = col_low in WEBSITE_URL_NAMES

        # Reject website-only or image-URL columns
        if is_website_col and explicit_ratio < 0.50:
            continue
        if image_ratio >= 0.40 and explicit_ratio < 0.50:
            continue

        qualified = False
        if is_explicit_col and website_ratio < 0.70 and image_ratio < 0.50 and audio_http_count >= 1:
            qualified = True
        elif is_weak_col and website_ratio < 0.50 and image_ratio < 0.40 and (
            pattern_count >= 1 or (audio_http_count / n >= 0.40)
        ):
            qualified = True
        elif (explicit_ratio >= 0.50 or pattern_ratio >= 0.60) and website_ratio < 0.30 and image_ratio < 0.30:
            qualified = True

        if not qualified:
            continue

        score = (
            explicit_ratio * 5.0
            + pattern_ratio * 3.0
            + (2.5 if is_explicit_col else (1.5 if is_weak_col else 0.0))
            - website_ratio * 4.0
            - image_ratio * 4.0
        )
        if best is None or score > best["score"]:
            best = {
                "column": col,
                "score": round(score, 3),
                "non_empty_count": n,
                "unique_url_count": len(seen_urls),
                "http_count": audio_http_count,
                "valid_syntax_count": valid_syntax_count,
                "invalid_syntax_count": invalid_syntax_count,
                "explicit_audio_count": counts["explicit_audio_url"],
                "pattern_audio_count": pattern_count,
                "website_count": counts["website_url"],
                "image_url_count": counts["image_url"],
                "malformed_or_other_url_count": (
                    counts["non_http_url"] + counts["malformed_url"] + counts["non_url"]
                ),
            }

    return best


def _analyze_audio_metadata_multimodality(
    columns: List[str],
    rows: List[Dict[str, Any]],
    audio_col: Optional[str],
) -> Dict[str, Any]:
    """Inspect metadata columns paired with audio to distinguish AUDIO vs MULTIMODAL.

    Technical identifiers, file references, and signal specs (id, audio_id, filename,
    file_path, format, duration, sample_rate, etc.) do NOT make a dataset multimodal.
    """
    sample_rows = rows[:200]
    transcript_cols: List[str] = []
    speaker_cols: List[str] = []
    image_ref_cols: List[str] = []
    video_ref_cols: List[str] = []
    meaningful_other_cols: List[str] = []
    technical_cols: List[str] = []

    for col in columns:
        if col == audio_col:
            continue
        clow = col.strip().lower()
        non_empty = [
            str(r.get(col)).strip()
            for r in sample_rows
            if r.get(col) is not None and str(r.get(col)).strip() != ""
        ]
        if _is_technical_audio_column(col):
            technical_cols.append(col)
            continue
        if not non_empty:
            continue

        # Check video/image references in other columns
        vid_hits = sum(
            1
            for s in non_empty
            if Path(urlsplit(s).path).suffix.lower().lstrip(".") in VIDEO_EXTENSIONS
        )
        img_hits = sum(
            1
            for s in non_empty
            if Path(urlsplit(s).path).suffix.lower().lstrip(".") in SUPPORTED_IMAGE_EXTENSIONS
        )
        if vid_hits > 0 and vid_hits / len(non_empty) >= 0.30:
            video_ref_cols.append(col)
            continue
        if img_hits > 0 and img_hits / len(non_empty) >= 0.30:
            image_ref_cols.append(col)
            continue

        if _is_speaker_metadata_column(col):
            speaker_cols.append(col)
            continue

        profile = _profile_column_values(col, non_empty)
        if (
            clow in PREFERRED_TRANSCRIPT_COLUMNS
            or clow in PREFERRED_TEXT_COLUMNS
            or profile["role"] == "free_text"
        ):
            transcript_cols.append(col)
            continue

        meaningful_other_cols.append(col)

    is_multimodal = bool(
        transcript_cols
        or speaker_cols
        or image_ref_cols
        or video_ref_cols
        or meaningful_other_cols
    )
    reasons_parts: List[str] = []
    if transcript_cols:
        reasons_parts.append(f"transcript/text column(s): {', '.join(transcript_cols[:3])}")
    if speaker_cols:
        reasons_parts.append(f"speaker metadata column(s): {', '.join(speaker_cols[:3])}")
    if image_ref_cols:
        reasons_parts.append(f"image reference column(s): {', '.join(image_ref_cols[:2])}")
    if video_ref_cols:
        reasons_parts.append(f"video reference column(s): {', '.join(video_ref_cols[:2])}")
    if meaningful_other_cols:
        reasons_parts.append(f"structured metadata column(s): {', '.join(meaningful_other_cols[:4])}")

    return {
        "is_multimodal": is_multimodal,
        "transcript_cols": transcript_cols,
        "speaker_cols": speaker_cols,
        "image_ref_cols": image_ref_cols,
        "video_ref_cols": video_ref_cols,
        "meaningful_other_cols": meaningful_other_cols,
        "technical_cols": technical_cols,
        "summary": "; ".join(reasons_parts),
    }


def _classify_url_audio_dataset(
    *,
    display_name: str,
    ext: str,
    file_size: int,
    columns: List[str],
    rows: List[Dict[str, Any]],
    fallback_supported: List[str],
) -> Optional[DatasetClassificationResult]:
    """Classify structured CSV/XLSX/JSON/JSONL datasets with audio URLs into AUDIO or MULTIMODAL."""
    url_info = detect_url_audio_columns(columns, rows)
    if not url_info:
        return None

    aud_col = url_info["column"]
    col_detect = detect_audio_columns(
        columns=columns,
        rows=rows,
        available_audio_paths=[],
        requested_audio_col=aud_col,
    )
    txt_col = col_detect.get("transcript_column")
    lbl_col = col_detect.get("label_column")
    mm_info = _analyze_audio_metadata_multimodality(columns, rows, aud_col)

    if mm_info["is_multimodal"]:
        detected_type = "multimodal"
        supported_ordered = [
            "multimodal",
            "audio",
            *[t for t in fallback_supported if t not in {"multimodal", "audio"}],
        ]
        reason = (
            f"Multimodal audio URL dataset detected: audio URL column '{aud_col}' "
            f"({url_info['http_count']} HTTP/HTTPS URL(s), {url_info['valid_syntax_count']} valid syntax) "
            f"paired with {mm_info['summary']}."
        )
    else:
        detected_type = "audio"
        supported_ordered = [
            "audio",
            "multimodal",
            *[t for t in fallback_supported if t not in {"audio", "multimodal"}],
        ]
        tech_note = (
            f" (ignoring technical column(s): {', '.join(mm_info['technical_cols'][:4])})"
            if mm_info["technical_cols"]
            else ""
        )
        reason = (
            f"Audio URL collection detected in column '{aud_col}' "
            f"({url_info['http_count']} HTTP/HTTPS URL(s), {url_info['unique_url_count']} unique){tech_note}."
        )

    valid_http_ratio = url_info["http_count"] / max(1, url_info["non_empty_count"])
    pattern_bonus = 0.06 if (url_info["explicit_audio_count"] > 0 or url_info["pattern_audio_count"] > 0) else 0.0
    confidence = round(min(0.96, max(0.76, 0.80 + 0.10 * valid_http_ratio + pattern_bonus)), 2)

    preview = [
        {k: (None if v is None else str(v)[:180]) for k, v in r.items()}
        for r in rows[:8]
    ]
    return DatasetClassificationResult(
        filename=display_name,
        file_type=ext,
        file_size=file_size,
        detected_type=detected_type,
        confidence=confidence,
        is_ambiguous=False,
        is_mixed=mm_info["is_multimodal"],
        classification_reason=reason,
        supported_types=supported_ordered,
        recommended_audio_column=aud_col,
        recommended_text_column=txt_col,
        recommended_label_column=lbl_col,
        recommended_image_column=mm_info["image_ref_cols"][0] if mm_info["image_ref_cols"] else None,
        available_columns=columns,
        signals={
            "is_url_dataset": True,
            "modality": "audio_url",
            "audio_url_column": aud_col,
            "audio_count": len(rows),
            "http_url_count": url_info["http_count"],
            "unique_url_count": url_info["unique_url_count"],
            "valid_url_syntax_count": url_info["valid_syntax_count"],
            "invalid_url_syntax_count": url_info["invalid_syntax_count"],
            "explicit_audio_url_count": url_info["explicit_audio_count"],
            "transcript_columns": mm_info["transcript_cols"],
            "speaker_columns": mm_info["speaker_cols"],
            "image_reference_columns": mm_info["image_ref_cols"],
            "video_reference_columns": mm_info["video_ref_cols"],
            "technical_columns": mm_info["technical_cols"],
            "metadata_columns": mm_info["meaningful_other_cols"],
            "formats": ["URL"],
        },
        sample_preview=preview,
    )


def _parse_metadata_sample_from_bytes(meta_bytes: bytes, ext: str) -> tuple[List[str], List[Dict[str, Any]]]:
    if ext == "csv":
        decoded, _, _, _ = decode_text_bytes(meta_bytes[:2097152])
        reader = csv.DictReader(io.StringIO(decoded, newline=""))
        cols = [str(c) for c in (reader.fieldnames or []) if c is not None]
        rows = [{c: row.get(c) for c in cols} for _, row in zip(range(200), reader)]
        return cols, rows
    if ext in {"xlsx", "xls"}:
        engine = "openpyxl" if ext == "xlsx" else "xlrd"
        df = pd.read_excel(io.BytesIO(meta_bytes), engine=engine, nrows=200)
        cols = [str(c) for c in df.columns]
        rows = df.where(pd.notna(df), None).to_dict(orient="records")
        return cols, rows
    if ext == "json":
        decoded, _, _, _ = decode_text_bytes(meta_bytes)
        parsed = json.loads(decoded)
        if isinstance(parsed, dict):
            for wrapper in ("records", "data", "items", "rows", "annotations", "images"):
                if isinstance(parsed.get(wrapper), list):
                    parsed = parsed[wrapper]
                    break
            else:
                parsed = [parsed]
        rows = [dict(item) for item in (parsed[:200] if isinstance(parsed, list) else []) if isinstance(item, dict)]
        cols = list(dict.fromkeys(k for r in rows for k in r.keys()))
        return cols, rows
    if ext == "jsonl":
        decoded, _, _, _ = decode_text_bytes(meta_bytes[:2097152])
        rows = []
        for line in decoded.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    rows.append(obj)
                    if len(rows) >= 200:
                        break
            except json.JSONDecodeError:
                continue
        cols = list(dict.fromkeys(k for r in rows for k in r.keys()))
        return cols, rows
    return [], []


def _probe_image_bytes(img_bytes: bytes) -> Dict[str, Any]:
    try:
        with Image.open(io.BytesIO(img_bytes)) as img:
            fmt = img.format
            w, h = img.size
            mode = img.mode
            img.verify()
        return {"readable": True, "format": fmt, "width": w, "height": h, "color_mode": mode}
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return {"readable": False, "error": str(exc)}


def _classify_conversational_dataset(
    *,
    display_name: str,
    ext: str,
    file_size: int,
    columns: List[str],
    rows: List[Dict[str, Any]],
    fallback_supported: List[str],
) -> Optional[DatasetClassificationResult]:
    """Detect conversational multi-turn datasets (CSV, XLSX, JSON, JSONL) using dialogue column/value cues."""
    if not columns or not rows:
        return None

    def _norm(c: str) -> str:
        return c.strip().lower().replace("-", "_").replace(" ", "_")

    norm_cols = [_norm(c) for c in columns]
    if any(nc in TABULAR_HINT_COLUMNS for nc in norm_cols):
        # Financial/tabular transaction sheets with price/amount/quantity should not be auto-tagged conversational
        if sum(1 for nc in norm_cols if nc in TABULAR_HINT_COLUMNS) >= 2:
            return None

    mapping = detect_conversation_columns(columns)
    conv_col = mapping["conversation_column"]
    turn_col = mapping["turn_column"]
    speaker_col = mapping["speaker_column"]
    msg_col = mapping["message_column"]
    ts_col = mapping["timestamp_column"]

    conv_hit = bool(conv_col and (_norm(conv_col) in CONVERSATION_ID_HINTS or "conv" in _norm(conv_col) or "session" in _norm(conv_col) or "chat" in _norm(conv_col)))
    turn_hit = bool(turn_col and (_norm(turn_col) in TURN_NUMBER_HINTS or "turn" in _norm(turn_col) or "seq" in _norm(turn_col)))
    speaker_hit = bool(speaker_col and (_norm(speaker_col) in SPEAKER_ROLE_HINTS or "speaker" in _norm(speaker_col) or "role" in _norm(speaker_col)))
    msg_hit = bool(msg_col and (_norm(msg_col) in MESSAGE_HINTS or any(h in _norm(msg_col) for h in ("message", "utterance", "content", "prompt", "response"))))
    ts_hit = bool(ts_col and (_norm(ts_col) in TIMESTAMP_HINTS or "time" in _norm(ts_col) or "date" in _norm(ts_col)))

    signal_score = sum(1 for flag in (conv_hit, turn_hit, speaker_hit) if flag)
    if not (msg_hit and signal_score >= 2):
        return None

    distinct_convs = {
        str(r.get(conv_col)).strip()
        for r in rows
        if conv_col and r.get(conv_col) not in (None, "")
    }
    distinct_speakers = {
        str(r.get(speaker_col)).strip().lower()
        for r in rows
        if speaker_col and r.get(speaker_col) not in (None, "")
    }
    confidence = round(
        min(0.98, 0.85 + 0.04 * signal_score + (0.02 if ts_hit else 0.0)),
        2,
    )
    supported = []
    for t in ["conversational", *fallback_supported]:
        if t not in supported:
            supported.append(t)

    reason_parts = [
        f"message column '{msg_col}'",
    ]
    if conv_col:
        reason_parts.append(f"conversation ID '{conv_col}' ({len(distinct_convs)} sampled conversation(s))")
    if turn_col:
        reason_parts.append(f"turn sequence '{turn_col}'")
    if speaker_col:
        reason_parts.append(f"speaker role '{speaker_col}' ({len(distinct_speakers)} sampled role(s))")
    if ts_col:
        reason_parts.append(f"timestamp '{ts_col}'")

    return DatasetClassificationResult(
        filename=display_name,
        file_type=ext,
        file_size=file_size,
        detected_type="conversational",
        confidence=confidence,
        is_ambiguous=False,
        is_mixed=False,
        classification_reason=(
            f"{ext.upper()} multi-turn conversational dataset detected with "
            + ", ".join(reason_parts)
            + "."
        ),
        supported_types=supported,
        recommended_text_column=msg_col,
        recommended_label_column=speaker_col,
        available_columns=columns,
        signals={
            "total_sampled_records": len(rows),
            "sampled_conversations": len(distinct_convs),
            "sampled_speakers": sorted(distinct_speakers)[:15],
            "conversation_schema": {
                "conversation_column": conv_col,
                "turn_column": turn_col,
                "speaker_column": speaker_col,
                "message_column": msg_col,
                "timestamp_column": ts_col,
            },
        },
        sample_preview=[
            {k: (None if v is None else str(v)[:180]) for k, v in r.items()}
            for r in rows[:8]
        ],
    )


def _classify_single_image(display_name: str, ext: str, content: bytes) -> DatasetClassificationResult:
    probe = _probe_image_bytes(content)
    if probe.get("readable"):
        return DatasetClassificationResult(
            filename=display_name,
            file_type=ext,
            file_size=len(content),
            detected_type="image",
            confidence=0.98,
            is_ambiguous=False,
            is_mixed=False,
            classification_reason=(
                f"Valid {probe.get('format') or ext.upper()} image file "
                f"({probe.get('width')}×{probe.get('height')}, mode {probe.get('color_mode')})."
            ),
            supported_types=["image"],
            signals={
                "image_count": 1,
                "readable_sampled": 1,
                "corrupted_sampled": 0,
                "formats": [probe.get("format")],
                "dimensions": f"{probe.get('width')}x{probe.get('height')}",
                "color_mode": probe.get("color_mode"),
            },
            sample_preview=[
                {
                    "filename": display_name,
                    "format": probe.get("format"),
                    "dimensions": f"{probe.get('width')}x{probe.get('height')}",
                    "color_mode": probe.get("color_mode"),
                    "status": "readable",
                }
            ],
        )

    return DatasetClassificationResult(
        filename=display_name,
        file_type=ext,
        file_size=len(content),
        detected_type="image",
        confidence=0.62,
        is_ambiguous=True,
        is_mixed=False,
        classification_reason=(
            f"Uploaded file has image extension '.{ext}' but failed image decoding ({probe.get('error')}). "
            "Confirm Image pipeline to inspect and flag corruption."
        ),
        supported_types=["image"],
        signals={
            "image_count": 1,
            "readable_sampled": 0,
            "corrupted_sampled": 1,
            "probe_error": probe.get("error"),
        },
        sample_preview=[
            {
                "filename": display_name,
                "format": ext.upper(),
                "dimensions": "N/A",
                "color_mode": "N/A",
                "status": "corrupted_or_unreadable",
            }
        ],
    )


def _classify_single_audio(display_name: str, ext: str, content: bytes) -> DatasetClassificationResult:
    head = content[:512]
    sig_ok, sig_fmt, sig_err = validate_audio_magic_bytes(head, ext)
    canonical_ext = "AIFF" if ext == "aif" else ext.upper()

    if sig_ok and sig_fmt:
        mismatch = sig_fmt != canonical_ext
        conf = 0.86 if mismatch else 0.98
        mismatch_note = (
            f" Note: file extension is '.{ext}', but container signature indicates {sig_fmt}."
            if mismatch
            else ""
        )
        return DatasetClassificationResult(
            filename=display_name,
            file_type=ext,
            file_size=len(content),
            detected_type="audio",
            confidence=conf,
            is_ambiguous=False,
            is_mixed=False,
            classification_reason=(
                f"Valid {sig_fmt} audio file detected from container signature "
                f"({len(content):,} bytes).{mismatch_note}"
            ),
            supported_types=["audio"],
            signals={
                "audio_count": 1,
                "readable_sampled": 1,
                "corrupted_sampled": 0,
                "formats": [sig_fmt],
                "declared_extension": canonical_ext,
                "signature_verified": True,
                "format_mismatch": mismatch,
            },
            sample_preview=[
                {
                    "filename": display_name,
                    "format": sig_fmt,
                    "declared_extension": canonical_ext,
                    "size_bytes": str(len(content)),
                    "status": "format_mismatch" if mismatch else "valid_signature",
                }
            ],
        )

    return DatasetClassificationResult(
        filename=display_name,
        file_type=ext,
        file_size=len(content),
        detected_type="audio",
        confidence=0.60,
        is_ambiguous=True,
        is_mixed=False,
        classification_reason=(
            f"Uploaded file has audio extension '.{ext}' but failed audio signature validation "
            f"({sig_err}). Confirm Audio pipeline to inspect and flag corruption."
        ),
        supported_types=["audio"],
        signals={
            "audio_count": 1,
            "readable_sampled": 0,
            "corrupted_sampled": 1,
            "declared_extension": canonical_ext,
            "signature_verified": False,
            "probe_error": sig_err,
        },
        sample_preview=[
            {
                "filename": display_name,
                "format": canonical_ext,
                "size_bytes": str(len(content)),
                "status": "corrupted_or_unreadable",
            }
        ],
    )


def _classify_audio_zip(
    *,
    display_name: str,
    ext: str,
    content: bytes,
    audio_entries: List[str],
    image_entries: List[str],
    video_entries: List[str],
    metadata_entries: List[str],
    other_entries: List[str],
) -> DatasetClassificationResult:
    """Safely classify ZIP archives containing audio files without extracting archive members."""
    sampled_audio = audio_entries[:30]
    readable_count = 0
    corrupted_count = 0
    formats_seen: set[str] = set()
    sample_audio_rows: List[Dict[str, Any]] = []

    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        for rel in sampled_audio:
            decl_ext = Path(rel).suffix.lower().lstrip(".")
            try:
                with zf.open(rel, "r") as fh:
                    head = fh.read(512)
                sig_ok, sig_fmt, _ = validate_audio_magic_bytes(head, decl_ext)
            except Exception:
                sig_ok, sig_fmt = False, None

            if sig_ok and sig_fmt:
                readable_count += 1
                formats_seen.add(sig_fmt)
                if len(sample_audio_rows) < 8:
                    sample_audio_rows.append(
                        {
                            "path": rel,
                            "format": sig_fmt,
                            "declared_extension": decl_ext.upper(),
                            "status": "valid_signature",
                        }
                    )
            else:
                corrupted_count += 1
                if len(sample_audio_rows) < 8:
                    sample_audio_rows.append(
                        {
                            "path": rel,
                            "format": decl_ext.upper(),
                            "declared_extension": decl_ext.upper(),
                            "status": "invalid_signature",
                        }
                    )

    nested_folders = sorted({posixpath.dirname(p) for p in audio_entries if "/" in p})
    folder_note = f" across {len(nested_folders)} folder(s)" if nested_folders else ""

    # Audio + Images or Audio + Video -> Multimodal
    if image_entries or video_entries:
        modalities: List[str] = [f"{len(audio_entries)} audio file(s)"]
        supported = ["multimodal", "audio"]
        if image_entries:
            modalities.append(f"{len(image_entries)} image file(s)")
            supported.append("image")
        if video_entries:
            modalities.append(f"{len(video_entries)} video file(s)")
        return DatasetClassificationResult(
            filename=display_name,
            file_type=ext,
            file_size=len(content),
            detected_type="multimodal",
            confidence=0.95,
            is_ambiguous=False,
            is_mixed=True,
            classification_reason=(
                f"Multimodal dataset detected: archive contains {', '.join(modalities)}{folder_note}."
            ),
            supported_types=supported,
            signals={
                "audio_count": len(audio_entries),
                "image_count": len(image_entries),
                "video_count": len(video_entries),
                "readable_sampled": readable_count,
                "corrupted_sampled": corrupted_count,
                "nested_folders": nested_folders[:15],
                "formats": sorted(formats_seen),
                "other_files_count": len(other_entries),
            },
            sample_preview=sample_audio_rows,
        )

    # Pure Audio ZIP (including nested folders) without metadata
    if not metadata_entries:
        non_audio_ratio = len(other_entries) / max(1, len(audio_entries) + len(other_entries))
        corrupt_ratio = corrupted_count / max(1, len(sampled_audio))
        if non_audio_ratio > 0.35 or (readable_count == 0 and len(sampled_audio) > 0):
            return DatasetClassificationResult(
                filename=display_name,
                file_type=ext,
                file_size=len(content),
                detected_type="audio",
                confidence=0.62,
                is_ambiguous=True,
                is_mixed=bool(other_entries),
                classification_reason=(
                    f"Archive contains {len(audio_entries)} audio file(s) ({corrupted_count} invalid signature(s) in sample) "
                    f"and {len(other_entries)} non-audio file(s). Please confirm Audio pipeline."
                ),
                supported_types=["audio"],
                signals={
                    "audio_count": len(audio_entries),
                    "readable_sampled": readable_count,
                    "corrupted_sampled": corrupted_count,
                    "nested_folders": nested_folders[:15],
                    "formats": sorted(formats_seen),
                    "other_files_count": len(other_entries),
                },
                sample_preview=sample_audio_rows,
            )

        conf = round(max(0.82, 0.97 - 0.12 * corrupt_ratio - 0.08 * non_audio_ratio), 2)
        return DatasetClassificationResult(
            filename=display_name,
            file_type=ext,
            file_size=len(content),
            detected_type="audio",
            confidence=conf,
            is_ambiguous=False,
            is_mixed=False,
            classification_reason=(
                f"Audio dataset containing {len(audio_entries)} audio file(s){folder_note} "
                f"({', '.join(sorted(formats_seen)) or 'detected audio formats'})."
            ),
            supported_types=["audio"],
            signals={
                "audio_count": len(audio_entries),
                "readable_sampled": readable_count,
                "corrupted_sampled": corrupted_count,
                "nested_folders": nested_folders[:15],
                "formats": sorted(formats_seen),
                "other_files_count": len(other_entries),
            },
            sample_preview=sample_audio_rows,
        )

    # Audio + Metadata (CSV/XLSX/JSON/JSONL) -> inspect whether metadata is technical-only or multimodal
    priority = {"csv": 0, "xlsx": 1, "xls": 2, "json": 3, "jsonl": 4}
    sorted_meta = sorted(
        metadata_entries,
        key=lambda p: (priority.get(Path(p).suffix.lower().lstrip("."), 9), p),
    )
    primary_meta = sorted_meta[0]
    meta_ext = Path(primary_meta).suffix.lower().lstrip(".")
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        meta_bytes = zf.read(primary_meta)
    cols, rows = _parse_metadata_sample_from_bytes(meta_bytes, meta_ext)
    col_detect = detect_audio_columns(
        columns=cols,
        rows=rows,
        available_audio_paths=audio_entries,
    )
    matched_count = int(col_detect.get("sample_matched_audio", 0))
    missing_count = int(col_detect.get("missing_audio_count", 0))
    missing_refs = list(col_detect.get("missing_audio_refs") or [])
    full_meta_sampled = len(rows) < 200
    unmatched_files = list(col_detect.get("unmatched_audio_files") or []) if full_meta_sampled else []
    unmatched_count = int(col_detect.get("unmatched_audio_count", 0)) if full_meta_sampled else 0
    aud_col = col_detect.get("audio_column")
    txt_col = col_detect.get("transcript_column")
    lbl_col = col_detect.get("label_column")
    mm_info = _analyze_audio_metadata_multimodality(cols, rows, aud_col)

    alignment_notes: List[str] = []
    if missing_count > 0:
        sample_miss = ", ".join(missing_refs[:5])
        more_miss = f" (+{missing_count - 5} more)" if missing_count > 5 else ""
        alignment_notes.append(f"{missing_count} referenced audio file(s) missing: {sample_miss}{more_miss}")
    if unmatched_count > 0:
        sample_unm = ", ".join(unmatched_files[:5])
        more_unm = f" (+{unmatched_count - 5} more)" if unmatched_count > 5 else ""
        alignment_notes.append(f"{unmatched_count} uploaded audio file(s) unmatched in metadata: {sample_unm}{more_unm}")
    alignment_note = f" Validation warning: {'; '.join(alignment_notes)}." if alignment_notes else ""

    preview_rows = [
        {k: (None if v is None else str(v)[:140]) for k, v in r.items()}
        for r in rows[:8]
    ]

    if aud_col and matched_count > 0:
        match_ratio = matched_count / max(1, min(len(rows), 200))
        conf = round(min(0.97, 0.84 + 0.13 * match_ratio), 2)
        if mm_info["is_multimodal"]:
            return DatasetClassificationResult(
                filename=display_name,
                file_type=ext,
                file_size=len(content),
                detected_type="multimodal",
                confidence=conf,
                is_ambiguous=False,
                is_mixed=True,
                classification_reason=(
                    f"Multimodal audio dataset detected: {len(audio_entries)} audio file(s){folder_note} paired with "
                    f"'{primary_meta}' ({matched_count}/{min(len(rows), 200)} sampled rows matched via '{aud_col}') "
                    f"and {mm_info['summary']}.{alignment_note}"
                ),
                supported_types=["multimodal", "audio"],
                recommended_audio_column=aud_col,
                recommended_text_column=txt_col,
                recommended_label_column=lbl_col,
                recommended_image_column=mm_info["image_ref_cols"][0] if mm_info["image_ref_cols"] else None,
                available_columns=cols,
                signals={
                    "audio_count": len(audio_entries),
                    "readable_sampled": readable_count,
                    "corrupted_sampled": corrupted_count,
                    "metadata_file": primary_meta,
                    "metadata_rows_sampled": len(rows),
                    "sample_matched_audio": matched_count,
                    "matched_audio_count": matched_count,
                    "missing_audio_count": missing_count,
                    "missing_audio_files": missing_refs,
                    "unmatched_audio_count": unmatched_count,
                    "unmatched_audio_files": unmatched_files,
                    "transcript_columns": mm_info["transcript_cols"],
                    "speaker_columns": mm_info["speaker_cols"],
                    "technical_columns": mm_info["technical_cols"],
                    "formats": sorted(formats_seen),
                    "nested_folders": nested_folders[:15],
                },
                sample_preview=preview_rows or sample_audio_rows,
            )

        tech_note = (
            f" Technical column(s) ignored for multimodality: {', '.join(mm_info['technical_cols'][:4])}."
            if mm_info["technical_cols"]
            else ""
        )
        return DatasetClassificationResult(
            filename=display_name,
            file_type=ext,
            file_size=len(content),
            detected_type="audio",
            confidence=conf,
            is_ambiguous=False,
            is_mixed=False,
            classification_reason=(
                f"Audio dataset detected: {len(audio_entries)} audio file(s){folder_note} indexed by "
                f"'{primary_meta}' ({matched_count}/{min(len(rows), 200)} sampled rows matched via '{aud_col}') "
                f"with technical references only.{tech_note}{alignment_note}"
            ),
            supported_types=["audio", "multimodal"],
            recommended_audio_column=aud_col,
            available_columns=cols,
            signals={
                "audio_count": len(audio_entries),
                "readable_sampled": readable_count,
                "corrupted_sampled": corrupted_count,
                "metadata_file": primary_meta,
                "metadata_rows_sampled": len(rows),
                "sample_matched_audio": matched_count,
                "matched_audio_count": matched_count,
                "missing_audio_count": missing_count,
                "missing_audio_files": missing_refs,
                "unmatched_audio_count": unmatched_count,
                "unmatched_audio_files": unmatched_files,
                "technical_columns": mm_info["technical_cols"],
                "formats": sorted(formats_seen),
                "nested_folders": nested_folders[:15],
            },
            sample_preview=preview_rows or sample_audio_rows,
        )

    if aud_col:
        return DatasetClassificationResult(
            filename=display_name,
            file_type=ext,
            file_size=len(content),
            detected_type="ambiguous",
            confidence=None,
            is_ambiguous=True,
            is_mixed=True,
            classification_reason=(
                f"Archive contains {len(audio_entries)} audio file(s) and '{primary_meta}', "
                f"but sampled rows in '{aud_col}' did not directly match audio paths.{alignment_note} "
                "Confirm Multimodal or Audio-only manually."
            ),
            supported_types=["multimodal", "audio"],
            recommended_audio_column=aud_col,
            recommended_text_column=txt_col,
            recommended_label_column=lbl_col,
            available_columns=cols,
            signals={
                "audio_count": len(audio_entries),
                "metadata_file": primary_meta,
                "metadata_rows_sampled": len(rows),
                "sample_matched_audio": matched_count,
                "matched_audio_count": matched_count,
                "missing_audio_count": missing_count,
                "missing_audio_files": missing_refs,
                "unmatched_audio_count": unmatched_count,
                "unmatched_audio_files": unmatched_files,
                "formats": sorted(formats_seen),
            },
            sample_preview=preview_rows or sample_audio_rows,
        )

    return DatasetClassificationResult(
        filename=display_name,
        file_type=ext,
        file_size=len(content),
        detected_type="ambiguous",
        confidence=None,
        is_ambiguous=True,
        is_mixed=True,
        classification_reason=(
            f"Archive contains both {len(audio_entries)} audio file(s) and metadata '{primary_meta}' without an obvious "
            f"audio reference column ({unmatched_count} audio file(s) unreferenced). Please select Multimodal or Audio-only manually."
        ),
        supported_types=["multimodal", "audio"],
        recommended_audio_column=cols[0] if cols else None,
        recommended_text_column=txt_col,
        recommended_label_column=lbl_col,
        available_columns=cols,
        signals={
            "audio_count": len(audio_entries),
            "metadata_file": primary_meta,
            "metadata_rows_sampled": len(rows),
            "sample_matched_audio": 0,
            "matched_audio_count": 0,
            "missing_audio_count": missing_count,
            "missing_audio_files": missing_refs,
            "unmatched_audio_count": unmatched_count,
            "unmatched_audio_files": unmatched_files,
            "formats": sorted(formats_seen),
        },
        sample_preview=preview_rows or sample_audio_rows,
    )


def _classify_zip_or_bundle(display_name: str, ext: str, content: bytes) -> DatasetClassificationResult:
    manifest = inspect_zip_manifest(content)
    image_entries: List[str] = manifest["image_entries"]
    metadata_entries: List[str] = manifest["metadata_entries"]
    raw_other_entries: List[str] = manifest["other_entries"]

    audio_entries: List[str] = []
    video_entries: List[str] = []
    other_entries: List[str] = []
    for entry in raw_other_entries:
        entry_ext = Path(entry).suffix.lower().lstrip(".")
        if entry_ext in SUPPORTED_AUDIO_EXTENSIONS:
            audio_entries.append(entry)
        elif entry_ext in VIDEO_EXTENSIONS:
            video_entries.append(entry)
        else:
            other_entries.append(entry)

    # Peek magic signatures for a small cap of unknown entries when no explicit audio/image/metadata found
    if not audio_entries and not image_entries and not metadata_entries and other_entries:
        detected_by_sig: List[str] = []
        still_other: List[str] = []
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            for idx, entry in enumerate(other_entries):
                if idx < 10:
                    try:
                        with zf.open(entry, "r") as fh:
                            head = fh.read(64)
                        if detect_audio_signature(head):
                            detected_by_sig.append(entry)
                            continue
                    except Exception:
                        pass
                still_other.append(entry)
        if detected_by_sig:
            audio_entries = detected_by_sig
            other_entries = still_other

    if audio_entries:
        return _classify_audio_zip(
            display_name=display_name,
            ext=ext,
            content=content,
            audio_entries=audio_entries,
            image_entries=image_entries,
            video_entries=video_entries,
            metadata_entries=metadata_entries,
            other_entries=other_entries,
        )

    if not image_entries and not metadata_entries:
        raise DatasetValidationError(
            "Archive contains no supported audio (WAV/MP3/FLAC/OGG/M4A/AAC/WMA/AIFF/OPUS), "
            "image (JPG/PNG/WebP/BMP/TIFF/GIF), or structured/text dataset files."
        )

    # Archive with metadata only (no image files) -> classify inner metadata file directly
    if not image_entries and metadata_entries:
        if len(metadata_entries) == 1:
            inner_name = metadata_entries[0]
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                inner_bytes = zf.read(inner_name)
            inner_res = classify_dataset_bytes(posixpath.basename(inner_name), inner_bytes)
            inner_res.filename = display_name
            inner_res.file_size = len(content)
            inner_res.signals["archive_inner_file"] = inner_name
            inner_res.classification_reason = (
                f"Archive contains structured/text file '{inner_name}' without image assets. "
                + inner_res.classification_reason
            )
            return inner_res
        return DatasetClassificationResult(
            filename=display_name,
            file_type=ext,
            file_size=len(content),
            detected_type="ambiguous",
            confidence=None,
            is_ambiguous=True,
            is_mixed=True,
            classification_reason=(
                f"Archive contains {len(metadata_entries)} structured/text files and no image files. "
                "Please upload a single dataset or confirm the intended pipeline."
            ),
            supported_types=["tabular", "text"],
            signals={"metadata_entries": metadata_entries[:20], "image_count": 0},
        )

    # Probe up to 30 image entries inside the archive
    sampled_images = image_entries[:30]
    readable_count = 0
    corrupted_count = 0
    formats_seen: set[str] = set()
    sample_image_rows: List[Dict[str, Any]] = []
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        for rel in sampled_images:
            try:
                raw_img = zf.read(rel)
                probe = _probe_image_bytes(raw_img)
            except Exception as exc:
                probe = {"readable": False, "error": str(exc)}
            if probe.get("readable"):
                readable_count += 1
                if probe.get("format"):
                    formats_seen.add(str(probe["format"]))
                if len(sample_image_rows) < 8:
                    sample_image_rows.append(
                        {
                            "path": rel,
                            "format": probe.get("format"),
                            "dimensions": f"{probe.get('width')}x{probe.get('height')}",
                            "color_mode": probe.get("color_mode"),
                            "status": "readable",
                        }
                    )
            else:
                corrupted_count += 1
                if len(sample_image_rows) < 8:
                    sample_image_rows.append(
                        {
                            "path": rel,
                            "format": Path(rel).suffix.lstrip(".").upper(),
                            "dimensions": "N/A",
                            "color_mode": "N/A",
                            "status": "corrupted",
                        }
                    )

    nested_folders = sorted({posixpath.dirname(p) for p in image_entries if "/" in p})

    # Pure Image dataset (folder/ZIP of images without CSV/JSON metadata)
    if image_entries and not metadata_entries:
        non_img_ratio = len(other_entries) / max(1, len(image_entries) + len(other_entries))
        corrupt_ratio = corrupted_count / max(1, len(sampled_images))
        if non_img_ratio > 0.35 or (readable_count == 0 and len(sampled_images) > 0):
            return DatasetClassificationResult(
                filename=display_name,
                file_type=ext,
                file_size=len(content),
                detected_type="image",
                confidence=0.64,
                is_ambiguous=True,
                is_mixed=bool(other_entries),
                classification_reason=(
                    f"Archive contains {len(image_entries)} image file(s) ({corrupted_count} corrupted in sample) "
                    f"and {len(other_entries)} non-image file(s). Please confirm Image pipeline."
                ),
                supported_types=["image"],
                signals={
                    "image_count": len(image_entries),
                    "readable_sampled": readable_count,
                    "corrupted_sampled": corrupted_count,
                    "nested_folders": nested_folders[:15],
                    "formats": sorted(formats_seen),
                    "other_files_count": len(other_entries),
                },
                sample_preview=sample_image_rows,
            )

        conf = round(max(0.82, 0.97 - 0.12 * corrupt_ratio - 0.08 * non_img_ratio), 2)
        folder_note = f" across {len(nested_folders)} folder(s)" if nested_folders else ""
        return DatasetClassificationResult(
            filename=display_name,
            file_type=ext,
            file_size=len(content),
            detected_type="image",
            confidence=conf,
            is_ambiguous=False,
            is_mixed=False,
            classification_reason=(
                f"Image dataset containing {len(image_entries)} image file(s){folder_note} "
                f"({', '.join(sorted(formats_seen)) or 'detected formats'})."
            ),
            supported_types=["image"],
            signals={
                "image_count": len(image_entries),
                "readable_sampled": readable_count,
                "corrupted_sampled": corrupted_count,
                "nested_folders": nested_folders[:15],
                "formats": sorted(formats_seen),
                "other_files_count": len(other_entries),
            },
            sample_preview=sample_image_rows,
        )

    # Images + Metadata (CSV/XLSX/JSON/JSONL) -> inspect whether metadata pairs with images -> Multimodal
    priority = {"csv": 0, "xlsx": 1, "xls": 2, "json": 3, "jsonl": 4}
    sorted_meta = sorted(
        metadata_entries,
        key=lambda p: (priority.get(Path(p).suffix.lower().lstrip("."), 9), p),
    )
    primary_meta = sorted_meta[0]
    meta_ext = Path(primary_meta).suffix.lower().lstrip(".")
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        meta_bytes = zf.read(primary_meta)
    cols, rows = _parse_metadata_sample_from_bytes(meta_bytes, meta_ext)
    col_detect = detect_multimodal_columns(
        columns=cols,
        rows=rows,
        available_image_paths=image_entries,
    )
    matched_count = int(col_detect.get("sample_matched_images", 0))
    img_col = col_detect.get("image_column")
    txt_col = col_detect.get("text_column")
    lbl_col = col_detect.get("label_column")

    preview_rows = [
        {k: (None if v is None else str(v)[:140]) for k, v in r.items()}
        for r in rows[:8]
    ]

    if img_col and (matched_count > 0 or len(rows) > 0):
        match_ratio = matched_count / max(1, min(len(rows), 200))
        if matched_count > 0:
            conf = round(min(0.97, 0.84 + 0.13 * match_ratio), 2)
            return DatasetClassificationResult(
                filename=display_name,
                file_type=ext,
                file_size=len(content),
                detected_type="multimodal",
                confidence=conf,
                is_ambiguous=False,
                is_mixed=True,
                classification_reason=(
                    f"Multimodal dataset detected: {len(image_entries)} image file(s) paired with "
                    f"'{primary_meta}' ({len(cols)} column(s), image column '{img_col}', "
                    f"{matched_count}/{min(len(rows), 200)} sampled rows matched to images)."
                ),
                supported_types=["multimodal", "image"],
                recommended_image_column=img_col,
                recommended_text_column=txt_col,
                recommended_label_column=lbl_col,
                available_columns=cols,
                signals={
                    "image_count": len(image_entries),
                    "metadata_file": primary_meta,
                    "metadata_rows_sampled": len(rows),
                    "sample_matched_images": matched_count,
                    "formats": sorted(formats_seen),
                    "nested_folders": nested_folders[:15],
                },
                sample_preview=preview_rows or sample_image_rows,
            )

        # Metadata has an image column candidate but 0 sampled matches -> ask user to confirm
        return DatasetClassificationResult(
            filename=display_name,
            file_type=ext,
            file_size=len(content),
            detected_type="ambiguous",
            confidence=None,
            is_ambiguous=True,
            is_mixed=True,
            classification_reason=(
                f"Archive contains {len(image_entries)} image(s) and '{primary_meta}', "
                f"but sampled rows in '{img_col}' did not directly match image paths. "
                "Confirm Multimodal (to flag missing/broken paths) or Image-only."
            ),
            supported_types=["multimodal", "image"],
            recommended_image_column=img_col,
            recommended_text_column=txt_col,
            recommended_label_column=lbl_col,
            available_columns=cols,
            signals={
                "image_count": len(image_entries),
                "metadata_file": primary_meta,
                "metadata_rows_sampled": len(rows),
                "sample_matched_images": matched_count,
                "formats": sorted(formats_seen),
            },
            sample_preview=preview_rows or sample_image_rows,
        )

    return DatasetClassificationResult(
        filename=display_name,
        file_type=ext,
        file_size=len(content),
        detected_type="ambiguous",
        confidence=None,
        is_ambiguous=True,
        is_mixed=True,
        classification_reason=(
            f"Archive contains both {len(image_entries)} image(s) and metadata '{primary_meta}' without an obvious "
            "image reference column. Please select Multimodal (and pick the image column) or Image-only."
        ),
        supported_types=["multimodal", "image"],
        recommended_image_column=cols[0] if cols else None,
        recommended_text_column=txt_col,
        recommended_label_column=lbl_col,
        available_columns=cols,
        signals={
            "image_count": len(image_entries),
            "metadata_file": primary_meta,
            "metadata_rows_sampled": len(rows),
            "sample_matched_images": 0,
            "formats": sorted(formats_seen),
        },
        sample_preview=preview_rows or sample_image_rows,
    )


def classify_dataset_bytes(
    raw_filename: Optional[str],
    content: bytes,
    explicit_delimiter: Optional[str] = None,
) -> DatasetClassificationResult:
    """Validate and intelligently classify an uploaded dataset from bytes without modifying bytes."""
    total_t0 = time.perf_counter()
    display_name, ext = _validate_unified_bytes(raw_filename, content)

    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        return _classify_single_image(display_name, ext, content)

    if ext in SUPPORTED_AUDIO_EXTENSIONS:
        return _classify_single_audio(display_name, ext, content)

    if ext in {"zip", "bundle"}:
        return _classify_zip_or_bundle(display_name, ext, content)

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
                supported_types=["text", "conversational"] if len(prep.available_columns) >= 2 else ["text"],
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
        if ext in {"json", "jsonl"}:
            # Handle nested conversation payloads as well as flat rows
            try:
                conv_prep = preprocess_conversation_bytes(raw_bytes=sample_payload, file_type=ext)
                conv_cols = conv_prep.available_columns
                conv_rows = [r.raw_record for r in conv_prep.records[:200]]
                conv_cls = _classify_conversational_dataset(
                    display_name=display_name,
                    ext=ext,
                    file_size=len(content),
                    columns=conv_cols,
                    rows=conv_rows,
                    fallback_supported=["text"],
                )
                if conv_cls is not None:
                    return conv_cls
            except Exception:
                pass
        prep = preprocess_text_bytes(raw_bytes=sample_payload, file_type=ext)
        sample_dicts = [rec.raw_record for rec in prep.records[:200] if rec.raw_record]
        audio_url_cls = _classify_url_audio_dataset(
            display_name=display_name,
            ext=ext,
            file_size=len(content),
            columns=prep.available_columns,
            rows=sample_dicts,
            fallback_supported=["text"],
        )
        if audio_url_cls is not None:
            return audio_url_cls
        url_cls = _classify_url_image_dataset(
            display_name=display_name,
            ext=ext,
            file_size=len(content),
            columns=prep.available_columns,
            rows=sample_dicts,
            fallback_supported=["text"],
        )
        if url_cls is not None:
            return url_cls

        conv_cls = _classify_conversational_dataset(
            display_name=display_name,
            ext=ext,
            file_size=len(content),
            columns=prep.available_columns,
            rows=sample_dicts,
            fallback_supported=["text"],
        )
        if conv_cls is not None:
            return conv_cls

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
                supported_types=["text", "conversational"] if len(prep.available_columns) >= 2 else ["text"],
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
            supported_types=["text", "conversational"] if len(prep.available_columns) >= 2 else ["text"],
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
        audio_url_cls = _classify_url_audio_dataset(
            display_name=display_name,
            ext=ext,
            file_size=len(content),
            columns=cols,
            rows=rows,
            fallback_supported=["tabular"],
        )
        if audio_url_cls is not None:
            return audio_url_cls
        url_cls = _classify_url_image_dataset(
            display_name=display_name,
            ext=ext,
            file_size=len(content),
            columns=cols,
            rows=rows,
            fallback_supported=["tabular"],
        )
        if url_cls is not None:
            return url_cls
        if ext == "xlsx":
            conv_cls = _classify_conversational_dataset(
                display_name=display_name,
                ext=ext,
                file_size=len(content),
                columns=cols,
                rows=rows,
                fallback_supported=["tabular"],
            )
            if conv_cls is not None:
                return conv_cls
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
            supported_types=["tabular", "conversational"] if (ext == "xlsx" and len(cols) >= 2) else ["tabular"],
            recommended_text_column=verdict["recommended_text_column"],
            recommended_label_column=verdict["recommended_label_column"],
            available_columns=cols,
            signals=verdict["signals"],
            sample_preview=[
                {k: (None if v is None else str(v)[:180]) for k, v in r.items()}
                for r in rows[:8]
            ],
        )

    # CSV: detect delimiter across multiple sample rows & inspect headers + values (Tabular & Text)
    encoding, delim_det = inspect_csv_structure(content, explicit_delimiter=explicit_delimiter)
    eff_delim = delim_det.delimiter
    delim_signals: Dict[str, Any] = {
        "csv_delimiter": eff_delim,
        "csv_delimiter_label": delim_det.delimiter_label,
        "delimiter_ambiguous": bool(delim_det.is_ambiguous),
        "delimiter_source": delim_det.source,
        "delimiter_reason": delim_det.reason,
        "delimiter_candidates": list(delim_det.candidates or []),
    }
    try:
        df = pd.read_csv(
            io.BytesIO(content),
            encoding=encoding,
            sep=eff_delim,
            quotechar='"',
            doublequote=True,
            nrows=200,
            on_bad_lines="error",
        )
        cols = [str(c) for c in df.columns]
        rows = df.where(pd.notna(df), None).to_dict(orient="records")
    except Exception:
        decoded = content[:1048576].decode(encoding, errors="replace")
        reader = csv.DictReader(
            io.StringIO(decoded, newline=""),
            delimiter=eff_delim,
            quotechar='"',
            doublequote=True,
        )
        cols = [c for c in (reader.fieldnames or []) if c]
        rows = [row for _, row in zip(range(200), reader)]

    def _with_delim_signals(res_obj: DatasetClassificationResult) -> DatasetClassificationResult:
        merged_sigs = {**(res_obj.signals or {}), **delim_signals}
        res_obj.signals = merged_sigs
        if delim_det.is_ambiguous and not explicit_delimiter:
            res_obj.classification_reason = (
                f"{delim_det.reason} ({res_obj.classification_reason})"
            )
        return res_obj

    audio_url_cls = _classify_url_audio_dataset(
        display_name=display_name,
        ext="csv",
        file_size=len(content),
        columns=cols,
        rows=rows,
        fallback_supported=["tabular", "text"],
    )
    if audio_url_cls is not None:
        logger.info(
            "classify_dataset_bytes Audio URL dataset: filename=%s ext=csv detected_type=%s col=%s",
            display_name,
            audio_url_cls.detected_type,
            audio_url_cls.recommended_audio_column,
        )
        return _with_delim_signals(audio_url_cls)

    url_cls = _classify_url_image_dataset(
        display_name=display_name,
        ext="csv",
        file_size=len(content),
        columns=cols,
        rows=rows,
        fallback_supported=["tabular", "text"],
    )
    if url_cls is not None:
        logger.info(
            "classify_dataset_bytes URL dataset: filename=%s ext=csv detected_type=%s col=%s",
            display_name,
            url_cls.detected_type,
            url_cls.recommended_image_column,
        )
        return _with_delim_signals(url_cls)

    conv_cls = _classify_conversational_dataset(
        display_name=display_name,
        ext="csv",
        file_size=len(content),
        columns=cols,
        rows=rows,
        fallback_supported=["tabular", "text"],
    )
    if conv_cls is not None:
        logger.info(
            "classify_dataset_bytes Conversational dataset: filename=%s ext=csv msg_col=%s",
            display_name,
            conv_cls.recommended_text_column,
        )
        return _with_delim_signals(conv_cls)

    verdict = _classify_dataframe_columns(cols, rows, file_type="csv")
    logger.info(
        "classify_dataset_bytes completed: filename=%s ext=%s size=%d detected_type=%s elapsed_ms=%.1f",
        display_name,
        ext,
        len(content),
        verdict["detected_type"],
        (time.perf_counter() - total_t0) * 1000.0,
    )
    return _with_delim_signals(
        DatasetClassificationResult(
            filename=display_name,
            file_type="csv",
            file_size=len(content),
            detected_type=verdict["detected_type"],
            confidence=verdict["confidence"],
            is_ambiguous=verdict["is_ambiguous"],
            is_mixed=verdict["is_mixed"],
            classification_reason=verdict["classification_reason"],
            supported_types=["tabular", "text", "conversational"] if len(cols) >= 2 else ["tabular", "text"],
            recommended_text_column=verdict["recommended_text_column"],
            recommended_label_column=verdict["recommended_label_column"],
            available_columns=cols,
            signals=verdict["signals"],
            sample_preview=[
                {k: (None if v is None else str(v)[:180]) for k, v in r.items()}
                for r in rows[:8]
            ],
        )
    )
