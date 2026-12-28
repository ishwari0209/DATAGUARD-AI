import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import HTTPException, status
from openpyxl import load_workbook

ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls"}
UNNAMED_PATTERN = re.compile(r"^Unnamed:\s*\d+$", re.IGNORECASE)
SUPPORTED_CSV_DELIMITERS: Tuple[str, ...] = (",", ";", "\t", "|")
DELIMITER_LABELS: Dict[str, str] = {
    ",": "Comma (,)",
    ";": "Semicolon (;)",
    "\t": "Tab (\\t)",
    "|": "Pipe (|)",
}
_DELIMITER_ALIASES: Dict[str, str] = {
    ",": ",",
    "comma": ",",
    ";": ";",
    "semicolon": ";",
    "\t": "\t",
    "\\t": "\t",
    "tab": "\t",
    "|": "|",
    "pipe": "|",
}


@dataclass
class CsvDelimiterDetection:
    """Result of multi-row structural CSV delimiter detection."""

    delimiter: str
    delimiter_label: str
    is_ambiguous: bool = False
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    reason: str = ""
    source: str = "auto"  # 'auto' | 'manual' | 'default_single_column'


def normalize_csv_delimiter(raw_delimiter: Optional[str]) -> Optional[str]:
    """Normalize explicit delimiter inputs (literal chars or friendly names); raise on unsupported values."""
    if raw_delimiter is None:
        return None
    s = str(raw_delimiter)
    if s == "\t":
        return "\t"
    trimmed = s.strip().lower()
    if not trimmed:
        return None
    resolved = _DELIMITER_ALIASES.get(s) or _DELIMITER_ALIASES.get(trimmed)
    if resolved is None:
        raise DatasetValidationError(
            "Unsupported CSV delimiter. Allowed delimiters: comma (,), semicolon (;), tab (\\t), or pipe (|)."
        )
    return resolved


def format_delimiter_label(delimiter: Optional[str]) -> Optional[str]:
    if not delimiter:
        return None
    return DELIMITER_LABELS.get(delimiter, repr(delimiter))

# Common binary magic headers to reject when disguised as CSV
BINARY_SIGNATURES = (
    b"PK\x03\x04",
    b"PK\x05\x06",
    b"%PDF-",
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"MZ",
    b"\x7fELF",
    b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",  # Legacy .xls / OLE2 binary
)


class DatasetValidationError(HTTPException):
    """HTTP 400/422 validation error with clear user-facing message."""

    def __init__(self, detail: str, status_code: int = status.HTTP_400_BAD_REQUEST):
        super().__init__(status_code=status_code, detail=detail)


def sanitize_display_filename(raw_filename: Optional[str]) -> str:
    """Sanitize uploaded filename for safe display without path components."""
    if not raw_filename:
        raise DatasetValidationError("Filename is required.")
    # Strip any directory traversal or OS separators
    name = raw_filename.replace("\\", "/").split("/")[-1]
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    if not name or name in {".", ".."}:
        raise DatasetValidationError("Invalid filename.")
    return name[:255]


def extract_and_validate_extension(filename: str) -> str:
    """Validate that the filename has an allowed dataset extension."""
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in ALLOWED_EXTENSIONS:
        raise DatasetValidationError(
            "Unsupported file format. Only .csv, .xlsx, and .xls files are accepted."
        )
    return ext


def validate_file_size(content: bytes, max_bytes: int, max_mb: int) -> int:
    """Ensure uploaded file is non-empty and within configured size limit."""
    size = len(content)
    if size == 0:
        raise DatasetValidationError("The uploaded file is empty.")
    if size > max_bytes:
        raise DatasetValidationError(
            f"File exceeds the maximum allowed size of {max_mb} MB.",
            status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
        )
    return size


def validate_magic_bytes_and_content(content: bytes, file_type: str) -> None:
    """Validate actual binary/text content matches the declared dataset type."""
    if file_type == "xlsx":
        if not (content.startswith(b"PK\x03\x04") or content.startswith(b"PK\x05\x06")):
            raise DatasetValidationError(
                "Invalid .xlsx file content. The file does not have a valid Excel archive structure."
            )
    elif file_type == "xls":
        if not content.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
            raise DatasetValidationError(
                "Invalid .xls file content. The file does not have a valid legacy Excel header."
            )
    elif file_type == "csv":
        for sig in BINARY_SIGNATURES:
            if content.startswith(sig):
                raise DatasetValidationError(
                    "Invalid .csv file content. Binary files cannot be uploaded as CSV."
                )
        sample = content[:8192]
        if b"\x00" in sample:
            raise DatasetValidationError(
                "Invalid .csv file content. Null bytes detected in file."
            )


def decode_csv_text(content: bytes) -> Tuple[str, str]:
    """Decode CSV bytes into text without modifying the stored file."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = content.decode(encoding)
            return text, encoding
        except UnicodeDecodeError:
            continue
    raise DatasetValidationError("Unable to decode CSV file. Please use UTF-8 or standard text encoding.")


def validate_headers(headers: List[str]) -> None:
    """Validate that all column headers exist and are unique."""
    if not headers:
        raise DatasetValidationError("Dataset contains no column headers.")

    cleaned: List[str] = []
    seen = set()
    duplicates = []

    for idx, raw_col in enumerate(headers):
        col = "" if raw_col is None else str(raw_col).strip()
        if not col or UNNAMED_PATTERN.match(col):
            raise DatasetValidationError(
                f"Missing or empty column header at column {idx + 1}. All columns must have valid header names."
            )
        if col in seen and col not in duplicates:
            duplicates.append(col)
        seen.add(col)
        cleaned.append(col)

    if duplicates:
        joined = ", ".join(f"'{d}'" for d in duplicates[:5])
        raise DatasetValidationError(
            f"Duplicate column names detected: {joined}. Column names must be unique."
        )


def detect_csv_delimiter_from_text(
    text: str,
    explicit_delimiter: Optional[str] = None,
    max_sample_rows: int = 25,
) -> CsvDelimiterDetection:
    """
    Detect CSV delimiter among ',', ';', '\\t', and '|' across multiple sample rows,
    evaluating header structure and row-width consistency while honoring RFC-4180 quotes.
    """
    norm_explicit = normalize_csv_delimiter(explicit_delimiter)
    if norm_explicit is not None:
        return CsvDelimiterDetection(
            delimiter=norm_explicit,
            delimiter_label=DELIMITER_LABELS[norm_explicit],
            is_ambiguous=False,
            candidates=[
                {
                    "delimiter": norm_explicit,
                    "label": DELIMITER_LABELS[norm_explicit],
                    "source": "manual",
                }
            ],
            reason=f"Using manually selected delimiter {DELIMITER_LABELS[norm_explicit]}.",
            source="manual",
        )

    sample_chunk = text[:131072]
    viable_candidates: List[Dict[str, Any]] = []
    partial_candidates: List[Dict[str, Any]] = []

    for cand in SUPPORTED_CSV_DELIMITERS:
        try:
            reader = csv.reader(
                io.StringIO(sample_chunk, newline=""),
                delimiter=cand,
                quotechar='"',
                doublequote=True,
            )
            parsed_rows: List[List[str]] = []
            for row in reader:
                if not row or all(cell.strip() == "" for cell in row):
                    continue
                parsed_rows.append(row)
                if len(parsed_rows) >= max_sample_rows:
                    break
        except csv.Error:
            continue

        if not parsed_rows:
            continue

        header = parsed_rows[0]
        data_rows = parsed_rows[1:]
        col_count = len(header)
        cleaned_headers = [str(c).strip() for c in header]
        all_non_empty_headers = all(bool(h) and not UNNAMED_PATTERN.match(h) for h in cleaned_headers)
        unique_headers = len(set(cleaned_headers)) == col_count

        if data_rows:
            exact_matches = sum(1 for r in data_rows if len(r) == col_count)
            consistency = exact_matches / len(data_rows)
        else:
            exact_matches = 0
            consistency = 1.0

        alt_delim_in_header = sum(
            1
            for h in cleaned_headers
            for other in SUPPORTED_CSV_DELIMITERS
            if other != cand and other in h
        )
        max_header_len = max((len(h) for h in cleaned_headers), default=0)

        # Favor high multi-row consistency, valid distinct headers, and clean unsplit column names.
        header_bonus = (0.35 if all_non_empty_headers else -0.6) + (0.20 if unique_headers else -0.4)
        alt_penalty = min(0.45, alt_delim_in_header * 0.22)
        long_hdr_penalty = 0.20 if max_header_len > 60 else 0.0
        col_bonus = min(0.25, max(0, col_count - 1) * 0.025)
        score = round(consistency * 1.2 + header_bonus + col_bonus - alt_penalty - long_hdr_penalty, 4)

        cand_info = {
            "delimiter": cand,
            "label": DELIMITER_LABELS[cand],
            "column_count": col_count,
            "sampled_rows": len(parsed_rows),
            "consistent_rows": exact_matches,
            "consistency_ratio": round(consistency, 4),
            "valid_headers": all_non_empty_headers and unique_headers,
            "alt_delimiter_hits_in_header": alt_delim_in_header,
            "sample_headers": cleaned_headers[:6],
            "score": score,
        }
        if col_count >= 2:
            if consistency >= 0.70 and all_non_empty_headers and unique_headers:
                viable_candidates.append(cand_info)
            else:
                partial_candidates.append(cand_info)

    if viable_candidates:
        viable_candidates.sort(
            key=lambda item: (item["score"], item["consistency_ratio"], item["column_count"]),
            reverse=True,
        )
        top = viable_candidates[0]
        is_ambig = False
        if len(viable_candidates) >= 2:
            second = viable_candidates[1]
            score_gap = abs(float(top["score"]) - float(second["score"]))
            same_tier = (
                second["consistency_ratio"] >= 0.80
                and second["valid_headers"]
                and top["alt_delimiter_hits_in_header"] == second["alt_delimiter_hits_in_header"]
                and score_gap <= 0.12
            )
            is_ambig = bool(same_tier)

        reason = (
            f"Ambiguous CSV delimiter structure: both {top['label']} ({top['column_count']} cols) "
            f"and {viable_candidates[1]['label']} ({viable_candidates[1]['column_count']} cols) produce "
            f"consistent column splits. Please select the intended delimiter manually."
            if is_ambig
            else (
                f"Detected {top['label']} across {top['sampled_rows']} sampled rows "
                f"({top['column_count']} columns, {round(top['consistency_ratio'] * 100)}% row consistency)."
            )
        )
        return CsvDelimiterDetection(
            delimiter=top["delimiter"],
            delimiter_label=top["label"],
            is_ambiguous=is_ambig,
            candidates=viable_candidates,
            reason=reason,
            source="auto",
        )

    if partial_candidates:
        partial_candidates.sort(
            key=lambda item: (item["consistency_ratio"], item["valid_headers"], item["column_count"]),
            reverse=True,
        )
        best_p = partial_candidates[0]
        return CsvDelimiterDetection(
            delimiter=best_p["delimiter"],
            delimiter_label=best_p["label"],
            is_ambiguous=False,
            candidates=partial_candidates,
            reason=(
                f"Detected {best_p['label']} with {best_p['column_count']} columns "
                f"(row consistency {round(best_p['consistency_ratio'] * 100)}%)."
            ),
            source="auto",
        )

    return CsvDelimiterDetection(
        delimiter=",",
        delimiter_label=DELIMITER_LABELS[","],
        is_ambiguous=False,
        candidates=[
            {
                "delimiter": ",",
                "label": DELIMITER_LABELS[","],
                "column_count": 1,
                "consistency_ratio": 1.0,
            }
        ],
        reason="Single-column CSV structure detected; defaulting to Comma (,).",
        source="default_single_column",
    )


def detect_csv_delimiter_from_bytes(
    content: bytes,
    explicit_delimiter: Optional[str] = None,
    max_sample_rows: int = 25,
) -> Tuple[str, str, CsvDelimiterDetection]:
    """Decode CSV bytes and detect delimiter without mutating uploaded content."""
    text, encoding = decode_csv_text(content)
    detection = detect_csv_delimiter_from_text(
        text,
        explicit_delimiter=explicit_delimiter,
        max_sample_rows=max_sample_rows,
    )
    return text, encoding, detection


def inspect_csv_structure(
    content: bytes,
    explicit_delimiter: Optional[str] = None,
) -> Tuple[str, CsvDelimiterDetection]:
    """Validate raw CSV headers, row presence, and structure; return (encoding, detection)."""
    text, encoding = decode_csv_text(content)
    if not text.strip():
        raise DatasetValidationError("The uploaded CSV dataset is empty.")

    detection = detect_csv_delimiter_from_text(text, explicit_delimiter=explicit_delimiter)
    eff_delim = detection.delimiter

    try:
        reader = csv.reader(
            io.StringIO(text, newline=""),
            delimiter=eff_delim,
            quotechar='"',
            doublequote=True,
        )
        rows = []
        for i, row in enumerate(reader):
            rows.append(row)
            if i >= 25:
                break
    except csv.Error as exc:
        raise DatasetValidationError(f"Corrupted or malformed CSV structure: {exc}") from exc

    if not rows:
        raise DatasetValidationError("The uploaded CSV dataset is empty.")

    header_row = rows[0]
    if not header_row or all(not cell.strip() for cell in header_row):
        raise DatasetValidationError("Missing column headers in CSV file.")

    validate_headers(header_row)

    expected_cols = len(header_row)
    for row_idx, row in enumerate(rows[1:], start=2):
        if not row or not any(cell.strip() for cell in row):
            continue
        if len(row) != expected_cols:
            raise DatasetValidationError(
                f"Inconsistent CSV column count at row {row_idx}: expected {expected_cols} fields, found {len(row)}."
            )

    # Check if there is at least one non-empty data row
    has_data_row = any(any(cell.strip() for cell in row) for row in rows[1:])
    if not has_data_row:
        reader_full = csv.reader(
            io.StringIO(text, newline=""),
            delimiter=eff_delim,
            quotechar='"',
            doublequote=True,
        )
        next(reader_full, None)
        for row in reader_full:
            if any(cell.strip() for cell in row):
                has_data_row = True
                break
    if not has_data_row:
        raise DatasetValidationError(
            "Dataset contains column headers but no data rows."
        )

    return encoding, detection


def validate_csv_structure(
    content: bytes,
    explicit_delimiter: Optional[str] = None,
) -> str:
    """Validate raw CSV headers, row presence, and structure; return detected encoding."""
    encoding, _ = inspect_csv_structure(content, explicit_delimiter=explicit_delimiter)
    return encoding


def validate_xlsx_structure(content: bytes) -> None:
    """Validate XLSX workbook structure, non-empty worksheet, headers, and data rows."""
    try:
        workbook = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    except Exception as exc:
        raise DatasetValidationError(
            "Invalid or corrupted Excel (.xlsx) file. Unable to read workbook structure."
        ) from exc

    try:
        if not workbook.sheetnames:
            raise DatasetValidationError("Excel workbook contains no worksheets.")

        sheet = workbook[workbook.sheetnames[0]]
        row_iter = sheet.iter_rows(values_only=True)

        raw_rows = []
        for idx, row in enumerate(row_iter):
            raw_rows.append(list(row))
            if idx >= 100:
                break

        if not raw_rows:
            raise DatasetValidationError("The Excel worksheet is empty.")

        # Determine active column span from sampled rows to catch blank headers within used columns
        max_used_col = -1
        for row in raw_rows:
            for col_idx, val in enumerate(row):
                if val is not None and str(val).strip() != "":
                    if col_idx > max_used_col:
                        max_used_col = col_idx

        if max_used_col < 0:
            raise DatasetValidationError("The Excel worksheet contains no data.")

        header_slice = [
            raw_rows[0][i] if i < len(raw_rows[0]) else None
            for i in range(max_used_col + 1)
        ]
        if all(cell is None or str(cell).strip() == "" for cell in header_slice):
            raise DatasetValidationError("Missing column headers in the first row of Excel sheet.")

        validate_headers(["" if c is None else str(c) for c in header_slice])

        has_data_row = any(
            any(
                (row[i] is not None and str(row[i]).strip() != "")
                for i in range(min(len(row), max_used_col + 1))
            )
            for row in raw_rows[1:]
        )
        if not has_data_row:
            raise DatasetValidationError(
                "Excel dataset contains column headers but no data rows."
            )
    finally:
        workbook.close()


def validate_xls_structure(content: bytes) -> None:
    """Validate legacy XLS workbook structure, non-empty worksheet, headers, and data rows."""
    import xlrd

    try:
        workbook = xlrd.open_workbook(file_contents=content)
    except Exception as exc:
        raise DatasetValidationError(
            "Invalid or corrupted Excel (.xls) file. Unable to read workbook structure."
        ) from exc

    if workbook.nsheets == 0:
        raise DatasetValidationError("Excel (.xls) workbook contains no worksheets.")

    sheet = workbook.sheet_by_index(0)
    if sheet.nrows == 0 or sheet.ncols == 0:
        raise DatasetValidationError("The Excel (.xls) worksheet is empty.")

    raw_rows = [sheet.row_values(r) for r in range(min(sheet.nrows, 100))]
    header_row = ["" if c is None else str(c) for c in raw_rows[0]]
    if all(not h.strip() for h in header_row):
        raise DatasetValidationError("Missing column headers in the first row of Excel (.xls) sheet.")

    validate_headers(header_row)
    has_data_row = any(
        any(val is not None and str(val).strip() != "" for val in row)
        for row in raw_rows[1:]
    )
    if not has_data_row:
        raise DatasetValidationError("Excel (.xls) dataset contains column headers but no data rows.")
