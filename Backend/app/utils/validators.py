import csv
import io
import re
from pathlib import Path
from typing import List, Optional, Tuple

from fastapi import HTTPException, status
from openpyxl import load_workbook

ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls"}
UNNAMED_PATTERN = re.compile(r"^Unnamed:\s*\d+$", re.IGNORECASE)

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


def validate_csv_structure(content: bytes) -> str:
    """Validate raw CSV headers, row presence, and structure; return detected encoding."""
    text, encoding = decode_csv_text(content)
    if not text.strip():
        raise DatasetValidationError("The uploaded CSV dataset is empty.")

    try:
        reader = csv.reader(io.StringIO(text))
        rows = []
        for i, row in enumerate(reader):
            rows.append(row)
            if i >= 2:
                break
    except csv.Error as exc:
        raise DatasetValidationError(f"Corrupted or malformed CSV structure: {exc}") from exc

    if not rows:
        raise DatasetValidationError("The uploaded CSV dataset is empty.")

    header_row = rows[0]
    if not header_row or all(not cell.strip() for cell in header_row):
        raise DatasetValidationError("Missing column headers in CSV file.")

    validate_headers(header_row)

    # Check if there is at least one non-empty data row
    has_data_row = False
    for row in rows[1:]:
        if any(cell.strip() for cell in row):
            has_data_row = True
            break
    if not has_data_row:
        # Check remaining lines just in case row 2-3 were blank
        reader_full = csv.reader(io.StringIO(text))
        next(reader_full, None)
        for row in reader_full:
            if any(cell.strip() for cell in row):
                has_data_row = True
                break
    if not has_data_row:
        raise DatasetValidationError(
            "Dataset contains column headers but no data rows."
        )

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
