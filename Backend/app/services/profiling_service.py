import io
import math
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.schemas.dataset import ColumnSchema
from app.utils.validators import (
    DatasetValidationError,
    decode_csv_text,
    detect_csv_delimiter_from_bytes,
    extract_and_validate_extension,
    inspect_csv_structure,
    sanitize_display_filename,
    validate_file_size,
    validate_headers,
    validate_magic_bytes_and_content,
    validate_xls_structure,
    validate_xlsx_structure,
)


@dataclass
class ProfiledDataset:
    """Result of validating and profiling an uploaded dataset."""

    display_filename: str
    file_type: str
    file_size: int
    total_rows: int
    total_columns: int
    columns: List[ColumnSchema]
    preview_rows: List[Dict[str, Any]]
    csv_delimiter: Optional[str] = None
    csv_delimiter_label: Optional[str] = None


def _friendly_dtype(series: pd.Series) -> str:
    """Map a Pandas Series dtype to a clean human-readable type label."""
    if pd.api.types.is_bool_dtype(series):
        return "Boolean"
    if pd.api.types.is_integer_dtype(series):
        return "Integer"
    if pd.api.types.is_float_dtype(series):
        return "Decimal"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "Datetime"
    if isinstance(series.dtype, pd.CategoricalDtype):
        return "Category"
    return "Text"


def _serialize_cell(value: Any) -> Any:
    """Convert Pandas/NumPy scalar values into JSON-safe primitives."""
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (np.floating,)):
        val = float(value)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        return value.isoformat()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value) if not isinstance(value, (str, int, bool)) else value


def _extract_columns_and_rows(
    df: pd.DataFrame, preview_limit: int
) -> Tuple[List[ColumnSchema], List[Dict[str, Any]]]:
    """Extract column schemas and serialized preview rows from a DataFrame."""
    columns = [
        ColumnSchema(
            name=str(col),
            dtype=_friendly_dtype(df[col]),
            pandas_dtype=str(df[col].dtype),
        )
        for col in df.columns
    ]

    preview_df = df.head(preview_limit)
    rows: List[Dict[str, Any]] = []
    for _, row in preview_df.iterrows():
        rows.append({str(col): _serialize_cell(row[col]) for col in df.columns})

    return columns, rows


def _read_dataframe_from_bytes(
    content: bytes,
    file_type: str,
    encoding: Optional[str] = None,
    delimiter: Optional[str] = None,
) -> pd.DataFrame:
    """Parse validated CSV or XLSX bytes into a Pandas DataFrame without altering raw data."""
    try:
        if file_type == "csv":
            _, auto_enc, det = detect_csv_delimiter_from_bytes(content, explicit_delimiter=delimiter)
            enc = encoding or auto_enc
            df = pd.read_csv(
                io.BytesIO(content),
                encoding=enc,
                sep=det.delimiter,
                quotechar='"',
                doublequote=True,
                on_bad_lines="error",
            )
        elif file_type in {"xlsx", "xls"}:
            engine = "xlrd" if file_type == "xls" else "openpyxl"
            df = pd.read_excel(io.BytesIO(content), engine=engine)
            # Remove purely empty trailing Excel formatting columns only if unnamed & 100% empty
            trailing_unnamed = []
            for col in reversed(list(df.columns)):
                if str(col).startswith("Unnamed:") and df[col].isna().all():
                    trailing_unnamed.append(col)
                else:
                    break
            if trailing_unnamed:
                df = df.drop(columns=trailing_unnamed)
        else:
            raise DatasetValidationError("Unsupported file format.")
    except DatasetValidationError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError("The uploaded dataset is empty.") from exc
    except pd.errors.ParserError as exc:
        raise DatasetValidationError(
            f"Malformed CSV structure detected: {exc}"
        ) from exc
    except Exception as exc:
        raise DatasetValidationError(
            f"Unable to parse dataset file: {exc}"
        ) from exc

    if df.empty or df.shape[1] == 0:
        raise DatasetValidationError("Dataset must contain at least one column and one data row.")

    validate_headers([str(c) for c in df.columns])
    return df


def validate_and_profile_bytes(
    raw_filename: Optional[str],
    content: bytes,
    max_bytes: int,
    max_mb: int,
    preview_limit: int = 20,
    explicit_delimiter: Optional[str] = None,
    reject_ambiguous_delimiter: bool = False,
) -> ProfiledDataset:
    """Validate uploaded file completely and extract metadata + limited preview."""
    display_name = sanitize_display_filename(raw_filename)
    file_type = extract_and_validate_extension(display_name)
    file_size = validate_file_size(content, max_bytes=max_bytes, max_mb=max_mb)
    validate_magic_bytes_and_content(content, file_type)

    encoding: Optional[str] = None
    csv_delim: Optional[str] = None
    csv_delim_label: Optional[str] = None
    if file_type == "csv":
        encoding, det = inspect_csv_structure(content, explicit_delimiter=explicit_delimiter)
        if reject_ambiguous_delimiter and det.is_ambiguous:
            raise DatasetValidationError(det.reason)
        csv_delim = det.delimiter
        csv_delim_label = det.delimiter_label
    elif file_type == "xlsx":
        validate_xlsx_structure(content)
    elif file_type == "xls":
        validate_xls_structure(content)

    df = _read_dataframe_from_bytes(
        content,
        file_type=file_type,
        encoding=encoding,
        delimiter=csv_delim,
    )
    total_rows, total_columns = int(df.shape[0]), int(df.shape[1])
    columns, preview_rows = _extract_columns_and_rows(df, preview_limit=preview_limit)

    return ProfiledDataset(
        display_filename=display_name,
        file_type=file_type,
        file_size=file_size,
        total_rows=total_rows,
        total_columns=total_columns,
        columns=columns,
        preview_rows=preview_rows,
        csv_delimiter=csv_delim,
        csv_delimiter_label=csv_delim_label,
    )


def get_dataset_preview_from_disk(
    file_path: Path,
    file_type: str,
    limit: int = 20,
    delimiter: Optional[str] = None,
) -> Tuple[List[ColumnSchema], List[Dict[str, Any]]]:
    """Read only the first `limit` rows from a stored dataset file using Pandas."""
    if not file_path.is_file():
        raise DatasetValidationError("Dataset file could not be located on server.", status_code=404)

    try:
        if file_type == "csv":
            with file_path.open("rb") as f:
                raw_sample = f.read(131072)
            _, encoding, det = detect_csv_delimiter_from_bytes(
                raw_sample,
                explicit_delimiter=delimiter,
            )
            df = pd.read_csv(
                file_path,
                encoding=encoding,
                sep=det.delimiter,
                quotechar='"',
                doublequote=True,
                nrows=limit,
                on_bad_lines="error",
            )
        elif file_type in {"xlsx", "xls"}:
            engine = "xlrd" if file_type == "xls" else "openpyxl"
            df = pd.read_excel(file_path, engine=engine, nrows=limit)
            trailing_unnamed = []
            for col in reversed(list(df.columns)):
                if str(col).startswith("Unnamed:") and df[col].isna().all():
                    trailing_unnamed.append(col)
                else:
                    break
            if trailing_unnamed:
                df = df.drop(columns=trailing_unnamed)
        else:
            raise DatasetValidationError("Unsupported dataset format.")
    except DatasetValidationError:
        raise
    except Exception as exc:
        raise DatasetValidationError(
            f"Unable to read dataset preview: {exc}",
            status_code=500,
        ) from exc

    return _extract_columns_and_rows(df, preview_limit=limit)
