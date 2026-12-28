from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict


class ColumnSchema(BaseModel):
    """Column name and Pandas-inferred data type."""

    name: str
    dtype: str
    pandas_dtype: str


class DatasetRead(BaseModel):
    """Dataset metadata exposed via API (never exposes internal file paths)."""

    id: int
    filename: str
    file_type: str
    csv_delimiter: Optional[str] = None
    file_size: int
    total_rows: int
    total_columns: int
    upload_status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DashboardStats(BaseModel):
    """Dashboard summary metrics; Phase 2 analysis metrics default to zero."""

    total_datasets: int
    datasets_analyzed: int = 0
    issues_detected: int = 0
    corrections_approved: int = 0


class DatasetListResponse(BaseModel):
    """Paginated/filtered dataset list with summary statistics."""

    datasets: List[DatasetRead]
    total_count: int
    stats: DashboardStats


class DatasetDetailResponse(DatasetRead):
    """Detailed dataset view including inferred column schema."""

    columns: List[ColumnSchema]


class DatasetPreviewResponse(BaseModel):
    """Limited dataset preview payload (maximum 20 rows)."""

    dataset: DatasetRead
    columns: List[ColumnSchema]
    preview_row_count: int
    rows: List[Dict[str, Any]]
    csv_delimiter: Optional[str] = None
    csv_delimiter_label: Optional[str] = None


class DatasetUploadResponse(BaseModel):
    """Upload confirmation with metadata and initial preview."""

    message: str
    dataset: DatasetRead
    columns: List[ColumnSchema]
    preview_row_count: int
    rows: List[Dict[str, Any]]
    csv_delimiter: Optional[str] = None
    csv_delimiter_label: Optional[str] = None


class DeleteDatasetResponse(BaseModel):
    """Confirmation returned after deleting a dataset."""

    message: str
    deleted_id: int
