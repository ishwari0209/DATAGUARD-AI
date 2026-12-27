from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ImageRecordPreview(BaseModel):
    id: Optional[int] = None
    record_id: str
    row_number: int
    relative_path: Optional[str] = None
    source_url: Optional[str] = None
    fetch_status: Optional[str] = None
    filename: str
    thumbnail_url: Optional[str] = None
    image_exists: bool
    is_readable: bool
    is_corrupted: bool
    file_size: int = 0
    width: Optional[int] = None
    height: Optional[int] = None
    dimensions: Optional[str] = None
    aspect_ratio: Optional[float] = None
    detected_format: Optional[str] = None
    declared_extension: Optional[str] = None
    color_mode: Optional[str] = None
    label: Optional[str] = None
    text_value: Optional[str] = None
    error_reason: Optional[str] = None
    raw_record: Dict[str, Any] = Field(default_factory=dict)
    quality_metrics: Dict[str, Any] = Field(default_factory=dict)


class ImageDatasetResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    filename: str
    source_type: str
    dataset_mode: str
    file_type: str
    file_size: int
    total_images: int
    total_records: int
    corrupted_images: int
    missing_images: int
    available_columns: List[str] = Field(default_factory=list)
    selected_image_column: Optional[str] = None
    selected_text_column: Optional[str] = None
    selected_label_column: Optional[str] = None
    metadata_filename: Optional[str] = None
    metadata_file_type: Optional[str] = None
    image_stats: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    latest_run_id: Optional[int] = None
    latest_run_status: Optional[str] = None


class ImageDatasetPreviewResponse(BaseModel):
    dataset: ImageDatasetResponse
    records: List[ImageRecordPreview]
    total_records: int
    page: int
    page_size: int
    total_pages: int


class ImageColumnConfigRequest(BaseModel):
    selected_image_column: Optional[str] = Field(default=None, max_length=255)
    selected_text_column: Optional[str] = Field(default=None, max_length=255)
    selected_label_column: Optional[str] = Field(default=None, max_length=255)


class ImageAnalysisConfigRequest(BaseModel):
    image_column: Optional[str] = Field(default=None, max_length=255)
    text_column: Optional[str] = Field(default=None, max_length=255)
    label_column: Optional[str] = Field(default=None, max_length=255)
    valid_labels: List[str] = Field(default_factory=list)
    blur_threshold: float = Field(default=80.0, ge=5.0, le=1000.0)
    min_width: int = Field(default=64, ge=8, le=4096)
    min_height: int = Field(default=64, ge=8, le=4096)
    max_aspect_ratio: float = Field(default=4.0, ge=1.5, le=20.0)
    noise_threshold: float = Field(default=22.0, ge=2.0, le=100.0)
    near_duplicate_threshold: float = Field(default=0.90, ge=0.50, le=0.99)
    phash_max_distance: Optional[int] = Field(default=None, ge=0, le=32)
    check_dimension_consistency: bool = True
    target_format: Optional[str] = Field(default=None, max_length=16)


class ImageAnalysisRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    image_dataset_id: int
    user_id: int
    dataset_mode: str
    image_column: Optional[str] = None
    text_column: Optional[str] = None
    label_column: Optional[str] = None
    config: Dict[str, Any] = Field(default_factory=dict)
    status: str
    current_stage: str
    agent_states: Dict[str, Any] = Field(default_factory=dict)
    summary_report: Dict[str, Any] = Field(default_factory=dict)
    total_records: int
    total_images: int
    total_issues: int
    error_message: Optional[str] = None
    started_at: datetime
    completed_at: Optional[datetime] = None
    created_at: datetime


class ImageQualityIssueResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    image_analysis_run_id: int
    image_dataset_id: int
    agent_name: str
    issue_category: str
    issue_type: str
    severity: str
    record_id: str
    row_number: Optional[int] = None
    image_path: Optional[str] = None
    field_name: Optional[str] = None
    observed_value: Optional[str] = None
    matched_record_id: Optional[str] = None
    matched_image_path: Optional[str] = None
    similarity_score: Optional[float] = None
    suggested_action: Optional[str] = None
    explanation: str
    details: Dict[str, Any] = Field(default_factory=dict)
    thumbnail_url: Optional[str] = None
    matched_thumbnail_url: Optional[str] = None
    created_at: datetime


class ImageCorrectionSuggestionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    image_analysis_run_id: int
    image_dataset_id: int
    issue_id: Optional[int] = None
    agent_name: str
    issue_category: str
    issue_type: str
    severity: str
    record_id: str
    row_number: Optional[int] = None
    image_path: Optional[str] = None
    field_name: Optional[str] = None
    original_value: Optional[str] = None
    suggested_value: Optional[str] = None
    edited_value: Optional[str] = None
    replacement_stored_filename: Optional[str] = None
    replacement_filename: Optional[str] = None
    matched_record_id: Optional[str] = None
    matched_image_path: Optional[str] = None
    recommended_action: str
    reasoning: str
    evidence: Dict[str, Any] = Field(default_factory=dict)
    expected_impact: Optional[str] = None
    confidence: float
    requires_manual_review: bool
    status: str
    applied_at: Optional[datetime] = None
    created_at: datetime


class ImageCorrectionDecisionRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    selected_action: Optional[str] = Field(default=None, max_length=64)
    edited_value: Optional[str] = None
    retained_record_id: Optional[str] = Field(default=None, max_length=128)
    retained_row_number: Optional[int] = Field(default=None, ge=1)
    confirm_destructive: bool = False
    notes: Optional[str] = Field(default=None, max_length=1000)


class ImageCorrectionDecisionResponse(BaseModel):
    message: str
    suggestion: ImageCorrectionSuggestionResponse


class ImageBulkDecisionRequest(BaseModel):
    suggestion_ids: List[int] = Field(..., min_length=1)
    decision: Literal["approved", "rejected"]
    notes: Optional[str] = Field(default=None, max_length=1000)


class ImageBulkDecisionResponse(BaseModel):
    message: str
    updated_count: int
    skipped_manual_review_ids: List[int] = Field(default_factory=list)
    suggestions: List[ImageCorrectionSuggestionResponse]


class ImageCleanedExportResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    image_analysis_run_id: int
    image_dataset_id: int
    user_id: int
    filename: str
    file_type: str
    file_size: int
    total_records: int
    total_images: int
    removed_count: int
    replaced_count: int
    applied_corrections_count: int
    applied_suggestion_ids: List[int] = Field(default_factory=list)
    changes_summary: List[Dict[str, Any]] = Field(default_factory=list)
    is_reverted: bool
    created_at: datetime


class ImageApplyCorrectionsResponse(BaseModel):
    message: str
    applied_count: int
    cleaned_export: ImageCleanedExportResponse
    suggestions: List[ImageCorrectionSuggestionResponse]
    quality_evaluation: Optional[Dict[str, Any]] = None


class ImageUndoRequest(BaseModel):
    export_id: Optional[int] = None
    suggestion_id: Optional[int] = None
    target_status: Literal["approved", "pending"] = "pending"
    notes: Optional[str] = Field(default=None, max_length=1000)


class ImageUndoResponse(BaseModel):
    message: str
    reverted_count: int
    reverted_suggestion_ids: List[int] = Field(default_factory=list)
    active_export: Optional[ImageCleanedExportResponse] = None
    suggestions: List[ImageCorrectionSuggestionResponse]
    quality_evaluation: Optional[Dict[str, Any]] = None


class ImageCorrectionDecisionLogRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    suggestion_id: int
    image_analysis_run_id: int
    decision: str
    before_value: Optional[str] = None
    after_value: Optional[str] = None
    notes: Optional[str] = None
    decided_at: datetime


class ImageCorrectionHistoryResponse(BaseModel):
    run_id: int
    history_batches: List[Dict[str, Any]] = Field(default_factory=list)
    decision_logs: List[ImageCorrectionDecisionLogRead] = Field(default_factory=list)
    cleaned_exports: List[ImageCleanedExportResponse] = Field(default_factory=list)


class ImageAnalysisResultsResponse(BaseModel):
    run: ImageAnalysisRunResponse
    dataset: ImageDatasetResponse
    overview: Dict[str, Any]
    issues: List[ImageQualityIssueResponse]
    total_filtered_issues: int
    page: int
    page_size: int
    total_pages: int
    suggestions: List[ImageCorrectionSuggestionResponse] = Field(default_factory=list)
    suggestion_counts: Dict[str, int] = Field(default_factory=dict)
    cleaned_exports: List[ImageCleanedExportResponse] = Field(default_factory=list)
    quality_evaluation: Optional[Dict[str, Any]] = None


class ImageDatasetDeleteResponse(BaseModel):
    message: str
    dataset_id: int
