from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class UnifiedUploadClassificationResponse(BaseModel):
    pending_id: str
    filename: str
    file_type: str
    file_size: int
    status: Literal["pending", "processing", "completed", "failed"] = "pending"
    current_stage: str = "queued"
    detected_type: Optional[
        Literal["tabular", "text", "image", "audio", "multimodal", "conversational", "ambiguous"]
    ] = None
    confidence: Optional[float] = None
    is_ambiguous: bool = False
    is_mixed: bool = False
    classification_reason: Optional[str] = None
    supported_types: List[str] = Field(default_factory=list)
    recommended_text_column: Optional[str] = None
    recommended_label_column: Optional[str] = None
    recommended_image_column: Optional[str] = None
    recommended_audio_column: Optional[str] = None
    available_columns: List[str] = Field(default_factory=list)
    csv_delimiter: Optional[str] = None
    csv_delimiter_label: Optional[str] = None
    delimiter_ambiguous: bool = False
    delimiter_candidates: List[Dict[str, Any]] = Field(default_factory=list)
    signals: Dict[str, Any] = Field(default_factory=dict)
    sample_preview: List[Dict[str, Any]] = Field(default_factory=list)
    candidate_pipelines: Dict[str, List[str]] = Field(default_factory=dict)
    error_message: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_ms: Optional[float] = None
    duplicate_prevented: bool = False
    created_at: Optional[datetime] = None


class UnifiedConfirmRequest(BaseModel):
    confirmed_type: Literal["tabular", "text", "image", "audio", "multimodal", "conversational"]
    selected_image_column: Optional[str] = Field(default=None, max_length=255)
    selected_audio_column: Optional[str] = Field(default=None, max_length=255)
    selected_text_column: Optional[str] = Field(default=None, max_length=255)
    selected_label_column: Optional[str] = Field(default=None, max_length=255)
    selected_conversation_column: Optional[str] = Field(default=None, max_length=255)
    selected_turn_column: Optional[str] = Field(default=None, max_length=255)
    selected_speaker_column: Optional[str] = Field(default=None, max_length=255)
    selected_timestamp_column: Optional[str] = Field(default=None, max_length=255)
    selected_delimiter: Optional[str] = Field(default=None, max_length=16)
    dataset_name: Optional[str] = Field(default=None, max_length=255)


class UnifiedDelimiterPreviewRequest(BaseModel):
    delimiter: str = Field(..., min_length=1, max_length=16)


class UnifiedConfirmResponse(BaseModel):
    confirmed_type: Literal["tabular", "text", "image", "audio", "multimodal", "conversational"]
    dataset_id: int
    filename: str
    preview_path: str
    analysis_launch_path: str
    selected_agents: List[str]


class UnifiedDatasetItem(BaseModel):
    uid: str
    id: int
    dataset_type: Literal["tabular", "text", "image", "audio", "multimodal", "conversational"]
    filename: str
    file_type: str
    file_size: int
    record_count: int
    column_count: int
    selected_text_column: Optional[str] = None
    selected_label_column: Optional[str] = None
    selected_image_column: Optional[str] = None
    selected_audio_column: Optional[str] = None
    analysis_status: str
    latest_run_id: Optional[int] = None
    quality_summary: Dict[str, Any] = Field(default_factory=dict)
    preview_path: str
    analysis_path: str
    created_at: datetime


class UnifiedDashboardStats(BaseModel):
    total_datasets: int
    tabular_count: int
    text_count: int
    image_count: int = 0
    audio_count: int = 0
    multimodal_count: int = 0
    conversational_count: int = 0
    datasets_analyzed: int
    issues_detected: int
    corrections_approved: int


class UnifiedDatasetListResponse(BaseModel):
    datasets: List[UnifiedDatasetItem]
    total_count: int
    stats: UnifiedDashboardStats


class UnifiedAnalysisRunItem(BaseModel):
    uid: str
    run_id: int
    dataset_id: int
    dataset_type: Literal["tabular", "text", "image", "audio", "multimodal", "conversational"]
    dataset_filename: str
    file_type: str
    dataset_version: Optional[str] = None
    status: str
    overall_score: Optional[float] = None
    total_issues: int
    affected_rows: int
    pending_suggestions: int = 0
    approved_suggestions: int = 0
    applied_suggestions: int = 0
    results_path: str
    created_at: datetime
    completed_at: Optional[datetime] = None
