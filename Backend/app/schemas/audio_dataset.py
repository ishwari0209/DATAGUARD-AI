from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class AudioRecordPreview(BaseModel):
    id: Optional[int] = None
    record_id: str
    row_number: int
    relative_path: Optional[str] = None
    source_url: Optional[str] = None
    fetch_status: Optional[str] = None
    filename: str
    audio_exists: bool
    is_readable: bool
    is_corrupted: bool
    file_size: int = 0
    duration_seconds: Optional[float] = None
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    bit_depth: Optional[int] = None
    detected_format: Optional[str] = None
    declared_extension: Optional[str] = None
    codec_info: Optional[str] = None
    peak_amplitude: Optional[float] = None
    rms_volume_db: Optional[float] = None
    silence_pct: Optional[float] = None
    clipping_pct: Optional[float] = None
    noise_floor_db: Optional[float] = None
    waveform_peaks: List[float] = Field(default_factory=list)
    transcript: Optional[str] = None
    speaker_id: Optional[str] = None
    label: Optional[str] = None
    error_reason: Optional[str] = None
    raw_record: Dict[str, Any] = Field(default_factory=dict)
    quality_metrics: Dict[str, Any] = Field(default_factory=dict)


class AudioDatasetResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    filename: str
    source_type: str
    dataset_mode: str
    file_type: str
    file_size: int
    total_audio_files: int
    total_records: int
    corrupted_audio_files: int
    missing_audio_files: int
    available_columns: List[str] = Field(default_factory=list)
    selected_audio_column: Optional[str] = None
    selected_transcript_column: Optional[str] = None
    selected_speaker_column: Optional[str] = None
    selected_label_column: Optional[str] = None
    metadata_filename: Optional[str] = None
    metadata_file_type: Optional[str] = None
    audio_stats: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    latest_run_id: Optional[int] = None
    latest_run_status: Optional[str] = None


class AudioDatasetPreviewResponse(BaseModel):
    dataset: AudioDatasetResponse
    records: List[AudioRecordPreview]
    total_records: int
    page: int
    page_size: int
    total_pages: int


class AudioColumnConfigRequest(BaseModel):
    selected_audio_column: Optional[str] = Field(default=None, max_length=255)
    selected_transcript_column: Optional[str] = Field(default=None, max_length=255)
    selected_speaker_column: Optional[str] = Field(default=None, max_length=255)
    selected_label_column: Optional[str] = Field(default=None, max_length=255)


class AudioAnalysisConfigRequest(BaseModel):
    audio_column: Optional[str] = Field(default=None, max_length=255)
    transcript_column: Optional[str] = Field(default=None, max_length=255)
    speaker_column: Optional[str] = Field(default=None, max_length=255)
    label_column: Optional[str] = Field(default=None, max_length=255)
    valid_labels: List[str] = Field(default_factory=list)
    silence_threshold_pct: float = Field(default=85.0, ge=10.0, le=100.0)
    clipping_threshold_pct: float = Field(default=0.5, ge=0.01, le=50.0)
    min_rms_db: float = Field(default=-38.0, ge=-90.0, le=-5.0)
    max_rms_db: float = Field(default=-3.0, ge=-20.0, le=0.0)
    max_noise_floor_db: float = Field(default=-25.0, ge=-70.0, le=-5.0)
    min_snr_db: float = Field(default=8.0, ge=1.0, le=40.0)
    min_duration_seconds: float = Field(default=0.15, ge=0.01, le=30.0)
    max_duration_seconds: float = Field(default=600.0, ge=1.0, le=7200.0)
    near_duplicate_threshold: float = Field(default=0.90, ge=0.50, le=0.99)
    fingerprint_max_distance: Optional[int] = Field(default=None, ge=0, le=32)
    target_sample_rate: Optional[int] = Field(default=None, ge=8000, le=192000)
    target_channels: Optional[int] = Field(default=None, ge=1, le=8)
    target_format: Optional[str] = Field(default=None, max_length=16)
    check_duration_outliers: bool = True


class AudioAnalysisRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    audio_dataset_id: int
    user_id: int
    dataset_mode: str
    audio_column: Optional[str] = None
    transcript_column: Optional[str] = None
    speaker_column: Optional[str] = None
    label_column: Optional[str] = None
    config: Dict[str, Any] = Field(default_factory=dict)
    status: str
    current_stage: str
    agent_states: Dict[str, Any] = Field(default_factory=dict)
    summary_report: Dict[str, Any] = Field(default_factory=dict)
    total_records: int
    total_audio_files: int
    total_issues: int
    error_message: Optional[str] = None
    started_at: datetime
    completed_at: Optional[datetime] = None
    created_at: datetime


class AudioQualityIssueResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    audio_analysis_run_id: int
    audio_dataset_id: int
    agent_name: str
    issue_category: str
    issue_type: str
    severity: str
    record_id: str
    row_number: Optional[int] = None
    audio_path: Optional[str] = None
    field_name: Optional[str] = None
    observed_value: Optional[str] = None
    matched_record_id: Optional[str] = None
    matched_audio_path: Optional[str] = None
    similarity_score: Optional[float] = None
    suggested_action: Optional[str] = None
    explanation: str
    details: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class AudioCorrectionSuggestionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    audio_analysis_run_id: int
    audio_dataset_id: int
    issue_id: Optional[int] = None
    agent_name: str
    issue_category: str
    issue_type: str
    severity: str
    record_id: str
    row_number: Optional[int] = None
    audio_path: Optional[str] = None
    field_name: Optional[str] = None
    original_value: Optional[str] = None
    suggested_value: Optional[str] = None
    edited_value: Optional[str] = None
    replacement_stored_filename: Optional[str] = None
    replacement_filename: Optional[str] = None
    matched_record_id: Optional[str] = None
    matched_audio_path: Optional[str] = None
    recommended_action: str
    reasoning: str
    evidence: Dict[str, Any] = Field(default_factory=dict)
    expected_impact: Optional[str] = None
    confidence: float
    requires_manual_review: bool
    status: str
    applied_at: Optional[datetime] = None
    created_at: datetime


class AudioCorrectionDecisionRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    selected_action: Optional[str] = Field(default=None, max_length=64)
    edited_value: Optional[str] = None
    retained_record_id: Optional[str] = Field(default=None, max_length=128)
    retained_row_number: Optional[int] = Field(default=None, ge=1)
    confirm_destructive: bool = False
    notes: Optional[str] = Field(default=None, max_length=1000)


class AudioCorrectionDecisionResponse(BaseModel):
    message: str
    suggestion: AudioCorrectionSuggestionResponse


class AudioBulkDecisionRequest(BaseModel):
    suggestion_ids: List[int] = Field(..., min_length=1)
    decision: Literal["approved", "rejected"]
    notes: Optional[str] = Field(default=None, max_length=1000)


class AudioBulkDecisionResponse(BaseModel):
    message: str
    updated_count: int
    skipped_manual_review_ids: List[int] = Field(default_factory=list)
    suggestions: List[AudioCorrectionSuggestionResponse]


class AudioCleanedExportResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    audio_analysis_run_id: int
    audio_dataset_id: int
    user_id: int
    filename: str
    file_type: str
    file_size: int
    total_records: int
    total_audio_files: int
    removed_count: int
    replaced_count: int
    applied_corrections_count: int
    applied_suggestion_ids: List[int] = Field(default_factory=list)
    changes_summary: List[Dict[str, Any]] = Field(default_factory=list)
    is_reverted: bool
    created_at: datetime


class AudioApplyCorrectionsResponse(BaseModel):
    message: str
    applied_count: int
    cleaned_export: AudioCleanedExportResponse
    suggestions: List[AudioCorrectionSuggestionResponse]
    quality_evaluation: Optional[Dict[str, Any]] = None


class AudioUndoRequest(BaseModel):
    export_id: Optional[int] = None
    suggestion_id: Optional[int] = None
    target_status: Literal["approved", "pending"] = "pending"
    notes: Optional[str] = Field(default=None, max_length=1000)


class AudioUndoResponse(BaseModel):
    message: str
    reverted_count: int
    reverted_suggestion_ids: List[int] = Field(default_factory=list)
    active_export: Optional[AudioCleanedExportResponse] = None
    suggestions: List[AudioCorrectionSuggestionResponse]
    quality_evaluation: Optional[Dict[str, Any]] = None


class AudioCorrectionDecisionLogRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    suggestion_id: int
    audio_analysis_run_id: int
    decision: str
    before_value: Optional[str] = None
    after_value: Optional[str] = None
    notes: Optional[str] = None
    decided_at: datetime


class AudioCorrectionHistoryResponse(BaseModel):
    run_id: int
    history_batches: List[Dict[str, Any]] = Field(default_factory=list)
    decision_logs: List[AudioCorrectionDecisionLogRead] = Field(default_factory=list)
    cleaned_exports: List[AudioCleanedExportResponse] = Field(default_factory=list)


class AudioAnalysisResultsResponse(BaseModel):
    run: AudioAnalysisRunResponse
    dataset: AudioDatasetResponse
    overview: Dict[str, Any]
    issues: List[AudioQualityIssueResponse]
    total_filtered_issues: int
    page: int
    page_size: int
    total_pages: int
    suggestions: List[AudioCorrectionSuggestionResponse] = Field(default_factory=list)
    suggestion_counts: Dict[str, int] = Field(default_factory=dict)
    cleaned_exports: List[AudioCleanedExportResponse] = Field(default_factory=list)
    quality_evaluation: Optional[Dict[str, Any]] = None


class AudioDatasetDeleteResponse(BaseModel):
    message: str
    dataset_id: int
