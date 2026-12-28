from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

EVAL_DATASET_TYPES = frozenset({"tabular", "text", "conversational", "image", "audio", "multimodal"})

TABULAR_GT_ERROR_TYPES = frozenset(
    {"missing_value", "duplicate", "anomaly", "statistical_anomaly", "invalid_value", "formatting_inconsistency"}
)
TEXT_GT_ERROR_TYPES = frozenset(
    {
        "missing_text",
        "empty_string",
        "whitespace_only",
        "null_text",
        "exact_duplicate",
        "normalized_duplicate",
        "semantic_duplicate",
        "html_tags",
        "encoding_corruption",
        "garbled_text",
        "repeated_chars",
        "excessive_whitespace",
        "noise_text",
        "spelling_typo",
        "grammar_issue",
        "casing_inconsistency",
        "label_inconsistency",
        "inconsistent_label",
        "extremely_short_text",
        "text_noise",
    }
)
CONVERSATIONAL_GT_ERROR_TYPES = frozenset(
    {
        "missing_conversation_id",
        "missing_turn_number",
        "invalid_turn_number",
        "duplicate_turn_number",
        "turn_sequence_gap",
        "incorrect_turn_sequence",
        "invalid_conversation_grouping",
        "invalid_speaker_role",
        "missing_speaker_role",
        "missing_timestamp",
        "invalid_timestamp",
        "inconsistent_timestamp_ordering",
        "speaker_conversation_mismatch",
        "empty_message",
        "duplicate_message",
        "malformed_record",
    }
)
IMAGE_GT_ERROR_TYPES = frozenset(
    {
        "missing_image",
        "corrupted_image",
        "unreadable_image",
        "broken_image_url",
        "unsafe_image_url",
        "exact_image_duplicate",
        "near_image_duplicate",
        "blurry_image",
        "low_resolution",
        "extreme_aspect_ratio",
        "overexposed_image",
        "underexposed_image",
        "format_mismatch",
        "unsupported_image_format",
        "missing_label",
        "inconsistent_label",
        "image_label_conflict",
        "missing_image_reference",
    }
)
AUDIO_GT_ERROR_TYPES = frozenset(
    {
        "missing_audio",
        "corrupted_audio",
        "unreadable_audio",
        "invalid_audio_signature",
        "broken_audio_url",
        "exact_audio_duplicate",
        "near_audio_duplicate",
        "silence_only",
        "excessive_silence",
        "clipping",
        "distortion",
        "abnormal_volume",
        "high_noise_floor",
        "sample_rate_inconsistency",
        "channel_inconsistency",
        "format_inconsistency",
        "duration_outlier",
        "invalid_duration",
        "missing_audio_metadata",
        "audio_label_conflict",
        "potential_key_conflict",
        "key_based_duplicate",
    }
)
ALLOWED_GT_ERROR_TYPES = (
    TABULAR_GT_ERROR_TYPES
    | TEXT_GT_ERROR_TYPES
    | CONVERSATIONAL_GT_ERROR_TYPES
    | IMAGE_GT_ERROR_TYPES
    | AUDIO_GT_ERROR_TYPES
)


class GroundTruthAnnotation(BaseModel):
    """Unified ground-truth error annotation supporting Tabular, Text, Conversational, Image, Audio & Multimodal."""

    error_type: str = Field(..., min_length=1, max_length=64)
    modality: Optional[Literal["tabular", "text", "conversational", "image", "audio", "multimodal"]] = None
    row_number: Optional[int] = Field(default=None, ge=1)
    column_name: Optional[str] = Field(default=None, max_length=255)
    field_name: Optional[str] = Field(default=None, max_length=255)
    record_id: Optional[str] = Field(default=None, max_length=128)
    conversation_id: Optional[str] = Field(default=None, max_length=128)
    turn_number: Optional[Union[str, int]] = None
    file_id: Optional[str] = Field(default=None, max_length=255)
    asset_path: Optional[str] = Field(default=None, max_length=512)
    expected_value: Optional[str] = None
    expected_state: Optional[str] = Field(default=None, max_length=128)
    corrupted_value: Optional[str] = None
    duplicate_group_rows: List[int] = Field(default_factory=list)
    primary_row: Optional[int] = Field(default=None, ge=1)
    annotation_source: Literal["explicit_verified", "auto_derived"] = "explicit_verified"
    notes: Optional[str] = None

    @field_validator("error_type")
    @classmethod
    def _validate_error_type(cls, value: str) -> str:
        norm = str(value or "").strip().lower()
        if norm not in ALLOWED_GT_ERROR_TYPES:
            raise ValueError(
                f"Unsupported annotation error_type '{value}'. "
                "Provide a valid canonical issue type for the target dataset modality."
            )
        return norm

    @field_validator("turn_number", mode="before")
    @classmethod
    def _coerce_turn_number(cls, value: Any) -> Optional[str]:
        if value is None or str(value).strip() == "":
            return None
        return str(value).strip()

    @model_validator(mode="after")
    def _sync_fields_and_check_locator(self) -> "GroundTruthAnnotation":
        if self.field_name and not self.column_name:
            self.column_name = self.field_name
        elif self.column_name and not self.field_name:
            self.field_name = self.column_name

        has_locator = any(
            [
                self.row_number is not None,
                bool(self.record_id),
                bool(self.conversation_id),
                bool(self.file_id),
                bool(self.asset_path),
                bool(self.duplicate_group_rows),
            ]
        )
        if not has_locator:
            raise ValueError(
                "Ground-truth annotation must include at least one locator: "
                "row_number, record_id, conversation_id, file_id, asset_path, or duplicate_group_rows."
            )
        return self


class BenchmarkRead(BaseModel):
    id: int
    name: str
    description: Optional[str] = None
    clean_filename: Optional[str] = None
    clean_file_type: Optional[str] = None
    corrupted_filename: str
    corrupted_file_type: Optional[str] = None
    cleaned_filename: Optional[str] = None
    cleaned_file_type: Optional[str] = None
    has_cleaned_output: bool = False
    corrupted_dataset_id: Optional[int] = None
    source_dataset_id: Optional[int] = None
    source_dataset_type: Optional[str] = None
    dataset_type: str = "tabular"
    detected_modalities: List[str] = Field(default_factory=list)
    total_rows: int
    total_columns: int
    has_ground_truth: bool
    annotation_source: str = "none"
    annotation_summary: Dict[str, Any] = Field(default_factory=dict)
    validation_report: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime

    @model_validator(mode="after")
    def _derive_cleaned_flag(self) -> "BenchmarkRead":
        if not self.has_cleaned_output and bool(self.cleaned_filename):
            self.has_cleaned_output = True
        return self

    model_config = ConfigDict(from_attributes=True)


class BenchmarkDetailResponse(BenchmarkRead):
    ground_truth_annotations: List[Dict[str, Any]] = Field(default_factory=list)


class BenchmarkUploadResponse(BaseModel):
    message: str
    benchmark: BenchmarkRead
    annotations_count: int


class EvaluationRunRequest(BaseModel):
    benchmark_id: Optional[int] = None
    dataset_id: Optional[int] = None
    source_dataset_type: Optional[Literal["tabular", "text", "conversational", "image", "audio", "multimodal"]] = None
    analysis_run_id: Optional[int] = None
    cleaned_export_id: Optional[int] = None
    auto_apply_mode: Literal["safe_auto", "approved", "none"] = "safe_auto"
    target_column: Optional[str] = Field(default=None, max_length=255)
    task_type: Literal["auto", "classification", "regression"] = "auto"
    duplicate_columns: Optional[List[str]] = None
    composite_key_columns: Optional[List[str]] = None
    similarity_threshold: float = Field(default=0.85, ge=0.50, le=0.99)
    modality_config: Optional[Dict[str, Any]] = None
    async_execution: bool = False


class AgentDetectionMetrics(BaseModel):
    agent_key: str
    label: str
    modality: Optional[str] = None
    applicable: bool = True
    unavailable_reason: Optional[str] = None
    evaluated: bool = True
    tp: int = 0
    fp: int = 0
    fn: int = 0
    ground_truth_count: int = 0
    predicted_count: int = 0
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    evidence: Dict[str, Any] = Field(default_factory=dict)


class DetectionEvaluationResult(BaseModel):
    available: bool
    reason: Optional[str] = None
    annotation_source: str = "none"
    partial_ground_truth: bool = False
    inapplicable_issue_types: List[str] = Field(default_factory=list)
    overall: Dict[str, Any] = Field(default_factory=dict)
    agents: Dict[str, AgentDetectionMetrics] = Field(default_factory=dict)
    by_modality: Dict[str, Any] = Field(default_factory=dict)


class CorrectionEvaluationResult(BaseModel):
    available: bool
    reason: Optional[str] = None
    correction_accuracy: Optional[float] = None
    suggested_accuracy: Optional[float] = None
    total_ground_truth_errors: int = 0
    total_suggested_corrections: int = 0
    total_applied_corrections: int = 0
    total_evaluated_corrections: int = 0
    correct_corrections: int = 0
    incorrect_corrections_count: int = 0
    unresolved_errors_count: int = 0
    correct_suggested_count: int = 0
    evaluated_suggested_count: int = 0
    by_agent: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    by_correction_type: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    incorrect_corrections: List[Dict[str, Any]] = Field(default_factory=list)
    unresolved_errors: List[Dict[str, Any]] = Field(default_factory=list)


class PreservationEvaluationResult(BaseModel):
    available: bool
    reason: Optional[str] = None
    ground_truth_verified: bool = False
    preservation_rate: Optional[float] = None
    total_original_valid_cells: int = 0
    preserved_valid_cells: int = 0
    modified_valid_cells_count: int = 0
    total_original_valid_rows: int = 0
    preserved_valid_rows: int = 0
    unintended_deleted_rows_count: int = 0
    modified_valid_cells: List[Dict[str, Any]] = Field(default_factory=list)
    unintended_deleted_rows: List[int] = Field(default_factory=list)


class StageTimingItem(BaseModel):
    stage: str
    label: str
    duration_ms: float
    duration_seconds: float
    share_pct: float


class EfficiencyEvaluationResult(BaseModel):
    available: bool = True
    reason: Optional[str] = None
    telemetry_source: Optional[str] = None
    measured_live: bool = True
    total_processing_time_ms: float = 0.0
    total_processing_time_seconds: float = 0.0
    parallel_wall_time_ms: Optional[float] = None
    dataset_rows: int = 0
    dataset_columns: int = 0
    total_cells: int = 0
    items_processed: int = 0
    dataset_size_bytes: Optional[int] = None
    peak_memory_mb: Optional[float] = None
    heap_memory_mb: Optional[float] = None
    process_memory_mb: Optional[float] = None
    errors_detected: int = 0
    corrections_suggested: int = 0
    corrections_applied: int = 0
    throughput_rows_per_sec: Optional[float] = None
    failed_agents: List[str] = Field(default_factory=list)
    execution_errors: List[Dict[str, Any]] = Field(default_factory=list)
    agent_timings: List[StageTimingItem] = Field(default_factory=list)
    size_comparison: List[Dict[str, Any]] = Field(default_factory=list)


class ModelPerformanceComparisonResult(BaseModel):
    available: bool
    reason: Optional[str] = None
    task_type: Optional[str] = None
    target_column: Optional[str] = None
    model_name: Optional[str] = None
    train_samples: int = 0
    test_samples: int = 0
    features_used: List[str] = Field(default_factory=list)
    class_labels: List[str] = Field(default_factory=list)
    before_cleaning: Dict[str, Any] = Field(default_factory=dict)
    after_cleaning: Dict[str, Any] = Field(default_factory=dict)
    before_confusion_matrix: Optional[List[List[int]]] = None
    after_confusion_matrix: Optional[List[List[int]]] = None
    confusion_matrix: Optional[List[List[int]]] = None
    comparison: Dict[str, Any] = Field(default_factory=dict)
    overall_improved: Optional[bool] = None
    summary: Optional[str] = None


class CompletedRunExportOption(BaseModel):
    id: int
    filename: str
    file_type: str
    total_rows: int = 0
    applied_corrections_count: int = 0
    created_at: datetime


class CompletedPipelineRunOption(BaseModel):
    uid: str
    analysis_run_id: int
    dataset_id: int
    dataset_type: str
    dataset_name: str
    dataset_version: Optional[str] = None
    total_rows: int = 0
    total_columns: int = 0
    total_issues: int = 0
    has_execution_metrics: bool = False
    completed_at: Optional[datetime] = None
    created_at: datetime
    cleaned_exports: List[CompletedRunExportOption] = Field(default_factory=list)


class EvaluationRunRead(BaseModel):
    id: int
    benchmark_id: Optional[int] = None
    dataset_id: Optional[int] = None
    source_dataset_id: Optional[int] = None
    source_dataset_type: Optional[str] = None
    analysis_run_id: Optional[int] = None
    cleaned_export_id: Optional[int] = None
    source_analysis_run_id: Optional[int] = None
    source_cleaned_export_id: Optional[int] = None
    evaluation_mode: str = "benchmark_pipeline"
    dataset_name: str
    dataset_type: str = "tabular"
    detected_modalities: List[str] = Field(default_factory=list)
    pipeline_name: Optional[str] = None
    pipeline_agents: List[str] = Field(default_factory=list)
    dataset_rows: int
    dataset_columns: int
    has_ground_truth: bool
    annotation_source: str = "none"
    status: str
    current_stage: Optional[str] = "completed"
    error_message: Optional[str] = None
    detection_metrics: Dict[str, Any] = Field(default_factory=dict)
    correction_metrics: Dict[str, Any] = Field(default_factory=dict)
    preservation_metrics: Dict[str, Any] = Field(default_factory=dict)
    efficiency_metrics: Dict[str, Any] = Field(default_factory=dict)
    model_performance_metrics: Dict[str, Any] = Field(default_factory=dict)
    modality_metrics: Dict[str, Any] = Field(default_factory=dict)
    artifacts: Dict[str, Any] = Field(default_factory=dict)
    progress_state: Dict[str, Any] = Field(default_factory=dict)
    agent_states: Dict[str, Any] = Field(default_factory=dict)
    limitations: List[str] = Field(default_factory=list)
    created_at: datetime

    @model_validator(mode="after")
    def _populate_pipeline_links(self) -> "EvaluationRunRead":
        arts = (self.modality_metrics or {}).get("pipeline_artifacts") or {}
        if self.source_analysis_run_id is None:
            self.source_analysis_run_id = arts.get("source_analysis_run_id") or self.analysis_run_id
        if self.source_cleaned_export_id is None:
            self.source_cleaned_export_id = arts.get("source_cleaned_export_id") or self.cleaned_export_id
        if arts.get("evaluation_mode"):
            self.evaluation_mode = arts["evaluation_mode"]
        elif self.source_analysis_run_id is not None:
            self.evaluation_mode = "completed_run"
        explicit_artifacts = (self.modality_metrics or {}).get("artifacts")
        if isinstance(explicit_artifacts, dict) and explicit_artifacts:
            self.artifacts = explicit_artifacts
        elif not self.artifacts:
            self.artifacts = {
                "clean_reference_filename": None,
                "corrupted_input_filename": self.dataset_name,
                "cleaned_output_filename": None,
                "cleaned_output_source": "none",
            }
        return self

    model_config = ConfigDict(from_attributes=True)


class EvaluationStatusResponse(BaseModel):
    id: int
    status: str
    current_stage: Optional[str] = None
    dataset_name: str
    dataset_type: str = "tabular"
    source_dataset_id: Optional[int] = None
    source_dataset_type: Optional[str] = None
    detected_modalities: List[str] = Field(default_factory=list)
    pipeline_name: Optional[str] = None
    pipeline_agents: List[str] = Field(default_factory=list)
    progress_state: Dict[str, Any] = Field(default_factory=dict)
    agent_states: Dict[str, Any] = Field(default_factory=dict)
    error_message: Optional[str] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
