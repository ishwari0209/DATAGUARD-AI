from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class GroundTruthAnnotation(BaseModel):
    """Single ground-truth error annotation on a benchmark dataset."""

    error_type: Literal[
        "missing_value",
        "duplicate",
        "anomaly",
        "statistical_anomaly",
        "invalid_value",
        "formatting_inconsistency",
    ]
    row_number: Optional[int] = Field(default=None, ge=1)
    column_name: Optional[str] = Field(default=None, max_length=255)
    expected_value: Optional[str] = None
    corrupted_value: Optional[str] = None
    duplicate_group_rows: List[int] = Field(default_factory=list)
    primary_row: Optional[int] = Field(default=None, ge=1)
    notes: Optional[str] = None


class BenchmarkRead(BaseModel):
    id: int
    name: str
    description: Optional[str] = None
    clean_filename: Optional[str] = None
    corrupted_filename: str
    corrupted_dataset_id: Optional[int] = None
    total_rows: int
    total_columns: int
    has_ground_truth: bool
    annotation_summary: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime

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
    analysis_run_id: Optional[int] = None
    cleaned_export_id: Optional[int] = None
    auto_apply_mode: Literal["safe_auto", "approved", "none"] = "safe_auto"
    target_column: Optional[str] = Field(default=None, max_length=255)
    task_type: Literal["auto", "classification", "regression"] = "auto"
    duplicate_columns: Optional[List[str]] = None
    composite_key_columns: Optional[List[str]] = None
    similarity_threshold: float = Field(default=0.85, ge=0.50, le=0.99)


class AgentDetectionMetrics(BaseModel):
    agent_key: str
    label: str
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
    overall: Dict[str, Any] = Field(default_factory=dict)
    agents: Dict[str, AgentDetectionMetrics] = Field(default_factory=dict)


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
    measured_live: bool = True
    total_processing_time_ms: float = 0.0
    total_processing_time_seconds: float = 0.0
    dataset_rows: int = 0
    dataset_columns: int = 0
    total_cells: int = 0
    peak_memory_mb: Optional[float] = None
    errors_detected: int = 0
    corrections_suggested: int = 0
    corrections_applied: int = 0
    throughput_rows_per_sec: Optional[float] = None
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
    before_cleaning: Dict[str, Any] = Field(default_factory=dict)
    after_cleaning: Dict[str, Any] = Field(default_factory=dict)
    comparison: Dict[str, Any] = Field(default_factory=dict)
    overall_improved: Optional[bool] = None
    summary: Optional[str] = None


class EvaluationRunRead(BaseModel):
    id: int
    benchmark_id: Optional[int] = None
    dataset_id: Optional[int] = None
    analysis_run_id: Optional[int] = None
    cleaned_export_id: Optional[int] = None
    dataset_name: str
    dataset_rows: int
    dataset_columns: int
    has_ground_truth: bool
    status: str
    error_message: Optional[str] = None
    detection_metrics: Dict[str, Any] = Field(default_factory=dict)
    correction_metrics: Dict[str, Any] = Field(default_factory=dict)
    preservation_metrics: Dict[str, Any] = Field(default_factory=dict)
    efficiency_metrics: Dict[str, Any] = Field(default_factory=dict)
    model_performance_metrics: Dict[str, Any] = Field(default_factory=dict)
    limitations: List[str] = Field(default_factory=list)
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
