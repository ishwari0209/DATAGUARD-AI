from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AnalyzeDatasetRequest(BaseModel):
    """Optional configuration when initiating multi-agent dataset analysis."""

    duplicate_columns: Optional[List[str]] = Field(
        default=None,
        description="Optional column names to check for key-based duplicates.",
    )
    composite_key_columns: Optional[List[str]] = Field(
        default=None,
        description="Optional multi-column composite key list for duplicate detection.",
    )
    similarity_threshold: float = Field(
        default=0.85,
        ge=0.50,
        le=0.99,
        description="RapidFuzz normalized similarity threshold (0.50-0.99) for near-duplicates.",
    )
    anomaly_thresholds: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional adaptive anomaly threshold heuristics (z_score_threshold, modified_z_threshold, iqr_multiplier, etc.).",
    )
    validation_rules: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional configurable invalid-value validation rules (ranges, domain_rules, format_rules, business_rules, reference_lists).",
    )


class AgentStateItem(BaseModel):
    status: str
    message: str = ""
    summary: str = ""
    updated_at: Optional[str] = None


class AnalysisRunRead(BaseModel):
    id: int
    dataset_id: int
    status: str
    current_stage: str
    dataset_version: str = "v1 (Original)"
    run_mode: str = "initial_analysis"
    source_export_id: Optional[int] = None
    parent_run_id: Optional[int] = None
    corrected_cells_history: List[Dict[str, Any]] = Field(default_factory=list)
    agent_states: Dict[str, Any]
    total_issues: int
    affected_rows: int
    error_message: Optional[str] = None
    started_at: datetime
    completed_at: Optional[datetime] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class AnalysisStartResponse(BaseModel):
    message: str
    run: AnalysisRunRead


class AnalysisStatusResponse(BaseModel):
    run_id: int
    dataset_id: int
    status: str
    current_stage: str
    agent_states: Dict[str, Any]
    total_issues: int
    affected_rows: int
    error_message: Optional[str] = None
    started_at: datetime
    completed_at: Optional[datetime] = None


class DataQualityScoreRead(BaseModel):
    overall_score: float
    completeness_score: float
    uniqueness_score: float
    validity_score: float
    consistency_score: float
    severity_breakdown: Dict[str, int]
    formula_notes: str

    model_config = ConfigDict(from_attributes=True)


class AgentFindingRead(BaseModel):
    id: int
    agent_name: str
    issue_type: str
    severity: str
    column_name: Optional[str] = None
    row_number: Optional[int] = None
    affected_count: int
    affected_percentage: Optional[float] = None
    observed_value: Optional[str] = None
    score_or_metric: Optional[float] = None
    title: str
    description: str
    recommendation: str
    details: Dict[str, Any]

    model_config = ConfigDict(from_attributes=True)


class CorrectionEvidence(BaseModel):
    """Structured reasoning and statistical evidence accompanying a correction suggestion."""

    detection_method: str
    rule_applied: str
    reference_values: Dict[str, Any] = Field(default_factory=dict)
    calculation: Optional[str] = None
    explanation: str
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confidence_rationale: Optional[str] = None
    requires_manual_review: bool = True
    explanation_source: Literal["Python Rules", "Gemini AI"] = "Python Rules"
    semantic_type: Optional[str] = None
    method_key: Optional[str] = None
    available_methods: List[Dict[str, str]] = Field(default_factory=list)
    duplicate_type: Optional[str] = None
    group_id: Optional[str] = None
    row_numbers: List[int] = Field(default_factory=list)
    primary_row: Optional[int] = None
    matching_columns: List[str] = Field(default_factory=list)
    matching_values: Dict[str, Any] = Field(default_factory=dict)
    similarity_score: Optional[float] = None
    conflicting_columns: List[str] = Field(default_factory=list)
    conflict_details: Dict[str, Any] = Field(default_factory=dict)
    recommended_action: Optional[str] = None
    available_actions: List[Dict[str, str]] = Field(default_factory=list)
    records: List[Dict[str, Any]] = Field(default_factory=list)
    merged_preview: Optional[Dict[str, Any]] = None
    can_safe_merge: Optional[bool] = None
    selected_method: Optional[str] = None
    distribution_type: Optional[str] = None
    method_selection_reason: Optional[str] = None
    applicable_bounds: Optional[str] = None
    other_methods_flagged: List[str] = Field(default_factory=list)
    low_statistical_confidence: Optional[bool] = None
    validation_category: Optional[str] = None
    expected_constraint: Optional[str] = None
    review_status: Optional[str] = None
    verification_metadata: Optional[Dict[str, Any]] = None


class CorrectionSuggestionRead(BaseModel):
    id: int
    analysis_run_id: int
    dataset_id: int
    agent_source: str
    issue_category: str
    severity: str
    target_column: Optional[str] = None
    row_number: Optional[int] = None
    action_type: str
    original_value: Optional[str] = None
    proposed_value: Optional[str] = None
    strategy: str
    explanation: str
    ai_generated: bool
    explanation_source: str = "Python Rules"
    evidence: Optional[CorrectionEvidence] = None
    status: str
    review_status: Optional[str] = None
    created_at: datetime

    @field_validator("evidence", mode="before")
    @classmethod
    def normalize_empty_evidence(cls, value: Any) -> Any:
        if value is None or value == {}:
            return None
        return value

    @model_validator(mode="after")
    def _populate_review_status(self) -> "CorrectionSuggestionRead":
        ev_status = self.evidence.review_status if self.evidence else None
        if self.review_status is None:
            if self.issue_category == "statistical_anomaly":
                if self.status in ("verified", "verified_legitimate"):
                    self.review_status = "verified_legitimate"
                elif self.status in ("dismissed", "rejected"):
                    self.review_status = "dismissed"
                else:
                    self.review_status = ev_status or self.status
            else:
                self.review_status = ev_status or self.status
        return self

    model_config = ConfigDict(from_attributes=True)


class CorrectionDecisionRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    notes: Optional[str] = Field(default=None, max_length=500)


class BulkCorrectionDecisionRequest(BaseModel):
    suggestion_ids: List[int] = Field(..., min_length=1)
    decision: Literal["approved", "rejected"]
    notes: Optional[str] = Field(default=None, max_length=500)


class CorrectionDecisionResponse(BaseModel):
    message: str
    suggestion: CorrectionSuggestionRead


class BulkDecisionResponse(BaseModel):
    message: str
    updated_count: int
    suggestions: List[CorrectionSuggestionRead]


class ChangeMissingMethodRequest(BaseModel):
    column_name: str = Field(..., min_length=1, max_length=255)
    method_key: str = Field(..., min_length=1, max_length=64)


class ChangeMissingMethodResponse(BaseModel):
    message: str
    column_name: str
    method_key: str
    strategy: str
    updated_count: int
    suggestions: List[CorrectionSuggestionRead]


class RescanDuplicatesRequest(BaseModel):
    key_columns: Optional[List[str]] = None
    composite_key_columns: Optional[List[str]] = None
    similarity_threshold: float = Field(default=0.85, ge=0.50, le=0.99)


class DuplicateGroupActionRequest(BaseModel):
    action: Literal[
        "keep_one_remove_duplicates",
        "merge_records",
        "keep_all",
        "mark_not_duplicate",
        "manual_review",
    ]
    primary_row: Optional[int] = Field(default=None, ge=1)
    notes: Optional[str] = Field(default=None, max_length=500)


class DuplicateGroupActionResponse(BaseModel):
    message: str
    group_id: str
    action: str
    suggestion: CorrectionSuggestionRead


class DuplicateRescanResponse(BaseModel):
    message: str
    duplicate_overview: Dict[str, Any]
    suggestions: List[CorrectionSuggestionRead]


class RescanAnomaliesRequest(BaseModel):
    symmetric_skew_max: float = Field(default=0.5, ge=0.05, le=2.0)
    strong_skew_min: float = Field(default=1.0, ge=0.3, le=5.0)
    heavy_tail_kurtosis_min: float = Field(default=2.0, ge=0.5, le=20.0)
    z_score_threshold: float = Field(default=3.0, ge=1.5, le=6.0)
    modified_z_threshold: float = Field(default=3.5, ge=1.5, le=8.0)
    iqr_multiplier: float = Field(default=1.5, ge=0.5, le=5.0)
    contamination: Optional[str] = Field(default=None, max_length=16)


class AnomalyRescanResponse(BaseModel):
    message: str
    anomaly_overview: Dict[str, Any]
    anomaly_model_config: Dict[str, Any]
    suggestions: List[CorrectionSuggestionRead]


class AnomalyActionRequest(BaseModel):
    action: Literal[
        "verify_keep",
        "dismiss",
        "propose_correction",
        "approve_correction",
    ]
    replacement_value: Optional[str] = Field(default=None, max_length=255)
    notes: Optional[str] = Field(default=None, max_length=500)


class AnomalyActionResponse(BaseModel):
    message: str
    suggestion: CorrectionSuggestionRead


class AnomalyApplyResponse(BaseModel):
    message: str
    suggestion: CorrectionSuggestionRead
    cleaned_export: "CleanedExportRead"


class AnomalyBulkActionRequest(BaseModel):
    suggestion_ids: List[int] = Field(..., min_length=1)
    action: Literal["verify_keep", "dismiss"]
    notes: Optional[str] = Field(default=None, max_length=500)


class AnomalyBulkItemResult(BaseModel):
    suggestion_id: int
    success: bool
    status: Optional[str] = None
    message: str
    error: Optional[str] = None


class AnomalyBulkActionResponse(BaseModel):
    message: str
    action: str
    succeeded_count: int
    failed_count: int
    results: List[AnomalyBulkItemResult]
    suggestions: List[CorrectionSuggestionRead]


class RescanInvalidValuesRequest(BaseModel):
    validation_rules: Dict[str, Any] = Field(default_factory=dict)


class InvalidValuesRescanResponse(BaseModel):
    message: str
    invalid_overview: Dict[str, Any]
    suggestions: List[CorrectionSuggestionRead]


class InvalidValueSuggestionOption(BaseModel):
    option_id: str
    proposed_value: str
    target_column: Optional[str] = None
    action_type: Literal["replace_value", "set_missing"] = "replace_value"
    reason: str
    evidence: str
    source_type: Literal[
        "Verified Reference",
        "Dataset Evidence",
        "Deterministic Inference",
        "LLM Suggestion",
    ]
    trust_tier: Literal["verified", "evidence_supported", "inferred"]
    is_verified: bool = False
    confidence: float = Field(ge=0.0, le=1.0)
    calculation: Optional[str] = None


class InvalidValueEditSuggestionsResponse(BaseModel):
    suggestion_id: int
    column_name: str
    row_number: int
    original_value: str
    validation_category: str
    validation_rule: str
    expected_constraint: str = ""
    has_verified_suggestion: bool = False
    fallback_message: Optional[str] = None
    ai_status: str = "not_configured"
    suggestions: List[InvalidValueSuggestionOption] = Field(default_factory=list)
    allowed_categories: List[str] = Field(default_factory=list)
    row_context: Dict[str, Any] = Field(default_factory=dict)


class InvalidValueActionRequest(BaseModel):
    action: Literal[
        "replace_value",
        "propose_correction",
        "approve_correction",
        "set_missing",
        "remove_record",
        "manual_review",
        "reject",
    ]
    custom_value: Optional[str] = Field(default=None, max_length=500)
    target_column_override: Optional[str] = Field(default=None, max_length=255)
    suggestion_source: Optional[str] = Field(default=None, max_length=64)
    trust_tier: Optional[Literal["verified", "evidence_supported", "inferred", "manual"]] = None
    selected_reason: Optional[str] = Field(default=None, max_length=500)
    notes: Optional[str] = Field(default=None, max_length=500)


class InvalidValueActionResponse(BaseModel):
    message: str
    suggestion: CorrectionSuggestionRead


class DatasetColumnProfileItem(BaseModel):
    name: str
    dtype: str
    pandas_dtype: str
    semantic_type: str
    missing_count: int = 0
    unique_count: int = 0
    sample_values: List[str] = Field(default_factory=list)


class DatasetColumnsResponse(BaseModel):
    dataset_id: int
    filename: str
    columns: List[DatasetColumnProfileItem]


class DatasetValidationRuleRead(BaseModel):
    id: int
    dataset_id: int
    column_name: str
    rule_type: str
    rule_name: str
    rule_definition: Dict[str, Any]
    explanation: str
    evidence: Dict[str, Any] = Field(default_factory=dict)
    confidence: float
    suggestion_source: str
    status: str
    is_edited: bool
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ValidationRuleCreateRequest(BaseModel):
    column_name: str = Field(..., min_length=1, max_length=255)
    rule_type: Literal["range", "format", "domain", "reference", "business_rule", "cross_column"]
    rule_name: Optional[str] = Field(default=None, max_length=255)
    rule_definition: Dict[str, Any] = Field(default_factory=dict)
    explanation: Optional[str] = Field(default=None, max_length=1000)
    status: Literal["approved", "pending"] = "approved"


class ValidationRuleUpdateRequest(BaseModel):
    status: Optional[Literal["pending", "approved", "rejected", "disabled"]] = None
    rule_name: Optional[str] = Field(default=None, max_length=255)
    rule_definition: Optional[Dict[str, Any]] = None
    explanation: Optional[str] = Field(default=None, max_length=1000)


class ValidationRulesResponse(BaseModel):
    dataset_id: int
    filename: str
    available_columns: List[DatasetColumnProfileItem] = Field(default_factory=list)
    rules: List[DatasetValidationRuleRead] = Field(default_factory=list)
    compiled_validation_rules: Dict[str, Any] = Field(default_factory=dict)
    ai_status: str = "not_configured"
    message: Optional[str] = None


class CleanedExportRead(BaseModel):
    id: int
    analysis_run_id: int
    dataset_id: int
    filename: str
    file_type: str
    file_size: int
    total_rows: int
    total_columns: int
    applied_corrections_count: int
    validation_report: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ApplyCorrectionsRequest(BaseModel):
    include_anomaly_reviews: bool = False


class ApplyCorrectionsResponse(BaseModel):
    message: str
    cleaned_export: CleanedExportRead


class CategoryStatusCounts(BaseModel):
    total: int = 0
    actionable: int = 0
    pending: int = 0
    correction_proposed: int = 0
    approved: int = 0
    applied: int = 0
    rejected: int = 0
    dismissed: int = 0
    verified: int = 0


class AnalysisResultsResponse(BaseModel):
    run: AnalysisRunRead
    dataset_filename: str
    dataset_rows: int
    dataset_columns: int
    quality_score: Optional[DataQualityScoreRead] = None
    findings: List[AgentFindingRead]
    suggestions: List[CorrectionSuggestionRead]
    suggestion_counts: Dict[str, CategoryStatusCounts] = Field(default_factory=dict)
    summary_report: Dict[str, Any]
    cleaned_exports: List[CleanedExportRead] = []
