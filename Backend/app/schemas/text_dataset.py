from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class TextStatsResponse(BaseModel):
    total_characters: int = 0
    total_words: int = 0
    avg_words_per_record: float = 0.0
    min_length: int = 0
    max_length: int = 0
    empty_records: int = 0
    non_empty_records: int = 0
    malformed_records: int = 0


class TextRecordPreview(BaseModel):
    record_id: str
    row_number: int
    field_name: str
    original_text: Optional[str] = None
    label: Optional[str] = None
    char_count: int = 0
    word_count: int = 0
    is_empty: bool = False
    is_missing: bool = False
    is_malformed: bool = False
    raw_record: Dict[str, Any] = Field(default_factory=dict)


class TextDatasetResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    filename: str
    file_type: str
    mime_type: str
    file_size: int
    detected_encoding: str
    has_bom: bool
    encoding_issues: List[Dict[str, Any]] = Field(default_factory=list)
    available_columns: List[str] = Field(default_factory=list)
    selected_text_column: Optional[str] = None
    selected_label_column: Optional[str] = None
    total_records: int
    empty_records: int
    malformed_records: int
    text_stats: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    latest_run_id: Optional[int] = None
    latest_run_status: Optional[str] = None


class TextDatasetListResponse(BaseModel):
    datasets: List[TextDatasetResponse]
    total: int


class TextDatasetPreviewResponse(BaseModel):
    dataset: TextDatasetResponse
    stats: TextStatsResponse
    sample_records: List[TextRecordPreview]
    malformed_samples: List[Dict[str, Any]] = Field(default_factory=list)


class TextPreprocessResponse(BaseModel):
    dataset: TextDatasetResponse
    stats: TextStatsResponse
    detected_encoding: str
    has_bom: bool
    encoding_issues: List[Dict[str, Any]] = Field(default_factory=list)
    sample_records: List[TextRecordPreview]
    malformed_records: List[Dict[str, Any]] = Field(default_factory=list)


class TextColumnConfigRequest(BaseModel):
    selected_text_column: Optional[str] = Field(default=None, max_length=255)
    selected_label_column: Optional[str] = Field(default=None, max_length=255)


class TextAnalysisConfigRequest(BaseModel):
    text_column: Optional[str] = Field(default=None, max_length=255)
    label_column: Optional[str] = Field(default=None, max_length=255)
    valid_labels: List[str] = Field(default_factory=list)
    semantic_threshold: float = Field(default=0.82, ge=0.5, le=0.99)
    enable_semantic_duplicates: bool = True
    normalize_ignore_case: bool = True
    normalize_strip_whitespace: bool = True
    normalize_collapse_whitespace: bool = True
    normalize_strip_punctuation: bool = False
    language: str = Field(default="en", min_length=2, max_length=16)
    min_length_threshold: int = Field(default=3, ge=0, le=1000)
    max_length_threshold: int = Field(default=5000, ge=10, le=100000)


class TextAnalysisRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    text_dataset_id: int
    user_id: int
    text_column: str
    label_column: Optional[str] = None
    config: Dict[str, Any] = Field(default_factory=dict)
    status: str
    current_stage: str
    agent_states: Dict[str, Any] = Field(default_factory=dict)
    summary_report: Dict[str, Any] = Field(default_factory=dict)
    total_records: int
    total_issues: int
    error_message: Optional[str] = None
    started_at: datetime
    completed_at: Optional[datetime] = None
    created_at: datetime


class TextQualityIssueResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    text_analysis_run_id: int
    text_dataset_id: int
    agent_name: str
    issue_category: str
    issue_type: str
    severity: str
    record_id: str
    row_number: Optional[int] = None
    field_name: Optional[str] = None
    original_text: Optional[str] = None
    matched_record_id: Optional[str] = None
    matched_text: Optional[str] = None
    similarity_score: Optional[float] = None
    suggested_correction: Optional[str] = None
    explanation: str
    details: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class TextCorrectionSuggestionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    text_analysis_run_id: int
    text_dataset_id: int
    issue_id: Optional[int] = None
    agent_name: str
    issue_category: str
    issue_type: str
    severity: str
    record_id: str
    row_number: Optional[int] = None
    field_name: Optional[str] = None
    original_text: Optional[str] = None
    suggested_text: Optional[str] = None
    edited_text: Optional[str] = None
    matched_record_id: Optional[str] = None
    matched_text: Optional[str] = None
    recommended_action: str
    reasoning: str
    evidence: Dict[str, Any] = Field(default_factory=dict)
    confidence: float
    requires_manual_review: bool
    status: str
    applied_at: Optional[datetime] = None
    created_at: datetime


class TextCorrectionDecisionRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    selected_action: Optional[
        Literal[
            "delete_row",
            "fill_missing_text",
            "keep_original_delete_copy",
            "keep_both",
            "keep_one",
            "delete_copies",
            "delete_both",
        ]
    ] = None
    retained_record_id: Optional[str] = Field(default=None, max_length=128)
    retained_row_number: Optional[int] = Field(default=None, ge=1)
    confirm_destructive: bool = False
    edited_text: Optional[str] = None
    notes: Optional[str] = Field(default=None, max_length=1000)


class TextCorrectionDecisionResponse(BaseModel):
    message: str
    suggestion: TextCorrectionSuggestionResponse


class TextBulkDecisionRequest(BaseModel):
    suggestion_ids: List[int] = Field(..., min_length=1)
    decision: Literal["approved", "rejected"]
    notes: Optional[str] = Field(default=None, max_length=1000)


class TextBulkDecisionResponse(BaseModel):
    message: str
    updated_count: int
    skipped_manual_review_ids: List[int] = Field(default_factory=list)
    suggestions: List[TextCorrectionSuggestionResponse]


class TextCleanedExportResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    text_analysis_run_id: int
    text_dataset_id: int
    user_id: int
    filename: str
    file_type: str
    file_size: int
    total_records: int
    applied_corrections_count: int
    applied_suggestion_ids: List[int] = Field(default_factory=list)
    changes_summary: List[Dict[str, Any]] = Field(default_factory=list)
    is_reverted: bool
    created_at: datetime


class TextApplyCorrectionsResponse(BaseModel):
    message: str
    applied_count: int
    cleaned_export: TextCleanedExportResponse
    suggestions: List[TextCorrectionSuggestionResponse]
    quality_evaluation: Optional[Dict[str, Any]] = None


class TextUndoRequest(BaseModel):
    export_id: Optional[int] = None
    suggestion_id: Optional[int] = None
    target_status: Literal["approved", "pending"] = "pending"
    notes: Optional[str] = Field(default=None, max_length=1000)


class TextUndoResponse(BaseModel):
    message: str
    reverted_count: int
    reverted_suggestion_ids: List[int] = Field(default_factory=list)
    active_export: Optional[TextCleanedExportResponse] = None
    suggestions: List[TextCorrectionSuggestionResponse]
    quality_evaluation: Optional[Dict[str, Any]] = None


class TextCorrectionDecisionLogRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    suggestion_id: int
    text_analysis_run_id: int
    decision: str
    before_value: Optional[str] = None
    after_value: Optional[str] = None
    notes: Optional[str] = None
    decided_at: datetime


class TextCorrectionHistoryResponse(BaseModel):
    run_id: int
    history_batches: List[Dict[str, Any]] = Field(default_factory=list)
    decision_logs: List[TextCorrectionDecisionLogRead] = Field(default_factory=list)
    cleaned_exports: List[TextCleanedExportResponse] = Field(default_factory=list)


class TextAnalysisResultsResponse(BaseModel):
    run: TextAnalysisRunResponse
    dataset: TextDatasetResponse
    overview: Dict[str, Any]
    issues: List[TextQualityIssueResponse]
    total_filtered_issues: int
    page: int
    page_size: int
    total_pages: int
    suggestions: List[TextCorrectionSuggestionResponse] = Field(default_factory=list)
    suggestion_counts: Dict[str, int] = Field(default_factory=dict)
    cleaned_exports: List[TextCleanedExportResponse] = Field(default_factory=list)
    quality_evaluation: Optional[Dict[str, Any]] = None


class TextDatasetDeleteResponse(BaseModel):
    message: str
    dataset_id: int
