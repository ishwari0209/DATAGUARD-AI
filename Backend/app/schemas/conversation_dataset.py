"""Pydantic schemas for Conversational Data Quality Management Pipeline."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ConversationStatsResponse(BaseModel):
    total_records: int = 0
    total_conversations: int = 0
    avg_turns_per_conversation: float = 0.0
    min_turns_per_conversation: int = 0
    max_turns_per_conversation: int = 0
    empty_messages: int = 0
    missing_conversation_ids: int = 0
    missing_turn_numbers: int = 0
    missing_timestamps: int = 0
    malformed_records: int = 0
    speaker_roles: Dict[str, int] = Field(default_factory=dict)


class ConversationRecordPreview(BaseModel):
    record_id: str
    row_number: int
    conversation_id: Optional[str] = None
    turn_number: Optional[str] = None
    speaker_role: Optional[str] = None
    message: Optional[str] = None
    timestamp: Optional[str] = None
    is_empty_message: bool = False
    is_malformed: bool = False
    raw_record: Dict[str, Any] = Field(default_factory=dict)


class ConversationDatasetResponse(BaseModel):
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
    selected_conversation_column: Optional[str] = None
    selected_turn_column: Optional[str] = None
    selected_speaker_column: Optional[str] = None
    selected_message_column: Optional[str] = None
    selected_timestamp_column: Optional[str] = None
    total_records: int
    total_conversations: int
    empty_messages: int
    malformed_records: int
    conversation_stats: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    latest_run_id: Optional[int] = None
    latest_run_status: Optional[str] = None


class ConversationDatasetListResponse(BaseModel):
    datasets: List[ConversationDatasetResponse]
    total: int


class ConversationDatasetPreviewResponse(BaseModel):
    dataset: ConversationDatasetResponse
    stats: ConversationStatsResponse
    sample_records: List[ConversationRecordPreview]
    malformed_samples: List[Dict[str, Any]] = Field(default_factory=list)


class ConversationColumnConfigRequest(BaseModel):
    selected_conversation_column: Optional[str] = Field(default=None, max_length=255)
    selected_turn_column: Optional[str] = Field(default=None, max_length=255)
    selected_speaker_column: Optional[str] = Field(default=None, max_length=255)
    selected_message_column: Optional[str] = Field(default=None, max_length=255)
    selected_timestamp_column: Optional[str] = Field(default=None, max_length=255)


class ConversationAnalysisConfigRequest(BaseModel):
    conversation_column: Optional[str] = Field(default=None, max_length=255)
    turn_column: Optional[str] = Field(default=None, max_length=255)
    speaker_column: Optional[str] = Field(default=None, max_length=255)
    message_column: Optional[str] = Field(default=None, max_length=255)
    timestamp_column: Optional[str] = Field(default=None, max_length=255)
    valid_roles: List[str] = Field(default_factory=list)
    expected_turn_step: int = Field(default=1, ge=1, le=10)
    enforce_turn_alternation: bool = False
    semantic_threshold: float = Field(default=0.84, ge=0.5, le=0.99)
    enable_semantic_duplicates: bool = True
    language: str = Field(default="en", min_length=2, max_length=16)


class ConversationAnalysisRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    conversation_dataset_id: int
    user_id: int
    conversation_column: Optional[str] = None
    turn_column: Optional[str] = None
    speaker_column: Optional[str] = None
    message_column: str
    timestamp_column: Optional[str] = None
    config: Dict[str, Any] = Field(default_factory=dict)
    status: str
    current_stage: str
    agent_states: Dict[str, Any] = Field(default_factory=dict)
    summary_report: Dict[str, Any] = Field(default_factory=dict)
    total_records: int
    total_conversations: int
    total_issues: int
    error_message: Optional[str] = None
    started_at: datetime
    completed_at: Optional[datetime] = None
    created_at: datetime


class ConversationQualityIssueResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    conversation_analysis_run_id: int
    conversation_dataset_id: int
    agent_name: str
    issue_category: str
    issue_type: str
    severity: str
    conversation_id: Optional[str] = None
    record_id: str
    row_number: Optional[int] = None
    turn_number: Optional[str] = None
    speaker_role: Optional[str] = None
    field_name: Optional[str] = None
    original_value: Optional[str] = None
    matched_record_id: Optional[str] = None
    matched_value: Optional[str] = None
    similarity_score: Optional[float] = None
    suggested_correction: Optional[str] = None
    confidence: float
    explanation: str
    evidence: Dict[str, Any] = Field(default_factory=dict)
    details: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class ConversationCorrectionSuggestionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    conversation_analysis_run_id: int
    conversation_dataset_id: int
    issue_id: Optional[int] = None
    agent_name: str
    issue_category: str
    issue_type: str
    severity: str
    conversation_id: Optional[str] = None
    record_id: str
    row_number: Optional[int] = None
    field_name: Optional[str] = None
    original_value: Optional[str] = None
    suggested_value: Optional[str] = None
    edited_value: Optional[str] = None
    matched_record_id: Optional[str] = None
    matched_value: Optional[str] = None
    recommended_action: str
    reasoning: str
    evidence: Dict[str, Any] = Field(default_factory=dict)
    confidence: float
    requires_manual_review: bool
    status: str
    applied_at: Optional[datetime] = None
    created_at: datetime


class ConversationCorrectionDecisionRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    selected_action: Optional[
        Literal[
            "edit_value",
            "fill_missing_value",
            "renumber_turn",
            "normalize_role",
            "normalize_timestamp",
            "keep_both",
            "keep_one",
            "delete_copies",
            "skip_record",
            "remove_row",
            "manual_review",
        ]
    ] = None
    edited_value: Optional[str] = None
    retained_record_id: Optional[str] = Field(default=None, max_length=128)
    retained_row_number: Optional[int] = Field(default=None, ge=1)
    confirm_destructive: bool = False
    notes: Optional[str] = Field(default=None, max_length=1000)


class ConversationCorrectionDecisionResponse(BaseModel):
    message: str
    suggestion: ConversationCorrectionSuggestionResponse


class ConversationBulkDecisionRequest(BaseModel):
    suggestion_ids: List[int] = Field(..., min_length=1)
    decision: Literal["approved", "rejected"]
    notes: Optional[str] = Field(default=None, max_length=1000)


class ConversationBulkDecisionResponse(BaseModel):
    message: str
    updated_count: int
    skipped_manual_review_ids: List[int] = Field(default_factory=list)
    suggestions: List[ConversationCorrectionSuggestionResponse]


class ConversationCleanedExportResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    conversation_analysis_run_id: int
    conversation_dataset_id: int
    user_id: int
    filename: str
    file_type: str
    file_size: int
    total_records: int
    total_conversations: int
    removed_count: int
    applied_corrections_count: int
    applied_suggestion_ids: List[int] = Field(default_factory=list)
    changes_summary: List[Dict[str, Any]] = Field(default_factory=list)
    is_reverted: bool
    created_at: datetime


class ConversationApplyCorrectionsResponse(BaseModel):
    message: str
    applied_count: int
    cleaned_export: ConversationCleanedExportResponse
    suggestions: List[ConversationCorrectionSuggestionResponse]
    quality_evaluation: Optional[Dict[str, Any]] = None


class ConversationUndoRequest(BaseModel):
    export_id: Optional[int] = None
    suggestion_id: Optional[int] = None
    target_status: Literal["approved", "pending"] = "pending"
    notes: Optional[str] = Field(default=None, max_length=1000)


class ConversationUndoResponse(BaseModel):
    message: str
    reverted_count: int
    reverted_suggestion_ids: List[int] = Field(default_factory=list)
    active_export: Optional[ConversationCleanedExportResponse] = None
    suggestions: List[ConversationCorrectionSuggestionResponse]
    quality_evaluation: Optional[Dict[str, Any]] = None


class ConversationCorrectionDecisionLogRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    suggestion_id: int
    conversation_analysis_run_id: int
    decision: str
    before_value: Optional[str] = None
    after_value: Optional[str] = None
    notes: Optional[str] = None
    decided_at: datetime


class ConversationCorrectionHistoryResponse(BaseModel):
    run_id: int
    history_batches: List[Dict[str, Any]] = Field(default_factory=list)
    decision_logs: List[ConversationCorrectionDecisionLogRead] = Field(default_factory=list)
    cleaned_exports: List[ConversationCleanedExportResponse] = Field(default_factory=list)


class ConversationAnalysisResultsResponse(BaseModel):
    run: ConversationAnalysisRunResponse
    dataset: ConversationDatasetResponse
    overview: Dict[str, Any]
    issues: List[ConversationQualityIssueResponse]
    total_filtered_issues: int
    page: int
    page_size: int
    total_pages: int
    suggestions: List[ConversationCorrectionSuggestionResponse] = Field(default_factory=list)
    suggestion_counts: Dict[str, int] = Field(default_factory=dict)
    cleaned_exports: List[ConversationCleanedExportResponse] = Field(default_factory=list)
    quality_evaluation: Optional[Dict[str, Any]] = None
    reused_text_agents: List[str] = Field(default_factory=list)
    new_conversation_agents: List[str] = Field(default_factory=list)
