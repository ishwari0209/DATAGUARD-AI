"""SQLAlchemy models for the Conversational Data Quality Management Pipeline."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


class ConversationDataset(Base):
    """Uploaded conversational dataset metadata (CSV, XLSX, JSON, JSONL); raw bytes stay immutable."""

    __tablename__ = "conversation_datasets"
    __table_args__ = (
        Index("ix_conv_datasets_user_created", "user_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    filename: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    stored_filename: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    file_type: Mapped[str] = mapped_column(String(20), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(128), nullable=False, default="text/csv")
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)

    detected_encoding: Mapped[str] = mapped_column(String(64), nullable=False, default="utf-8")
    has_bom: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    encoding_issues: Mapped[list] = mapped_column(JSON, nullable=False, default=list)

    available_columns: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    selected_conversation_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    selected_turn_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    selected_speaker_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    selected_message_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    selected_timestamp_column: Mapped[str | None] = mapped_column(String(255), nullable=True)

    total_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_conversations: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    empty_messages: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    malformed_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    conversation_stats: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
        nullable=False,
    )

    analysis_runs = relationship(
        "ConversationAnalysisRun",
        back_populates="conversation_dataset",
        cascade="all, delete-orphan",
        lazy="select",
    )


class ConversationAnalysisRun(Base):
    """Stores a multi-agent Conversational Quality Detection, Correction & DQS run."""

    __tablename__ = "conversation_analysis_runs"
    __table_args__ = (
        Index("ix_conv_runs_user_dataset", "user_id", "conversation_dataset_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    conversation_dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("conversation_datasets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )

    conversation_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    turn_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    speaker_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    message_column: Mapped[str] = mapped_column(String(255), nullable=False)
    timestamp_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    config: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    current_stage: Mapped[str] = mapped_column(String(64), nullable=False, default="initializing")
    agent_states: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    summary_report: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    total_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_conversations: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_issues: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
        nullable=False,
    )

    conversation_dataset = relationship("ConversationDataset", back_populates="analysis_runs")
    issues = relationship(
        "ConversationQualityIssue",
        back_populates="analysis_run",
        cascade="all, delete-orphan",
        lazy="select",
    )
    suggestions = relationship(
        "ConversationCorrectionSuggestion",
        back_populates="analysis_run",
        cascade="all, delete-orphan",
        lazy="select",
    )
    cleaned_exports = relationship(
        "ConversationCleanedExport",
        back_populates="analysis_run",
        cascade="all, delete-orphan",
        lazy="select",
    )


class ConversationQualityIssue(Base):
    """Individual conversational quality issue detected by reused Text or Conversation agents."""

    __tablename__ = "conversation_quality_issues"
    __table_args__ = (
        Index("ix_conv_issues_run_cat", "conversation_analysis_run_id", "issue_category"),
        Index("ix_conv_issues_run_agent", "conversation_analysis_run_id", "agent_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    conversation_analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("conversation_analysis_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    conversation_dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("conversation_datasets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    agent_name: Mapped[str] = mapped_column(String(80), nullable=False)
    issue_category: Mapped[str] = mapped_column(String(64), nullable=False)
    issue_type: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(24), nullable=False, index=True)

    conversation_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    record_id: Mapped[str] = mapped_column(String(128), nullable=False)
    row_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    turn_number: Mapped[str | None] = mapped_column(String(64), nullable=True)
    speaker_role: Mapped[str | None] = mapped_column(String(128), nullable=True)
    field_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    original_value: Mapped[str | None] = mapped_column(Text, nullable=True)

    matched_record_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    matched_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    similarity_score: Mapped[float | None] = mapped_column(Float, nullable=True)

    suggested_correction: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.75)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    evidence: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    details: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    analysis_run = relationship("ConversationAnalysisRun", back_populates="issues")


class ConversationCorrectionSuggestion(Base):
    """Explainable correction proposal for conversational issues requiring review/approval."""

    __tablename__ = "conversation_correction_suggestions"
    __table_args__ = (
        Index("ix_conv_corr_run_status", "conversation_analysis_run_id", "status"),
        Index("ix_conv_corr_run_cat", "conversation_analysis_run_id", "issue_category"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    conversation_analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("conversation_analysis_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    conversation_dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("conversation_datasets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    issue_id: Mapped[int | None] = mapped_column(Integer, nullable=True)

    agent_name: Mapped[str] = mapped_column(String(80), nullable=False, default="Conversational Supervisor Agent")
    issue_category: Mapped[str] = mapped_column(String(64), nullable=False)
    issue_type: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(24), nullable=False, default="medium")

    conversation_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    record_id: Mapped[str] = mapped_column(String(128), nullable=False)
    row_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    field_name: Mapped[str | None] = mapped_column(String(255), nullable=True)

    original_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    suggested_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    edited_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    matched_record_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    matched_value: Mapped[str | None] = mapped_column(Text, nullable=True)

    recommended_action: Mapped[str] = mapped_column(String(64), nullable=False)
    reasoning: Mapped[str] = mapped_column(Text, nullable=False)
    evidence: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.75)
    requires_manual_review: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending", index=True)
    applied_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    analysis_run = relationship("ConversationAnalysisRun", back_populates="suggestions")
    decisions = relationship(
        "ConversationCorrectionDecision",
        back_populates="suggestion",
        cascade="all, delete-orphan",
        lazy="select",
    )


class ConversationCorrectionDecision(Base):
    """Audit trail for approve, reject, edit, skip, apply, and undo decisions."""

    __tablename__ = "conversation_correction_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    suggestion_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("conversation_correction_suggestions.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    conversation_analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("conversation_analysis_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    decision: Mapped[str] = mapped_column(String(32), nullable=False)
    before_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    after_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    decided_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    suggestion = relationship("ConversationCorrectionSuggestion", back_populates="decisions")


class ConversationCleanedExport(Base):
    """Separate cleaned conversational dataset file persisted in CSV/XLSX/JSON/JSONL format."""

    __tablename__ = "conversation_cleaned_exports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    conversation_analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("conversation_analysis_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    conversation_dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("conversation_datasets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(20), nullable=False)
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    total_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_conversations: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    removed_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    applied_corrections_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    applied_suggestion_ids: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    changes_summary: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    is_reverted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    analysis_run = relationship("ConversationAnalysisRun", back_populates="cleaned_exports")
