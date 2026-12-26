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


class TextDataset(Base):
    """Uploaded text dataset metadata (TXT, CSV, JSON, JSONL); raw bytes stay immutable on disk."""

    __tablename__ = "text_datasets"
    __table_args__ = (
        Index("ix_text_datasets_user_created", "user_id", "created_at"),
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
    mime_type: Mapped[str] = mapped_column(String(128), nullable=False, default="text/plain")
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)

    detected_encoding: Mapped[str] = mapped_column(String(64), nullable=False, default="utf-8")
    has_bom: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    encoding_issues: Mapped[list] = mapped_column(JSON, nullable=False, default=list)

    available_columns: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    selected_text_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    selected_label_column: Mapped[str | None] = mapped_column(String(255), nullable=True)

    total_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    empty_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    malformed_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    text_stats: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
        nullable=False,
    )

    analysis_runs = relationship(
        "TextAnalysisRun",
        back_populates="text_dataset",
        cascade="all, delete-orphan",
        lazy="select",
    )


class TextAnalysisRun(Base):
    """Stores a multi-agent Text Quality Detection & Correction workflow execution."""

    __tablename__ = "text_analysis_runs"
    __table_args__ = (
        Index("ix_text_runs_user_dataset", "user_id", "text_dataset_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    text_dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("text_datasets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    text_column: Mapped[str] = mapped_column(String(255), nullable=False)
    label_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    config: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    current_stage: Mapped[str] = mapped_column(String(64), nullable=False, default="initializing")
    agent_states: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    summary_report: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    total_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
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

    text_dataset = relationship("TextDataset", back_populates="analysis_runs")
    issues = relationship(
        "TextQualityIssue",
        back_populates="analysis_run",
        cascade="all, delete-orphan",
        lazy="select",
    )
    suggestions = relationship(
        "TextCorrectionSuggestion",
        back_populates="analysis_run",
        cascade="all, delete-orphan",
        lazy="select",
    )
    cleaned_exports = relationship(
        "TextCleanedExport",
        back_populates="analysis_run",
        cascade="all, delete-orphan",
        lazy="select",
    )


class TextQualityIssue(Base):
    """Individual text quality issue detected by one of the 5 Text detection agents."""

    __tablename__ = "text_quality_issues"
    __table_args__ = (
        Index("ix_text_issues_run_cat", "text_analysis_run_id", "issue_category"),
        Index("ix_text_issues_run_agent", "text_analysis_run_id", "agent_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    text_analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("text_analysis_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    text_dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("text_datasets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    agent_name: Mapped[str] = mapped_column(String(64), nullable=False)
    issue_category: Mapped[str] = mapped_column(String(64), nullable=False)
    issue_type: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(24), nullable=False, index=True)

    record_id: Mapped[str] = mapped_column(String(128), nullable=False)
    row_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    field_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    original_text: Mapped[str | None] = mapped_column(Text, nullable=True)

    matched_record_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    matched_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    similarity_score: Mapped[float | None] = mapped_column(Float, nullable=True)

    suggested_correction: Mapped[str | None] = mapped_column(Text, nullable=True)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    details: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    analysis_run = relationship("TextAnalysisRun", back_populates="issues")


class DatasetClassification(Base):
    """Persists async dataset type classification status and result without blocking upload."""

    __tablename__ = "dataset_classifications"
    __table_args__ = (
        Index("ix_dataset_cls_user_sha", "user_id", "content_sha256"),
        Index("ix_dataset_cls_user_status", "user_id", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    pending_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(20), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(128), nullable=False, default="application/octet-stream")
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    stored_raw_filename: Mapped[str] = mapped_column(String(255), nullable=False)

    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    current_stage: Mapped[str] = mapped_column(String(64), nullable=False, default="queued")

    detected_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_ambiguous: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_mixed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    classification_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    supported_types: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    recommended_text_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    recommended_label_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    recommended_image_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    recommended_audio_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    available_columns: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    signals: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    sample_preview: Mapped[list] = mapped_column(JSON, nullable=False, default=list)

    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)

    confirmed_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    confirmed_dataset_id: Mapped[int | None] = mapped_column(Integer, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
        nullable=False,
    )


class TextCorrectionSuggestion(Base):
    """Proposed text correction generated by TextCorrectionAgent requiring approval before apply."""

    __tablename__ = "text_correction_suggestions"
    __table_args__ = (
        Index("ix_text_corr_run_status", "text_analysis_run_id", "status"),
        Index("ix_text_corr_run_cat", "text_analysis_run_id", "issue_category"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    text_analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("text_analysis_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    text_dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("text_datasets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    issue_id: Mapped[int | None] = mapped_column(Integer, nullable=True)

    agent_name: Mapped[str] = mapped_column(String(64), nullable=False, default="Text Correction Agent")
    issue_category: Mapped[str] = mapped_column(String(64), nullable=False)
    issue_type: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(24), nullable=False, default="medium")

    record_id: Mapped[str] = mapped_column(String(128), nullable=False)
    row_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    field_name: Mapped[str | None] = mapped_column(String(255), nullable=True)

    original_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    suggested_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    edited_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    matched_record_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    matched_text: Mapped[str | None] = mapped_column(Text, nullable=True)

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

    analysis_run = relationship("TextAnalysisRun", back_populates="suggestions")
    decisions = relationship(
        "TextCorrectionDecision",
        back_populates="suggestion",
        cascade="all, delete-orphan",
        lazy="select",
    )


class TextCorrectionDecision(Base):
    """Audit trail for approve, reject, apply, and undo decisions on text corrections."""

    __tablename__ = "text_correction_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    suggestion_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("text_correction_suggestions.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    text_analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("text_analysis_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    decision: Mapped[str] = mapped_column(String(24), nullable=False)
    before_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    after_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    decided_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    suggestion = relationship("TextCorrectionSuggestion", back_populates="decisions")


class TextCleanedExport(Base):
    """Separate cleaned text dataset file persisted in original TXT/CSV/JSON/JSONL format."""

    __tablename__ = "text_cleaned_exports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    text_analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("text_analysis_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    text_dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("text_datasets.id", ondelete="CASCADE"),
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
    stored_filename: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    file_type: Mapped[str] = mapped_column(String(20), nullable=False)
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    total_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    applied_corrections_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    applied_suggestion_ids: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    changes_summary: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    is_reverted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    analysis_run = relationship("TextAnalysisRun", back_populates="cleaned_exports")
