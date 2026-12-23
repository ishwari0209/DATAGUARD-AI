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


class AnalysisRun(Base):
    """Represents a multi-agent quality analysis execution for a dataset."""

    __tablename__ = "analysis_runs"
    __table_args__ = (
        Index("ix_analysis_runs_user_dataset", "user_id", "dataset_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("datasets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", index=True
    )
    current_stage: Mapped[str] = mapped_column(
        String(64), nullable=False, default="initializing"
    )
    dataset_version: Mapped[str] = mapped_column(
        String(64), nullable=False, default="v1 (Original)"
    )
    run_mode: Mapped[str] = mapped_column(
        String(32), nullable=False, default="initial_analysis"
    )
    source_export_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    parent_run_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    corrected_cells_history: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    agent_states: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    summary_report: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    total_issues: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    affected_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
        nullable=False,
    )

    dataset = relationship("Dataset", back_populates="analysis_runs")
    findings = relationship(
        "AgentFinding",
        back_populates="analysis_run",
        cascade="all, delete-orphan",
        lazy="select",
    )
    quality_score = relationship(
        "DataQualityScore",
        back_populates="analysis_run",
        cascade="all, delete-orphan",
        uselist=False,
        lazy="select",
    )
    suggestions = relationship(
        "CorrectionSuggestion",
        back_populates="analysis_run",
        cascade="all, delete-orphan",
        lazy="select",
    )
    cleaned_exports = relationship(
        "CleanedDatasetExport",
        back_populates="analysis_run",
        cascade="all, delete-orphan",
        lazy="select",
    )


class AgentFinding(Base):
    """Individual data quality issue or observation detected by a specialized agent."""

    __tablename__ = "agent_findings"
    __table_args__ = (
        Index("ix_agent_findings_run_agent", "analysis_run_id", "agent_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("analysis_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    agent_name: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    issue_type: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(24), index=True, nullable=False)
    column_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    row_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    affected_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    affected_percentage: Mapped[float | None] = mapped_column(Float, nullable=True)
    observed_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    score_or_metric: Mapped[float | None] = mapped_column(Float, nullable=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    recommendation: Mapped[str] = mapped_column(Text, nullable=False)
    details: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    analysis_run = relationship("AnalysisRun", back_populates="findings")


class DataQualityScore(Base):
    """Stores overall and dimensional quality scores (0-100) for an analysis run."""

    __tablename__ = "data_quality_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("analysis_runs.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False,
    )
    overall_score: Mapped[float] = mapped_column(Float, nullable=False)
    completeness_score: Mapped[float] = mapped_column(Float, nullable=False)
    uniqueness_score: Mapped[float] = mapped_column(Float, nullable=False)
    validity_score: Mapped[float] = mapped_column(Float, nullable=False)
    consistency_score: Mapped[float] = mapped_column(Float, nullable=False)
    severity_breakdown: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    formula_notes: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    analysis_run = relationship("AnalysisRun", back_populates="quality_score")


class CorrectionSuggestion(Base):
    """Proposed correction requiring explicit user approval before application."""

    __tablename__ = "correction_suggestions"
    __table_args__ = (
        Index("ix_correction_suggestions_run_status", "analysis_run_id", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("analysis_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("datasets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    agent_source: Mapped[str] = mapped_column(
        String(64), nullable=False, default="data_correction"
    )
    issue_category: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(24), nullable=False)
    target_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    row_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    action_type: Mapped[str] = mapped_column(String(64), nullable=False)
    original_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    proposed_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    strategy: Mapped[str] = mapped_column(String(128), nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    ai_generated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    explanation_source: Mapped[str] = mapped_column(
        String(32), nullable=False, default="Python Rules"
    )
    evidence: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(
        String(24), nullable=False, default="pending", index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    analysis_run = relationship("AnalysisRun", back_populates="suggestions")
    decisions = relationship(
        "CorrectionDecision",
        back_populates="suggestion",
        cascade="all, delete-orphan",
        lazy="select",
    )


class CorrectionDecision(Base):
    """Audit log of explicit user approval/rejection decisions on suggestions."""

    __tablename__ = "correction_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    suggestion_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("correction_suggestions.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("analysis_runs.id", ondelete="CASCADE"),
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
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    decided_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    suggestion = relationship("CorrectionSuggestion", back_populates="decisions")


class CleanedDatasetExport(Base):
    """Separate cleaned dataset file generated after applying user-approved corrections."""

    __tablename__ = "cleaned_dataset_exports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("analysis_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("datasets.id", ondelete="CASCADE"),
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
    total_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    total_columns: Mapped[int] = mapped_column(Integer, nullable=False)
    applied_corrections_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    validation_report: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    analysis_run = relationship("AnalysisRun", back_populates="cleaned_exports")


class DatasetValidationRule(Base):
    """Dataset-scoped validation rules suggested by AI/heuristics or customized by users."""

    __tablename__ = "dataset_validation_rules"
    __table_args__ = (
        Index("ix_dataset_validation_rules_ds_col_type", "dataset_id", "column_name", "rule_type"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("datasets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    column_name: Mapped[str] = mapped_column(String(255), nullable=False)
    rule_type: Mapped[str] = mapped_column(String(32), nullable=False)
    rule_name: Mapped[str] = mapped_column(String(255), nullable=False)
    rule_definition: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    evidence: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.8)
    suggestion_source: Mapped[str] = mapped_column(String(32), nullable=False, default="Python Heuristics")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending", index=True)
    is_edited: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
