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


class AudioDataset(Base):
    """Uploaded Audio-only or Audio-Multimodal dataset metadata; raw files stay immutable on disk."""

    __tablename__ = "audio_datasets"
    __table_args__ = (
        Index("ix_audio_datasets_user_created", "user_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    filename: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    stored_bundle_id: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, default="zip")
    dataset_mode: Mapped[str] = mapped_column(String(24), nullable=False, default="audio")  # audio | multimodal
    file_type: Mapped[str] = mapped_column(String(20), nullable=False, default="zip")
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)

    total_audio_files: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    corrupted_audio_files: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    missing_audio_files: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    available_columns: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    selected_audio_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    selected_transcript_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    selected_speaker_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    selected_label_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    selected_image_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    metadata_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    metadata_file_type: Mapped[str | None] = mapped_column(String(20), nullable=True)
    audio_stats: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
        nullable=False,
    )

    records = relationship(
        "AudioRecord",
        back_populates="audio_dataset",
        cascade="all, delete-orphan",
        lazy="select",
    )
    analysis_runs = relationship(
        "AudioAnalysisRun",
        back_populates="audio_dataset",
        cascade="all, delete-orphan",
        lazy="select",
    )


class AudioRecord(Base):
    """Persisted preprocessed audio recording & optional multimodal/transcript catalog per record."""

    __tablename__ = "audio_records"
    __table_args__ = (
        Index("ix_audio_records_ds_row", "audio_dataset_id", "row_number"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    audio_dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("audio_datasets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    record_id: Mapped[str] = mapped_column(String(128), nullable=False)
    row_number: Mapped[int] = mapped_column(Integer, nullable=False)
    relative_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    fetch_status: Mapped[str | None] = mapped_column(String(48), nullable=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)

    audio_exists: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    is_readable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    is_corrupted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)

    sha256_hash: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    audio_fingerprint: Mapped[str | None] = mapped_column(String(128), nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    sample_rate: Mapped[int | None] = mapped_column(Integer, nullable=True)
    channels: Mapped[int | None] = mapped_column(Integer, nullable=True)
    bit_depth: Mapped[int | None] = mapped_column(Integer, nullable=True)
    detected_format: Mapped[str | None] = mapped_column(String(32), nullable=True)
    declared_extension: Mapped[str | None] = mapped_column(String(32), nullable=True)
    codec_info: Mapped[str | None] = mapped_column(String(128), nullable=True)

    peak_amplitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    rms_volume_db: Mapped[float | None] = mapped_column(Float, nullable=True)
    silence_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    clipping_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    noise_floor_db: Mapped[float | None] = mapped_column(Float, nullable=True)
    waveform_peaks: Mapped[list] = mapped_column(JSON, nullable=False, default=list)

    transcript: Mapped[str | None] = mapped_column(Text, nullable=True)
    has_transcript_field: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    speaker_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    label: Mapped[str | None] = mapped_column(String(255), nullable=True)
    has_label_field: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    error_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_record: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    quality_metrics: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    folder_label: Mapped[str | None] = mapped_column(String(255), nullable=True)

    audio_dataset = relationship("AudioDataset", back_populates="records")


class AudioAnalysisRun(Base):
    """Multi-agent Audio / Audio-Multimodal quality detection and correction execution run."""

    __tablename__ = "audio_analysis_runs"
    __table_args__ = (
        Index("ix_audio_runs_user_dataset", "user_id", "audio_dataset_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    audio_dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("audio_datasets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    dataset_mode: Mapped[str] = mapped_column(String(24), nullable=False, default="audio")
    audio_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    transcript_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    speaker_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    label_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    config: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    current_stage: Mapped[str] = mapped_column(String(64), nullable=False, default="initializing")
    agent_states: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    summary_report: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    total_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_audio_files: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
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

    audio_dataset = relationship("AudioDataset", back_populates="analysis_runs")
    issues = relationship(
        "AudioQualityIssue",
        back_populates="analysis_run",
        cascade="all, delete-orphan",
        lazy="select",
    )
    suggestions = relationship(
        "AudioCorrectionSuggestion",
        back_populates="analysis_run",
        cascade="all, delete-orphan",
        lazy="select",
    )
    cleaned_exports = relationship(
        "AudioCleanedExport",
        back_populates="analysis_run",
        cascade="all, delete-orphan",
        lazy="select",
    )


class AudioQualityIssue(Base):
    """Individual audio or multimodal quality issue detected by specialized agents."""

    __tablename__ = "audio_quality_issues"
    __table_args__ = (
        Index("ix_audio_issues_run_cat", "audio_analysis_run_id", "issue_category"),
        Index("ix_audio_issues_run_agent", "audio_analysis_run_id", "agent_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    audio_analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("audio_analysis_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    audio_dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("audio_datasets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    agent_name: Mapped[str] = mapped_column(String(64), nullable=False)
    issue_category: Mapped[str] = mapped_column(String(64), nullable=False)
    issue_type: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(24), nullable=False, index=True)

    record_id: Mapped[str] = mapped_column(String(128), nullable=False)
    row_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    audio_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    field_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    observed_value: Mapped[str | None] = mapped_column(Text, nullable=True)

    matched_record_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    matched_audio_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    similarity_score: Mapped[float | None] = mapped_column(Float, nullable=True)

    suggested_action: Mapped[str | None] = mapped_column(String(64), nullable=True)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    details: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    analysis_run = relationship("AudioAnalysisRun", back_populates="issues")


class AudioCorrectionSuggestion(Base):
    """Proposed audio/multimodal correction requiring human review and approval."""

    __tablename__ = "audio_correction_suggestions"
    __table_args__ = (
        Index("ix_audio_corr_run_status", "audio_analysis_run_id", "status"),
        Index("ix_audio_corr_run_cat", "audio_analysis_run_id", "issue_category"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    audio_analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("audio_analysis_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    audio_dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("audio_datasets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    issue_id: Mapped[int | None] = mapped_column(Integer, nullable=True)

    agent_name: Mapped[str] = mapped_column(String(64), nullable=False, default="Audio Correction Agent")
    issue_category: Mapped[str] = mapped_column(String(64), nullable=False)
    issue_type: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(24), nullable=False, default="medium")

    record_id: Mapped[str] = mapped_column(String(128), nullable=False)
    row_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    audio_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    field_name: Mapped[str | None] = mapped_column(String(255), nullable=True)

    original_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    suggested_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    edited_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    replacement_stored_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    replacement_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    matched_record_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    matched_audio_path: Mapped[str | None] = mapped_column(String(512), nullable=True)

    recommended_action: Mapped[str] = mapped_column(String(64), nullable=False)
    reasoning: Mapped[str] = mapped_column(Text, nullable=False)
    evidence: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    expected_impact: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.75)
    requires_manual_review: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending", index=True)
    applied_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    analysis_run = relationship("AudioAnalysisRun", back_populates="suggestions")
    decisions = relationship(
        "AudioCorrectionDecision",
        back_populates="suggestion",
        cascade="all, delete-orphan",
        lazy="select",
    )


class AudioCorrectionDecision(Base):
    """Audit log for approve, reject, edit, replace_audio, edit_url, apply, and undo actions."""

    __tablename__ = "audio_correction_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    suggestion_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("audio_correction_suggestions.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    audio_analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("audio_analysis_runs.id", ondelete="CASCADE"),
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

    suggestion = relationship("AudioCorrectionSuggestion", back_populates="decisions")


class AudioCleanedExport(Base):
    """Separate cleaned Audio or Audio-Multimodal ZIP export generated without altering originals."""

    __tablename__ = "audio_cleaned_exports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    audio_analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("audio_analysis_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    audio_dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("audio_datasets.id", ondelete="CASCADE"),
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
    file_type: Mapped[str] = mapped_column(String(20), nullable=False, default="zip")
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    total_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_audio_files: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    removed_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    replaced_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    applied_corrections_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    applied_suggestion_ids: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    changes_summary: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    is_reverted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    analysis_run = relationship("AudioAnalysisRun", back_populates="cleaned_exports")
