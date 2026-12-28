from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, ForeignKey, Index, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base


class EvaluationBenchmark(Base):
    """Stores a ground-truth benchmark pair (clean reference + corrupted dataset + annotations)."""

    __tablename__ = "evaluation_benchmarks"
    __table_args__ = (
        Index("ix_eval_benchmarks_user_created", "user_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)

    clean_dataset_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("datasets.id", ondelete="SET NULL"),
        nullable=True,
    )
    clean_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    clean_stored_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    clean_file_type: Mapped[str | None] = mapped_column(String(20), nullable=True)
    cleaned_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    cleaned_stored_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    cleaned_file_type: Mapped[str | None] = mapped_column(String(20), nullable=True)

    corrupted_dataset_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("datasets.id", ondelete="SET NULL"),
        nullable=True,
    )
    corrupted_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    corrupted_stored_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    corrupted_file_type: Mapped[str] = mapped_column(String(20), nullable=False)

    total_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_columns: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    dataset_type: Mapped[str] = mapped_column(String(32), nullable=False, default="tabular")
    detected_modalities: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    source_dataset_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_dataset_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    has_ground_truth: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    annotation_source: Mapped[str] = mapped_column(String(32), nullable=False, default="none")
    ground_truth_annotations: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    annotation_summary: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    validation_report: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class EvaluationRun(Base):
    """Persists a complete 5-parameter DataGuard AI evaluation run."""

    __tablename__ = "evaluation_runs"
    __table_args__ = (
        Index("ix_eval_runs_user_created", "user_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    benchmark_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("evaluation_benchmarks.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    dataset_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("datasets.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    analysis_run_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("analysis_runs.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    cleaned_export_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("cleaned_dataset_exports.id", ondelete="SET NULL"),
        nullable=True,
    )

    dataset_name: Mapped[str] = mapped_column(String(255), nullable=False)
    dataset_type: Mapped[str] = mapped_column(String(32), nullable=False, default="tabular")
    detected_modalities: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    source_dataset_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_dataset_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    pipeline_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    pipeline_agents: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    dataset_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    dataset_columns: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    has_ground_truth: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    annotation_source: Mapped[str] = mapped_column(String(32), nullable=False, default="none")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    current_stage: Mapped[str | None] = mapped_column(String(64), nullable=True, default="completed")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    detection_metrics: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    correction_metrics: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    preservation_metrics: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    efficiency_metrics: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    model_performance_metrics: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    modality_metrics: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    progress_state: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    agent_states: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    limitations: Mapped[list] = mapped_column(JSON, nullable=False, default=list)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
