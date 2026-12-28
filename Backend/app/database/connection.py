from typing import Any, Generator

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.database.base import Base

settings = get_settings()

is_sqlite = settings.DATABASE_URL.startswith("sqlite")
engine_kwargs: dict[str, Any] = {
    "pool_pre_ping": True,
}
if is_sqlite:
    engine_kwargs["connect_args"] = {"check_same_thread": False}
else:
    engine_kwargs.update(
        {
            "pool_size": settings.DB_POOL_SIZE,
            "max_overflow": settings.DB_MAX_OVERFLOW,
            "pool_timeout": settings.DB_POOL_TIMEOUT,
            "pool_recycle": settings.DB_POOL_RECYCLE,
        }
    )

engine = create_engine(settings.DATABASE_URL, **engine_kwargs)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    """Yield a database session and ensure rollback/closure after request."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    """Create database tables if they do not exist and apply safe additive migrations."""
    from app.models import (  # noqa: F401
        analysis,
        audio_dataset,
        conversation_dataset,
        dataset,
        evaluation,
        image_dataset,
        text_dataset,
        user,
    )

    Base.metadata.create_all(bind=engine)

    # Ensure new Phase 2 explainability & lifecycle columns exist on pre-existing databases
    is_pg = engine.dialect.name == "postgresql"
    json_type = "JSONB" if is_pg else "JSON"
    json_obj_default = "'{}'::jsonb" if is_pg else "'{}'"
    json_arr_default = "'[]'::jsonb" if is_pg else "'[]'"

    with engine.begin() as conn:
        inspector = inspect(conn)
        table_names = set(inspector.get_table_names())
        if "correction_suggestions" in table_names:
            existing_cols = {col["name"] for col in inspector.get_columns("correction_suggestions")}
            if "explanation_source" not in existing_cols:
                conn.execute(
                    text(
                        "ALTER TABLE correction_suggestions "
                        "ADD COLUMN explanation_source VARCHAR(32) NOT NULL DEFAULT 'Python Rules'"
                    )
                )
            if "evidence" not in existing_cols:
                conn.execute(
                    text(
                        f"ALTER TABLE correction_suggestions "
                        f"ADD COLUMN evidence {json_type} NOT NULL DEFAULT {json_obj_default}"
                    )
                )

        if "analysis_runs" in table_names:
            run_cols = {col["name"] for col in inspector.get_columns("analysis_runs")}
            if "dataset_version" not in run_cols:
                conn.execute(
                    text(
                        "ALTER TABLE analysis_runs "
                        "ADD COLUMN dataset_version VARCHAR(64) NOT NULL DEFAULT 'v1 (Original)'"
                    )
                )
            if "run_mode" not in run_cols:
                conn.execute(
                    text(
                        "ALTER TABLE analysis_runs "
                        "ADD COLUMN run_mode VARCHAR(32) NOT NULL DEFAULT 'initial_analysis'"
                    )
                )
            if "source_export_id" not in run_cols:
                conn.execute(text("ALTER TABLE analysis_runs ADD COLUMN source_export_id INTEGER"))
            if "parent_run_id" not in run_cols:
                conn.execute(text("ALTER TABLE analysis_runs ADD COLUMN parent_run_id INTEGER"))
            if "corrected_cells_history" not in run_cols:
                conn.execute(
                    text(
                        f"ALTER TABLE analysis_runs "
                        f"ADD COLUMN corrected_cells_history {json_type} NOT NULL DEFAULT {json_arr_default}"
                    )
                )

        if "cleaned_dataset_exports" in table_names:
            exp_cols = {col["name"] for col in inspector.get_columns("cleaned_dataset_exports")}
            if "validation_report" not in exp_cols:
                conn.execute(
                    text(
                        f"ALTER TABLE cleaned_dataset_exports "
                        f"ADD COLUMN validation_report {json_type} NOT NULL DEFAULT {json_obj_default}"
                    )
                )

        if "datasets" in table_names:
            ds_cols = {col["name"] for col in inspector.get_columns("datasets")}
            if "csv_delimiter" not in ds_cols:
                conn.execute(text("ALTER TABLE datasets ADD COLUMN csv_delimiter VARCHAR(16)"))

        if "dataset_classifications" in table_names:
            cls_cols = {col["name"] for col in inspector.get_columns("dataset_classifications")}
            if "recommended_image_column" not in cls_cols:
                conn.execute(
                    text(
                        "ALTER TABLE dataset_classifications "
                        "ADD COLUMN recommended_image_column VARCHAR(255)"
                    )
                )
            if "recommended_audio_column" not in cls_cols:
                conn.execute(
                    text(
                        "ALTER TABLE dataset_classifications "
                        "ADD COLUMN recommended_audio_column VARCHAR(255)"
                    )
                )

        if "image_records" in table_names:
            img_rec_cols = {col["name"] for col in inspector.get_columns("image_records")}
            if "source_url" not in img_rec_cols:
                conn.execute(text("ALTER TABLE image_records ADD COLUMN source_url TEXT"))
            if "fetch_status" not in img_rec_cols:
                conn.execute(text("ALTER TABLE image_records ADD COLUMN fetch_status VARCHAR(48)"))

        if "evaluation_benchmarks" in table_names:
            bench_cols = {col["name"] for col in inspector.get_columns("evaluation_benchmarks")}
            bench_additions = [
                ("dataset_type", "VARCHAR(32) NOT NULL DEFAULT 'tabular'"),
                ("detected_modalities", f"{json_type} NOT NULL DEFAULT {json_arr_default}"),
                ("source_dataset_id", "INTEGER"),
                ("source_dataset_type", "VARCHAR(32)"),
                ("annotation_source", "VARCHAR(32) NOT NULL DEFAULT 'none'"),
                ("validation_report", f"{json_type} NOT NULL DEFAULT {json_obj_default}"),
                ("cleaned_filename", "VARCHAR(255)"),
                ("cleaned_stored_filename", "VARCHAR(255)"),
                ("cleaned_file_type", "VARCHAR(20)"),
            ]
            for col_name, col_ddl in bench_additions:
                if col_name not in bench_cols:
                    conn.execute(text(f"ALTER TABLE evaluation_benchmarks ADD COLUMN {col_name} {col_ddl}"))

        if "evaluation_runs" in table_names:
            ev_cols = {col["name"] for col in inspector.get_columns("evaluation_runs")}
            ev_additions = [
                ("dataset_type", "VARCHAR(32) NOT NULL DEFAULT 'tabular'"),
                ("detected_modalities", f"{json_type} NOT NULL DEFAULT {json_arr_default}"),
                ("source_dataset_id", "INTEGER"),
                ("source_dataset_type", "VARCHAR(32)"),
                ("pipeline_name", "VARCHAR(128)"),
                ("pipeline_agents", f"{json_type} NOT NULL DEFAULT {json_arr_default}"),
                ("annotation_source", "VARCHAR(32) NOT NULL DEFAULT 'none'"),
                ("current_stage", "VARCHAR(64) DEFAULT 'completed'"),
                ("progress_state", f"{json_type} NOT NULL DEFAULT {json_obj_default}"),
                ("agent_states", f"{json_type} NOT NULL DEFAULT {json_obj_default}"),
                ("modality_metrics", f"{json_type} NOT NULL DEFAULT {json_obj_default}"),
            ]
            for col_name, col_ddl in ev_additions:
                if col_name not in ev_cols:
                    conn.execute(text(f"ALTER TABLE evaluation_runs ADD COLUMN {col_name} {col_ddl}"))
