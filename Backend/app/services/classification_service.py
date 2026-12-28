"""Async-safe Background Classification Service with lifecycle persistence & graceful shutdown."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Optional

from sqlalchemy.orm import Session, sessionmaker

from app.models.text_dataset import DatasetClassification
from app.services.dataset_classifier import classify_dataset_bytes
from app.services.file_service import resolve_pending_raw_path

logger = logging.getLogger(__name__)

_SHUTDOWN_EVENT = threading.Event()
_ACTIVE_LOCK = threading.Lock()
_ACTIVE_PENDING_IDS: set[str] = set()


def reset_classification_shutdown() -> None:
    """Clear shutdown signal on FastAPI application startup."""
    _SHUTDOWN_EVENT.clear()


def request_classification_shutdown(wait_seconds: float = 5.0) -> None:
    """Signal graceful shutdown and wait briefly for active classification jobs."""
    _SHUTDOWN_EVENT.set()
    deadline = time.perf_counter() + max(0.0, wait_seconds)
    while time.perf_counter() < deadline:
        with _ACTIVE_LOCK:
            remaining = len(_ACTIVE_PENDING_IDS)
        if remaining == 0:
            break
        time.sleep(0.05)


def is_classification_shutting_down() -> bool:
    return _SHUTDOWN_EVENT.is_set()


def make_classification_session_factory(db: Session) -> Callable[[], Session]:
    """Create an independent sessionmaker bound to the caller's Engine."""
    bind = db.get_bind()
    return sessionmaker(autocommit=False, autoflush=False, bind=bind)


def _mark_classification_failed(
    pending_id: str,
    session_factory: Callable[[], Session],
    error_message: str,
    total_started_perf: float,
) -> None:
    """Persist failed classification state using a fresh short-lived session; raw file stays intact."""
    completed_at = datetime.now(timezone.utc)
    duration_ms = round((time.perf_counter() - total_started_perf) * 1000.0, 2)
    try:
        with session_factory() as db:
            record = (
                db.query(DatasetClassification)
                .filter(DatasetClassification.pending_id == pending_id)
                .first()
            )
            if record and record.status != "completed":
                record.status = "failed"
                record.current_stage = "failed"
                record.error_message = error_message[:2000]
                record.completed_at = completed_at
                record.duration_ms = duration_ms
                db.commit()
    except Exception:
        logger.exception(
            "classification_failure_persist_error pending_id=%s", pending_id
        )


def execute_dataset_classification(
    pending_id: str,
    session_factory: Callable[[], Session],
) -> None:
    """BackgroundTask that classifies an uploaded dataset without blocking HTTP upload completion."""
    total_t0 = time.perf_counter()
    started_at = datetime.now(timezone.utc)

    with _ACTIVE_LOCK:
        if pending_id in _ACTIVE_PENDING_IDS:
            logger.info(
                "classification_duplicate_skipped pending_id=%s reason=already_in_flight",
                pending_id,
            )
            return
        _ACTIVE_PENDING_IDS.add(pending_id)

    try:
        # Step 1: Claim job cleanly with short-lived DB session
        claim_t0 = time.perf_counter()
        with session_factory() as db:
            record = (
                db.query(DatasetClassification)
                .filter(DatasetClassification.pending_id == pending_id)
                .first()
            )
            if not record:
                logger.warning("classification_missing_record pending_id=%s", pending_id)
                return
            if record.status in ("processing", "completed"):
                logger.info(
                    "classification_duplicate_skipped pending_id=%s status=%s",
                    pending_id,
                    record.status,
                )
                return

            filename = record.filename
            stored_raw_filename = record.stored_raw_filename
            requested_delim = (record.signals or {}).get("requested_delimiter")
            record.status = "processing"
            record.current_stage = "parsing"
            record.started_at = started_at
            record.completed_at = None
            record.duration_ms = None
            record.error_message = None
            db.commit()

        logger.info(
            "classification_started pending_id=%s filename=%s started_at=%s claim_ms=%.2f",
            pending_id,
            filename,
            started_at.isoformat(),
            (time.perf_counter() - claim_t0) * 1000.0,
        )

        if is_classification_shutting_down():
            raise asyncio.CancelledError("Server shutdown requested before parsing.")

        # Step 2: Read preserved raw file bytes from disk (no DB session open)
        io_t0 = time.perf_counter()
        raw_path = resolve_pending_raw_path(stored_raw_filename)
        if not raw_path.is_file():
            raise FileNotFoundError(
                f"Staged uploaded file '{stored_raw_filename}' could not be found on disk."
            )
        raw_bytes = raw_path.read_bytes()
        logger.info(
            "classification_file_loaded pending_id=%s bytes=%d io_ms=%.2f",
            pending_id,
            len(raw_bytes),
            (time.perf_counter() - io_t0) * 1000.0,
        )

        if is_classification_shutting_down():
            raise asyncio.CancelledError("Server shutdown requested before classification.")

        # Step 3: Perform dataset parsing & type classification
        with session_factory() as stage_db:
            stage_db.query(DatasetClassification).filter(
                DatasetClassification.pending_id == pending_id
            ).update(
                {DatasetClassification.current_stage: "classifying"},
                synchronize_session=False,
            )
            stage_db.commit()

        cls_t0 = time.perf_counter()
        result = classify_dataset_bytes(
            raw_filename=filename,
            content=raw_bytes,
            explicit_delimiter=requested_delim,
        )
        cls_ms = (time.perf_counter() - cls_t0) * 1000.0
        logger.info(
            "classification_decision_ready pending_id=%s detected_type=%s is_ambiguous=%s classify_ms=%.2f",
            pending_id,
            result.detected_type,
            result.is_ambiguous,
            cls_ms,
        )

        if is_classification_shutting_down():
            raise asyncio.CancelledError("Server shutdown requested before persisting results.")

        # Step 4: Persist classification result in short-lived DB transaction
        persist_t0 = time.perf_counter()
        completed_at = datetime.now(timezone.utc)
        total_ms = round((time.perf_counter() - total_t0) * 1000.0, 2)
        with session_factory() as db:
            record = (
                db.query(DatasetClassification)
                .filter(DatasetClassification.pending_id == pending_id)
                .first()
            )
            if not record:
                return
            record.status = "completed"
            record.current_stage = "completed"
            record.detected_type = result.detected_type
            record.confidence = result.confidence
            record.is_ambiguous = result.is_ambiguous
            record.is_mixed = result.is_mixed
            record.classification_reason = result.classification_reason
            record.supported_types = result.supported_types
            record.recommended_text_column = result.recommended_text_column
            record.recommended_label_column = result.recommended_label_column
            record.recommended_image_column = result.recommended_image_column
            record.recommended_audio_column = result.recommended_audio_column
            record.available_columns = result.available_columns
            record.signals = result.signals
            record.sample_preview = result.sample_preview
            record.error_message = None
            record.completed_at = completed_at
            record.duration_ms = total_ms
            db.commit()

        logger.info(
            "classification_completed pending_id=%s detected_type=%s persist_ms=%.2f total_ms=%.2f",
            pending_id,
            result.detected_type,
            (time.perf_counter() - persist_t0) * 1000.0,
            total_ms,
        )
    except (asyncio.CancelledError, KeyboardInterrupt) as exc:
        logger.warning(
            "classification_interrupted pending_id=%s error=%s elapsed_ms=%.2f",
            pending_id,
            type(exc).__name__,
            (time.perf_counter() - total_t0) * 1000.0,
        )
        _mark_classification_failed(
            pending_id=pending_id,
            session_factory=session_factory,
            error_message=(
                "Classification interrupted by server shutdown. Your uploaded dataset is preserved; retry when ready."
            ),
            total_started_perf=total_t0,
        )
        raise
    except Exception as exc:
        logger.exception(
            "classification_failed pending_id=%s error=%s elapsed_ms=%.2f",
            pending_id,
            exc,
            (time.perf_counter() - total_t0) * 1000.0,
        )
        _mark_classification_failed(
            pending_id=pending_id,
            session_factory=session_factory,
            error_message=str(exc) or "Dataset classification failed.",
            total_started_perf=total_t0,
        )
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE_PENDING_IDS.discard(pending_id)
