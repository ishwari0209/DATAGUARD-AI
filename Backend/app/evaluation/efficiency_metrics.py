from __future__ import annotations

import time
import tracemalloc
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from app.agents.anomaly_agent import run_anomaly_agent
from app.agents.data_correction_agent import run_data_correction_agent
from app.agents.duplicate_agent import run_duplicate_agent
from app.agents.invalid_value_agent import run_invalid_value_agent
from app.agents.missing_value_agent import run_missing_value_agent
from app.agents.quality_scorer import compute_quality_scores

STAGE_LABELS: Dict[str, str] = {
    "missing_value": "Missing Value Agent",
    "duplicate": "Duplicate Detection Agent",
    "invalid_value": "Invalid Value Agent",
    "anomaly": "Anomaly Detection Agent",
    "data_correction": "Data Correction Agent",
    "supervisor": "Supervisor Quality Scorer",
    "correction_application": "Apply Corrections & Validation",
}


def run_timed_detection_pipeline(
    df: pd.DataFrame,
    filename: str,
    duplicate_columns: Optional[List[str]] = None,
    composite_key_columns: Optional[List[str]] = None,
    similarity_threshold: float = 0.85,
    validation_rules: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, float], Optional[float]]:
    """
    Execute the DataGuard AI multi-agent detection & scoring pipeline while measuring
    real wall-clock execution time per agent and peak Python heap memory via tracemalloc.
    """
    timings_ms: Dict[str, float] = {}
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()

    try:
        t0 = time.perf_counter()
        missing_report = run_missing_value_agent(df)
        timings_ms["missing_value"] = round((time.perf_counter() - t0) * 1000.0, 3)

        t0 = time.perf_counter()
        duplicate_report = run_duplicate_agent(
            df,
            duplicate_columns=duplicate_columns,
            composite_columns=composite_key_columns,
            similarity_threshold=similarity_threshold,
        )
        timings_ms["duplicate"] = round((time.perf_counter() - t0) * 1000.0, 3)

        t0 = time.perf_counter()
        invalid_report = run_invalid_value_agent(df, validation_rules=validation_rules)
        timings_ms["invalid_value"] = round((time.perf_counter() - t0) * 1000.0, 3)

        t0 = time.perf_counter()
        anomaly_report = run_anomaly_agent(df)
        timings_ms["anomaly"] = round((time.perf_counter() - t0) * 1000.0, 3)

        t0 = time.perf_counter()
        correction_out = run_data_correction_agent(
            df=df,
            filename=filename,
            missing_report=missing_report,
            duplicate_report=duplicate_report,
            anomaly_report=anomaly_report,
            invalid_report=invalid_report,
        )
        timings_ms["data_correction"] = round((time.perf_counter() - t0) * 1000.0, 3)

        combined_findings: List[Dict[str, Any]] = []
        combined_findings.extend(missing_report.get("findings", []))
        combined_findings.extend(duplicate_report.get("findings", []))
        combined_findings.extend(invalid_report.get("findings", []))
        combined_findings.extend(anomaly_report.get("findings", []))
        combined_findings.extend(correction_out.get("findings", []))

        t0 = time.perf_counter()
        scored = compute_quality_scores(
            df=df,
            missing_report=missing_report,
            duplicate_report=duplicate_report,
            anomaly_report=anomaly_report,
            consistency_metrics=correction_out.get("consistency_metrics", {}),
            all_findings=combined_findings,
        )
        timings_ms["supervisor"] = round((time.perf_counter() - t0) * 1000.0, 3)

        _, peak_bytes = tracemalloc.get_traced_memory()
        peak_mb = round(peak_bytes / (1024.0 * 1024.0), 3)
    finally:
        if not was_tracing and tracemalloc.is_tracing():
            tracemalloc.stop()

    pipeline_out = {
        "missing_report": missing_report,
        "duplicate_report": duplicate_report,
        "invalid_report": invalid_report,
        "anomaly_report": anomaly_report,
        "correction_out": correction_out,
        "combined_findings": combined_findings,
        "scored": scored,
    }
    return pipeline_out, timings_ms, peak_mb


def build_efficiency_result(
    dataset_rows: int,
    dataset_columns: int,
    timings_ms: Dict[str, float],
    peak_memory_mb: Optional[float],
    errors_detected: int,
    corrections_suggested: int,
    corrections_applied: int,
    measured_live: bool = True,
    historical_points: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build structured Processing Efficiency metrics without fabricating measurements."""
    total_ms = round(sum(timings_ms.values()), 3)
    total_sec = round(total_ms / 1000.0, 4)
    total_cells = int(dataset_rows) * int(dataset_columns)
    throughput = round(dataset_rows / total_sec, 2) if total_sec > 0 and dataset_rows > 0 else None

    agent_timings = []
    for stage_key, ms in timings_ms.items():
        share = round((ms / total_ms) * 100.0, 2) if total_ms > 0 else 0.0
        agent_timings.append(
            {
                "stage": stage_key,
                "label": STAGE_LABELS.get(stage_key, stage_key),
                "duration_ms": round(ms, 3),
                "duration_seconds": round(ms / 1000.0, 4),
                "share_pct": share,
            }
        )

    return {
        "available": True,
        "measured_live": measured_live,
        "total_processing_time_ms": total_ms,
        "total_processing_time_seconds": total_sec,
        "dataset_rows": int(dataset_rows),
        "dataset_columns": int(dataset_columns),
        "total_cells": total_cells,
        "peak_memory_mb": peak_memory_mb,
        "errors_detected": int(errors_detected),
        "corrections_suggested": int(corrections_suggested),
        "corrections_applied": int(corrections_applied),
        "throughput_rows_per_sec": throughput,
        "agent_timings": agent_timings,
        "size_comparison": historical_points or [],
    }
