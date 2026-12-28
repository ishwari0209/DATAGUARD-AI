"""Modality-agnostic Processing Efficiency tracker using real timing & OS/heap memory."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
import time
import tracemalloc
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Tuple


def measure_memory_mb() -> Tuple[Optional[float], Optional[float]]:
    """
    Measure (python_heap_peak_mb, process_rss_mb).
    Prefers `psutil` for process RSS when available, falling back cleanly to OS APIs.
    """
    heap_mb: Optional[float] = None
    if tracemalloc.is_tracing():
        _, peak_bytes = tracemalloc.get_traced_memory()
        heap_mb = round(peak_bytes / (1024.0 * 1024.0), 3)

    rss_mb: Optional[float] = None
    if importlib.util.find_spec("psutil") is not None:
        try:
            import psutil  # type: ignore

            rss_bytes = psutil.Process(os.getpid()).memory_info().rss
            rss_mb = round(rss_bytes / (1024.0 * 1024.0), 3)
        except Exception:
            rss_mb = None

    if rss_mb is None and sys.platform.startswith("win"):
        try:
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.K32GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
                ctypes.c_ulong,
            ]
            k32.K32GetProcessMemoryInfo.restype = ctypes.c_int
            handle = k32.GetCurrentProcess()
            if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                rss_mb = round(pmc.WorkingSetSize / (1024.0 * 1024.0), 3)
        except Exception:
            rss_mb = None

    if rss_mb is None and hasattr(os, "uname"):
        try:
            import resource  # type: ignore

            maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            div = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
            rss_mb = round(maxrss / div, 3)
        except Exception:
            rss_mb = None

    return heap_mb, rss_mb


@contextmanager
def track_pipeline_resources() -> Iterator[Dict[str, Any]]:
    """
    Context manager measuring real wall-clock execution time, Python heap peak (tracemalloc),
    and total process RSS memory across any selected DataGuard AI pipeline.
    """
    stats: Dict[str, Any] = {
        "wall_clock_ms": 0.0,
        "heap_memory_mb": None,
        "process_memory_mb": None,
    }
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    t0 = time.perf_counter()
    try:
        yield stats
    finally:
        stats["wall_clock_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        heap_mb, rss_mb = measure_memory_mb()
        stats["heap_memory_mb"] = heap_mb
        stats["process_memory_mb"] = rss_mb
        if not was_tracing and tracemalloc.is_tracing():
            tracemalloc.stop()


STAGE_LABELS: Dict[str, str] = {
    "missing_value": "Missing Value Agent",
    "duplicate": "Duplicate Detection Agent",
    "invalid_value": "Invalid Value Agent",
    "anomaly": "Anomaly Detection Agent",
    "data_correction": "Data Correction Agent",
    "supervisor": "Supervisor Quality Scorer",
    "correction_application": "Apply Corrections & Validation",
}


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
    *,
    process_memory_mb: Optional[float] = None,
    parallel_wall_time_ms: Optional[float] = None,
    dataset_size_bytes: Optional[int] = None,
    items_processed: Optional[int] = None,
    failed_agents: Optional[List[str]] = None,
    execution_errors: Optional[List[Dict[str, Any]]] = None,
    telemetry_available: bool = True,
    telemetry_reason: Optional[str] = None,
    telemetry_source: str = "live_adapter",
) -> Dict[str, Any]:
    """
    Build structured Processing Efficiency metrics using live or persisted pipeline telemetry.
    Distinguishes Python heap memory from total OS process memory and parallel wall-clock time
    from cumulative agent execution time. Reports unavailable telemetry honestly without fabrication.
    """
    sum_agent_ms = round(sum(float(v) for v in timings_ms.values()), 3)
    effective_wall_ms = (
        round(float(parallel_wall_time_ms), 3)
        if parallel_wall_time_ms is not None and parallel_wall_time_ms > 0
        else sum_agent_ms
    )
    has_real_timing = bool(telemetry_available and (effective_wall_ms > 0 or len(timings_ms) > 0))
    total_sec = round(effective_wall_ms / 1000.0, 4) if has_real_timing else 0.0
    total_cells = int(dataset_rows) * int(dataset_columns)
    processed_count = int(items_processed) if items_processed is not None else int(dataset_rows)
    throughput = (
        round(processed_count / total_sec, 2)
        if has_real_timing and total_sec > 0 and processed_count > 0
        else None
    )

    denom = sum_agent_ms if sum_agent_ms > 0 else effective_wall_ms
    agent_timings = []
    for stage_key, ms in timings_ms.items():
        val_ms = round(float(ms), 3)
        share = round((val_ms / denom) * 100.0, 2) if denom > 0 else 0.0
        agent_timings.append(
            {
                "stage": stage_key,
                "label": STAGE_LABELS.get(stage_key, stage_key),
                "duration_ms": val_ms,
                "duration_seconds": round(val_ms / 1000.0, 4),
                "share_pct": share,
            }
        )

    eff_reason = telemetry_reason
    if not has_real_timing and not eff_reason:
        eff_reason = "Persisted execution timing and resource telemetry were not recorded for this historical run."

    return {
        "available": has_real_timing,
        "reason": eff_reason,
        "telemetry_source": telemetry_source if has_real_timing else "unavailable",
        "measured_live": measured_live,
        "total_processing_time_ms": effective_wall_ms if has_real_timing else 0.0,
        "total_processing_time_seconds": total_sec,
        "parallel_wall_time_ms": effective_wall_ms if has_real_timing else None,
        "cumulative_agent_time_ms": sum_agent_ms if sum_agent_ms > 0 else 0.0,
        "dataset_rows": int(dataset_rows),
        "dataset_columns": int(dataset_columns),
        "total_cells": total_cells,
        "items_processed": processed_count,
        "dataset_size_bytes": dataset_size_bytes,
        "peak_memory_mb": peak_memory_mb,
        "heap_memory_mb": peak_memory_mb,
        "process_memory_mb": process_memory_mb,
        "errors_detected": int(errors_detected),
        "corrections_suggested": int(corrections_suggested),
        "corrections_applied": int(corrections_applied),
        "throughput_rows_per_sec": throughput,
        "failed_agents": list(failed_agents or []),
        "execution_errors": list(execution_errors or []),
        "agent_timings": agent_timings,
        "size_comparison": historical_points or [],
    }
