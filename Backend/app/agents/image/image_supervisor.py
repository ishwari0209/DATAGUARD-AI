"""LangGraph Supervisors coordinating Image-only and Multimodal Quality Pipelines."""

from __future__ import annotations

import logging
import operator
import posixpath
import threading
import time
from datetime import datetime, timezone
from typing import Annotated, Any, Callable, Dict, List, Optional, Tuple, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from app.agents.anomaly_agent import run_anomaly_agent
from app.agents.audio.audio_duplicate_agent import AudioDuplicateAgent
from app.agents.audio.audio_integrity_agent import AudioIntegrityAgent
from app.agents.audio.audio_metadata_agent import AudioMetadataAgent
from app.agents.audio.audio_signal_quality_agent import AudioSignalQualityAgent
from app.agents.duplicate_agent import run_duplicate_agent
from app.agents.image.duplicate_image_agent import DuplicateImageAgent
from app.agents.image.image_correction_agent import ImageCorrectionAgent
from app.agents.image.image_format_agent import ImageFormatAgent
from app.agents.image.image_label_agent import ImageLabelAgent
from app.agents.image.image_quality_agent import ImageQualityAgent
from app.agents.image.missing_image_agent import MissingImageAgent
from app.agents.invalid_value_agent import run_invalid_value_agent
from app.agents.missing_value_agent import run_missing_value_agent
from app.agents.text.duplicate_text_agent import DuplicateTextAgent
from app.services.audio_preprocessing import (
    PreprocessedAudioRecord,
    detect_audio_columns,
    inspect_single_audio_file,
)
from app.services.image_preprocessing import PreprocessedImageDataset, _resolve_image_reference
from app.services.text_preprocessing import PreprocessedTextRecord

ProgressCallback = Callable[[str, Dict[str, Any]], None]

_IMG_REGISTRY_LOCK = threading.Lock()
_IMG_CALLBACK_REGISTRY: Dict[str, ProgressCallback] = {}
logger = logging.getLogger(__name__)

IMAGE_AGENT_NAMES = [
    "Missing Image Agent",
    "Duplicate Image Agent",
    "Image Quality Agent",
    "Image Format Agent",
    "Image Label Agent",
    "Image Correction Agent",
]

MULTIMODAL_AGENT_NAMES = [
    *IMAGE_AGENT_NAMES,
    "Duplicate Text Agent",
    "Tabular Metadata Agents",
    "Audio Multimodal Agents",
]


def _merge_dicts(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(left)
    merged.update(right)
    return merged


class ImageSupervisorState(TypedDict, total=False):
    callback_id: Optional[str]
    preprocessed: PreprocessedImageDataset
    config: Dict[str, Any]
    dataset_mode: str
    agent_states: Annotated[Dict[str, Any], _merge_dicts]
    raw_issues: Annotated[List[Dict[str, Any]], operator.add]
    agent_summaries: Annotated[Dict[str, Any], _merge_dicts]
    deduplicated_issues: List[Dict[str, Any]]
    correction_suggestions: List[Dict[str, Any]]
    summary_report: Dict[str, Any]
    skip_correction_agent: bool


def initial_image_agent_states() -> Dict[str, Dict[str, Any]]:
    return {
        name: {"status": "pending", "issues_found": 0, "error": None}
        for name in IMAGE_AGENT_NAMES
    }


def initial_multimodal_agent_states() -> Dict[str, Dict[str, Any]]:
    return {
        name: {"status": "pending", "issues_found": 0, "error": None}
        for name in MULTIMODAL_AGENT_NAMES
    }


def _emit_progress(state: ImageSupervisorState, stage: str, agent_states: Dict[str, Any]) -> None:
    cb_id = state.get("callback_id")
    if not cb_id:
        return
    with _IMG_REGISTRY_LOCK:
        cb = _IMG_CALLBACK_REGISTRY.get(cb_id)
    if cb:
        try:
            cb(stage, agent_states)
        except Exception:
            pass


def _execute_agent_node(
    state: ImageSupervisorState,
    name: str,
    runner: Callable[[], Dict[str, Any]],
) -> Dict[str, Any]:
    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    try:
        res = runner()
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        completed_at = datetime.now(timezone.utc)
        summary = dict(res.get("summary") or {})
        summary["duration_ms"] = duration_ms
        agent_state = {
            name: {
                "status": "completed",
                "issues_found": len(res["issues"]),
                "error": None,
                "started_at": started_at.isoformat(),
                "completed_at": completed_at.isoformat(),
                "duration_ms": duration_ms,
                "summary": summary,
            }
        }
        _emit_progress(state, "running_image_agents", agent_state)
        return {
            "raw_issues": res["issues"],
            "agent_states": agent_state,
            "agent_summaries": {name: summary},
        }
    except Exception as exc:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        completed_at = datetime.now(timezone.utc)
        logger.exception("image_agent_failed agent=%s error=%s", name, exc)
        agent_state = {
            name: {
                "status": "failed",
                "issues_found": 0,
                "error": str(exc),
                "started_at": started_at.isoformat(),
                "completed_at": completed_at.isoformat(),
                "duration_ms": duration_ms,
            }
        }
        _emit_progress(state, "running_image_agents", agent_state)
        return {
            "raw_issues": [],
            "agent_states": agent_state,
            "agent_summaries": {name: {"error": str(exc), "total_issues": 0, "duration_ms": duration_ms}},
        }


def _run_missing_image_node(state: ImageSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    return _execute_agent_node(
        state,
        MissingImageAgent.agent_name,
        lambda: MissingImageAgent().detect(
            ds.records,
            dataset_mode=ds.dataset_mode,
            has_annotations=bool(ds.metadata_filename),
            config=cfg,
        ),
    )


def _run_duplicate_image_node(state: ImageSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    return _execute_agent_node(
        state,
        DuplicateImageAgent.agent_name,
        lambda: DuplicateImageAgent().detect(
            ds.records,
            extracted_dir=ds.extracted_dir,
            config=cfg,
        ),
    )


def _run_quality_image_node(state: ImageSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    return _execute_agent_node(
        state,
        ImageQualityAgent.agent_name,
        lambda: ImageQualityAgent().detect(ds.records, config=cfg),
    )


def _run_format_image_node(state: ImageSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    return _execute_agent_node(
        state,
        ImageFormatAgent.agent_name,
        lambda: ImageFormatAgent().detect(ds.records, config=cfg),
    )


def _run_label_image_node(state: ImageSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    return _execute_agent_node(
        state,
        ImageLabelAgent.agent_name,
        lambda: ImageLabelAgent().detect(
            ds.records,
            label_column=ds.selected_label_column,
            config=cfg,
        ),
    )


def _run_multimodal_text_node(state: ImageSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    if ds.dataset_mode != "multimodal" or not ds.selected_text_column:
        return _execute_agent_node(
            state,
            DuplicateTextAgent.agent_name,
            lambda: {
                "issues": [],
                "summary": {"skipped": True, "reason": "No multimodal text column selected."},
            },
        )

    def _run() -> Dict[str, Any]:
        text_recs: List[PreprocessedTextRecord] = []
        for rec in ds.records:
            raw_val = rec.raw_record.get(ds.selected_text_column) if rec.raw_record else rec.text_value
            txt = None if raw_val is None else str(raw_val)
            text_recs.append(
                PreprocessedTextRecord(
                    record_id=rec.record_id,
                    row_number=rec.row_number,
                    field_name=ds.selected_text_column or "text",
                    original_text=txt,
                    label=rec.label,
                    has_label_field=rec.has_label_field,
                    is_missing_field=ds.selected_text_column not in (rec.raw_record or {}),
                    is_empty=(txt is None or txt.strip() == ""),
                    raw_record=rec.raw_record,
                )
            )
        res = DuplicateTextAgent().detect(text_recs, config=cfg)
        converted: List[Dict[str, Any]] = []
        for iss in res.get("issues", []):
            converted.append(
                {
                    "agent_name": DuplicateTextAgent.agent_name,
                    "issue_category": "text_metadata",
                    "issue_type": iss.get("issue_type"),
                    "severity": iss.get("severity", "medium"),
                    "record_id": iss.get("record_id"),
                    "row_number": iss.get("row_number"),
                    "image_path": None,
                    "field_name": iss.get("field_name"),
                    "observed_value": iss.get("original_text"),
                    "matched_record_id": iss.get("matched_record_id"),
                    "matched_image_path": None,
                    "similarity_score": iss.get("similarity_score"),
                    "suggested_action": (
                        "keep_original_delete_copy"
                        if iss.get("issue_type") == "exact_duplicate"
                        else "keep_both"
                    ),
                    "explanation": iss.get("explanation"),
                    "details": {**(iss.get("details") or {}), "matched_text": iss.get("matched_text")},
                }
            )
        return {"issues": converted, "summary": res.get("summary") or {}}

    return _execute_agent_node(state, DuplicateTextAgent.agent_name, _run)


def _run_multimodal_tabular_node(state: ImageSupervisorState) -> Dict[str, Any]:
    """Reuse existing Tabular Duplicate, Missing, Invalid, and Anomaly agents on non-image/non-text columns."""
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    if ds.dataset_mode != "multimodal" or not ds.records:
        return _execute_agent_node(
            state,
            "Tabular Metadata Agents",
            lambda: {"issues": [], "summary": {"skipped": True}},
        )

    def _run() -> Dict[str, Any]:
        raw_rows = [r.raw_record for r in ds.records if isinstance(r.raw_record, dict)]
        if not raw_rows:
            return {"issues": [], "summary": {"skipped": True, "reason": "No structured metadata rows."}}

        df_full = pd.DataFrame(raw_rows)
        aud_detect = detect_audio_columns(columns=list(df_full.columns), rows=raw_rows)
        detected_audio_col = aud_detect.get("audio_column")
        # Avoid analyzing image/text/label/audio fields twice: exclude them from tabular value checks
        excluded_for_value_checks = {
            c
            for c in (
                ds.selected_image_column,
                ds.selected_text_column,
                ds.selected_label_column,
                detected_audio_col,
            )
            if c
        }
        structured_cols = [c for c in df_full.columns if c not in excluded_for_value_checks]

        issues: List[Dict[str, Any]] = []
        row_to_rec = {r.row_number: r for r in ds.records}

        # 1. Reuse Tabular Duplicate Agent for duplicate IDs & complete records (excluding text_column to prevent double analysis)
        dup_cols = [c for c in df_full.columns if c != ds.selected_text_column]
        if dup_cols and len(df_full) >= 2:
            dup_df = df_full[dup_cols].copy()
            explicit_dup_keys = cfg.get("unique_key_columns") or cfg.get("duplicate_columns")
            grouping_cols = [
                c
                for c in (
                    ds.selected_label_column,
                    *(cfg.get("grouping_columns") or []),
                )
                if c and c in dup_cols
            ]
            dup_report = run_duplicate_agent(
                dup_df,
                duplicate_columns=list(explicit_dup_keys) if explicit_dup_keys else None,
                grouping_columns=grouping_cols or None,
            )
            for grp in dup_report.get("duplicate_groups", []):
                dtype = grp.get("duplicate_type", "exact_duplicate")
                if dtype not in {
                    "exact_duplicate",
                    "key_based_duplicate",
                    "composite_key_duplicate",
                    "potential_key_conflict",
                }:
                    continue
                primary_row = grp.get("primary_row")
                primary_rec = row_to_rec.get(primary_row)
                conflicting_cols = list(grp.get("conflicting_columns") or [])
                distinct_id_cols = list(grp.get("distinct_identifier_columns") or [])
                for rnum in grp.get("redundant_rows", []):
                    rec = row_to_rec.get(rnum)
                    if not rec:
                        continue
                    effective_type = dtype
                    rec_action = grp.get("recommended_action", "manual_review")
                    if effective_type != "exact_duplicate" and (conflicting_cols or distinct_id_cols):
                        if effective_type == "key_based_duplicate" and distinct_id_cols:
                            effective_type = "potential_key_conflict"
                        rec_action = "manual_review"
                    issues.append(
                        {
                            "agent_name": "Tabular Duplicate Agent",
                            "issue_category": "tabular_metadata",
                            "issue_type": effective_type,
                            "severity": (
                                "high"
                                if effective_type == "exact_duplicate"
                                else ("low" if effective_type == "potential_key_conflict" else "medium")
                            ),
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "image_path": rec.relative_path or rec.filename,
                            "field_name": ", ".join(grp.get("matching_columns") or []) or None,
                            "observed_value": str(grp.get("matching_values") or rec.record_id),
                            "matched_record_id": primary_rec.record_id if primary_rec else f"row_{primary_row}",
                            "matched_image_path": primary_rec.relative_path if primary_rec else None,
                            "similarity_score": grp.get("similarity_score", 1.0),
                            "suggested_action": rec_action,
                            "explanation": grp.get("reason") or f"Duplicate structured metadata matching row {primary_row}.",
                            "details": {
                                "conflicting_columns": conflicting_cols,
                                "matching_columns": grp.get("matching_columns", []),
                                "distinct_identifier_columns": distinct_id_cols,
                                "anchor_row_number": primary_row,
                            },
                        }
                    )

        # 2. Reuse Tabular Missing, Invalid & Anomaly Agents strictly on structured columns
        if structured_cols:
            sub_df = df_full[structured_cols].copy()
            miss_rep = run_missing_value_agent(sub_df)
            for mf in miss_rep.get("findings", []):
                col = mf.get("column_name")
                for rnum in (mf.get("details") or {}).get("row_numbers", [])[:50]:
                    rec = row_to_rec.get(rnum)
                    if not rec:
                        continue
                    issues.append(
                        {
                            "agent_name": "Tabular Missing Value Agent",
                            "issue_category": "tabular_metadata",
                            "issue_type": "missing_value",
                            "severity": "medium",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "image_path": rec.relative_path or rec.filename,
                            "field_name": col,
                            "observed_value": None,
                            "matched_record_id": None,
                            "matched_image_path": None,
                            "similarity_score": None,
                            "suggested_action": "edit_metadata",
                            "explanation": f"Structured column '{col}' is missing a value at row {rnum}.",
                            "details": {"column": col},
                        }
                    )

            inv_rep = run_invalid_value_agent(sub_df)
            for cell in inv_rep.get("invalid_findings", [])[:100]:
                rnum = cell.get("row_number")
                rec = row_to_rec.get(rnum)
                if not rec:
                    continue
                issues.append(
                    {
                        "agent_name": "Tabular Invalid Value Agent",
                        "issue_category": "tabular_metadata",
                        "issue_type": "invalid_value",
                        "severity": "high",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "image_path": rec.relative_path or rec.filename,
                        "field_name": cell.get("column_name"),
                        "observed_value": str(cell.get("original_value")),
                        "matched_record_id": None,
                        "matched_image_path": None,
                        "similarity_score": None,
                        "suggested_action": "edit_metadata",
                        "suggested_correction": cell.get("suggested_value"),
                        "explanation": cell.get("reason") or "Invalid structured metadata value detected.",
                        "details": cell.get("reference_stats") or {},
                    }
                )

            anom_rep = run_anomaly_agent(sub_df)
            for anom in anom_rep.get("anomalies", [])[:100]:
                rnum = anom.get("row_number")
                rec = row_to_rec.get(rnum)
                if not rec:
                    continue
                issues.append(
                    {
                        "agent_name": "Tabular Anomaly Agent",
                        "issue_category": "tabular_metadata",
                        "issue_type": "statistical_anomaly",
                        "severity": "low",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "image_path": rec.relative_path or rec.filename,
                        "field_name": anom.get("column_name"),
                        "observed_value": str(anom.get("observed_value")),
                        "matched_record_id": None,
                        "matched_image_path": None,
                        "similarity_score": None,
                        "suggested_action": "manual_review",
                        "explanation": (
                            f"Numerical outlier in structured column '{anom.get('column_name')}' "
                            f"(value={anom.get('observed_value')}, score={anom.get('anomaly_score')})."
                        ),
                        "details": anom,
                    }
                )

        return {
            "issues": issues,
            "summary": {
                "total_issues": len(issues),
                "structured_columns_checked": structured_cols,
            },
        }

    return _execute_agent_node(state, "Tabular Metadata Agents", _run)


def _run_multimodal_audio_node(state: ImageSupervisorState) -> Dict[str, Any]:
    """Reuse shared Audio agents when a Multimodal dataset also contains audio references."""
    ds = state["preprocessed"]
    cfg = state.get("config") or {}
    if ds.dataset_mode != "multimodal" or not ds.records:
        return _execute_agent_node(
            state,
            "Audio Multimodal Agents",
            lambda: {"issues": [], "summary": {"skipped": True}},
        )

    raw_rows = [r.raw_record for r in ds.records if isinstance(r.raw_record, dict)]
    aud_detect = detect_audio_columns(
        columns=list(ds.available_columns or []),
        rows=raw_rows,
    )
    aud_col = aud_detect.get("audio_column")
    if not aud_col:
        return _execute_agent_node(
            state,
            "Audio Multimodal Agents",
            lambda: {"issues": [], "summary": {"skipped": True, "reason": "No audio column detected."}},
        )

    def _run() -> Dict[str, Any]:
        rel_lookup: Dict[str, str] = {}
        base_lookup: Dict[str, str] = {}
        if ds.extracted_dir and ds.extracted_dir.is_dir():
            for fp in ds.extracted_dir.rglob("*"):
                if fp.is_file():
                    rel = fp.relative_to(ds.extracted_dir).as_posix()
                    rel_lookup[rel.lower()] = rel
                    base_lookup.setdefault(fp.name.lower(), rel)

        audio_recs: List[PreprocessedAudioRecord] = []
        for rec in ds.records:
            raw = rec.raw_record or {}
            ref_val = raw.get(aud_col)
            ref_str = "" if ref_val is None else str(ref_val).strip()
            matched_rel, disk_path, ref_err = _resolve_image_reference(
                ref_val, ds.extracted_dir, rel_lookup, base_lookup
            )
            if disk_path is not None and disk_path.is_file():
                meta = inspect_single_audio_file(disk_path, declared_extension=disk_path.suffix.lstrip(".").lower())
                audio_recs.append(
                    PreprocessedAudioRecord(
                        record_id=rec.record_id,
                        row_number=rec.row_number,
                        relative_path=matched_rel or ref_str,
                        filename=disk_path.name,
                        audio_exists=bool(meta["audio_exists"]),
                        is_readable=bool(meta["is_readable"]),
                        is_corrupted=bool(meta["is_corrupted"]),
                        file_size=int(meta.get("file_size", 0)),
                        sha256_hash=meta.get("sha256_hash"),
                        audio_fingerprint=meta.get("audio_fingerprint"),
                        duration_seconds=meta.get("duration_seconds"),
                        sample_rate=meta.get("sample_rate"),
                        channels=meta.get("channels"),
                        bit_depth=meta.get("bit_depth"),
                        detected_format=meta.get("detected_format"),
                        declared_extension=meta.get("declared_extension"),
                        codec_info=meta.get("codec_info"),
                        peak_amplitude=meta.get("peak_amplitude"),
                        rms_volume_db=meta.get("rms_volume_db"),
                        silence_pct=meta.get("silence_pct"),
                        clipping_pct=meta.get("clipping_pct"),
                        noise_floor_db=meta.get("noise_floor_db"),
                        label=rec.label,
                        has_label_field=rec.has_label_field,
                        error_reason=meta.get("error_reason"),
                        raw_record=raw,
                        quality_metrics=dict(meta.get("quality_metrics") or {}),
                    )
                )
            else:
                audio_recs.append(
                    PreprocessedAudioRecord(
                        record_id=rec.record_id,
                        row_number=rec.row_number,
                        relative_path=ref_str or None,
                        filename=posixpath.basename(ref_str) if ref_str else f"missing_aud_{rec.row_number}",
                        audio_exists=False,
                        is_readable=False,
                        is_corrupted=False,
                        label=rec.label,
                        has_label_field=rec.has_label_field,
                        error_reason=ref_err or "missing_audio",
                        raw_record=raw,
                    )
                )

        shared_raw: List[Dict[str, Any]] = []
        shared_raw.extend(
            AudioIntegrityAgent().detect(audio_recs, dataset_mode="multimodal", has_annotations=True, config=cfg)["issues"]
        )
        shared_raw.extend(AudioDuplicateAgent().detect(audio_recs, config=cfg)["issues"])
        shared_raw.extend(AudioSignalQualityAgent().detect(audio_recs, config=cfg)["issues"])
        shared_raw.extend(
            AudioMetadataAgent().detect(
                audio_recs,
                dataset_mode="multimodal",
                transcript_column=ds.selected_text_column,
                label_column=ds.selected_label_column,
                config=cfg,
            )["issues"]
        )

        converted: List[Dict[str, Any]] = []
        for iss in shared_raw:
            converted.append(
                {
                    **iss,
                    "image_path": iss.get("audio_path"),
                    "matched_image_path": iss.get("matched_audio_path"),
                }
            )
        return {
            "issues": converted,
            "summary": {
                "audio_column": aud_col,
                "records_checked": len(audio_recs),
                "total_issues": len(converted),
            },
        }

    return _execute_agent_node(state, "Audio Multimodal Agents", _run)


def _aggregate_image_issues(state: ImageSupervisorState) -> Dict[str, Any]:
    ds = state["preprocessed"]
    raw_issues = state.get("raw_issues") or []
    agent_states = state.get("agent_states") or {}
    agent_summaries = state.get("agent_summaries") or {}

    seen_keys: set[Tuple[Any, ...]] = set()
    deduped: List[Dict[str, Any]] = []

    for iss in raw_issues:
        key = (
            iss.get("issue_category"),
            iss.get("issue_type"),
            iss.get("record_id"),
            iss.get("row_number"),
            iss.get("field_name"),
            iss.get("matched_record_id"),
        )
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(iss)

    category_counts = {
        "missing_image": 0,
        "duplicate_image": 0,
        "image_quality": 0,
        "image_format": 0,
        "image_label": 0,
        "text_metadata": 0,
        "tabular_metadata": 0,
    }
    duplicate_breakdown = {
        "exact_image_duplicate": 0,
        "near_image_duplicate": 0,
        "image_label_conflict": 0,
    }
    severity_counts = {"high": 0, "medium": 0, "low": 0}

    for iss in deduped:
        cat = iss.get("issue_category")
        if cat in category_counts:
            category_counts[cat] += 1
        itype = iss.get("issue_type")
        if itype in duplicate_breakdown:
            duplicate_breakdown[itype] += 1
        sev = iss.get("severity", "medium")
        severity_counts[sev] = severity_counts.get(sev, 0) + 1

    dup_summary = agent_summaries.get(DuplicateImageAgent.agent_name, {})
    label_summary = agent_summaries.get(ImageLabelAgent.agent_name, {})

    summary_report = {
        "dataset_mode": ds.dataset_mode,
        "total_records": len(ds.records),
        "total_images": sum(1 for r in ds.records if r.image_exists),
        "readable_images": sum(1 for r in ds.records if r.is_readable),
        "total_issues": len(deduped),
        "category_counts": category_counts,
        "duplicate_breakdown": duplicate_breakdown,
        "severity_counts": severity_counts,
        "agent_summaries": agent_summaries,
        "labels_evaluated": not bool(label_summary.get("skipped", False)),
        "near_duplicate_threshold": dup_summary.get("near_duplicate_threshold"),
        "phash_max_distance": dup_summary.get("phash_max_distance"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    _emit_progress(state, "aggregating_results", agent_states)
    return {
        "deduplicated_issues": deduped,
        "summary_report": summary_report,
    }


def _run_image_correction_node(state: ImageSupervisorState) -> Dict[str, Any]:
    if state.get("skip_correction_agent"):
        return {"correction_suggestions": []}

    name = ImageCorrectionAgent.agent_name
    ds = state["preprocessed"]
    issues = state.get("deduplicated_issues") or []
    cfg = state.get("config") or {}
    agent_states = dict(state.get("agent_states") or {})
    summary_report = dict(state.get("summary_report") or {})

    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    res = ImageCorrectionAgent().generate_suggestions(issues=issues, records=ds.records, config=cfg)
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    completed_at = datetime.now(timezone.utc)
    summary = dict(res.get("summary") or {})
    summary["duration_ms"] = duration_ms
    update_state = {
        name: {
            "status": "completed",
            "issues_found": len(res["suggestions"]),
            "error": None,
            "started_at": started_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "duration_ms": duration_ms,
            "summary": summary,
        }
    }
    agent_states.update(update_state)
    summary_report["correction_summary"] = summary
    _emit_progress(state, "generating_corrections", agent_states)
    return {
        "correction_suggestions": res["suggestions"],
        "agent_states": update_state,
        "agent_summaries": {name: summary},
        "summary_report": summary_report,
    }


def build_image_supervisor_graph():
    builder = StateGraph(ImageSupervisorState)
    builder.add_node("missing_image_agent", _run_missing_image_node)
    builder.add_node("duplicate_image_agent", _run_duplicate_image_node)
    builder.add_node("image_quality_agent", _run_quality_image_node)
    builder.add_node("image_format_agent", _run_format_image_node)
    builder.add_node("image_label_agent", _run_label_image_node)
    builder.add_node("aggregator", _aggregate_image_issues)
    builder.add_node("image_correction_agent", _run_image_correction_node)

    for node in (
        "missing_image_agent",
        "duplicate_image_agent",
        "image_quality_agent",
        "image_format_agent",
        "image_label_agent",
    ):
        builder.add_edge(START, node)
        builder.add_edge(node, "aggregator")

    builder.add_edge("aggregator", "image_correction_agent")
    builder.add_edge("image_correction_agent", END)
    return builder.compile()


def build_multimodal_supervisor_graph():
    builder = StateGraph(ImageSupervisorState)
    builder.add_node("missing_image_agent", _run_missing_image_node)
    builder.add_node("duplicate_image_agent", _run_duplicate_image_node)
    builder.add_node("image_quality_agent", _run_quality_image_node)
    builder.add_node("image_format_agent", _run_format_image_node)
    builder.add_node("image_label_agent", _run_label_image_node)
    builder.add_node("duplicate_text_agent", _run_multimodal_text_node)
    builder.add_node("tabular_metadata_agents", _run_multimodal_tabular_node)
    builder.add_node("audio_multimodal_agents", _run_multimodal_audio_node)
    builder.add_node("aggregator", _aggregate_image_issues)
    builder.add_node("image_correction_agent", _run_image_correction_node)

    for node in (
        "missing_image_agent",
        "duplicate_image_agent",
        "image_quality_agent",
        "image_format_agent",
        "image_label_agent",
        "duplicate_text_agent",
        "tabular_metadata_agents",
        "audio_multimodal_agents",
    ):
        builder.add_edge(START, node)
        builder.add_edge(node, "aggregator")

    builder.add_edge("aggregator", "image_correction_agent")
    builder.add_edge("image_correction_agent", END)
    return builder.compile()


_COMPILED_IMAGE_GRAPH = build_image_supervisor_graph()
_COMPILED_MULTIMODAL_GRAPH = build_multimodal_supervisor_graph()


def _invoke_graph(
    graph: Any,
    preprocessed: PreprocessedImageDataset,
    initial_agents: Dict[str, Dict[str, Any]],
    config: Optional[Dict[str, Any]] = None,
    progress_callback: Optional[ProgressCallback] = None,
    skip_correction_agent: bool = False,
) -> Dict[str, Any]:
    cb_id: Optional[str] = None
    if progress_callback is not None:
        cb_id = f"img_run_{threading.get_ident()}_{datetime.now(timezone.utc).timestamp()}"
        with _IMG_REGISTRY_LOCK:
            _IMG_CALLBACK_REGISTRY[cb_id] = progress_callback

    try:
        initial_state: ImageSupervisorState = {
            "callback_id": cb_id,
            "preprocessed": preprocessed,
            "dataset_mode": preprocessed.dataset_mode,
            "config": dict(config or {}),
            "agent_states": initial_agents,
            "raw_issues": [],
            "agent_summaries": {},
            "skip_correction_agent": skip_correction_agent,
        }
        final_state = graph.invoke(initial_state)
        return {
            "agent_states": final_state.get("agent_states", initial_agents),
            "issues": final_state.get("deduplicated_issues", []),
            "correction_suggestions": final_state.get("correction_suggestions", []),
            "summary_report": final_state.get("summary_report", {}),
        }
    finally:
        if cb_id is not None:
            with _IMG_REGISTRY_LOCK:
                _IMG_CALLBACK_REGISTRY.pop(cb_id, None)


def run_image_detection_pipeline(
    preprocessed: PreprocessedImageDataset,
    config: Optional[Dict[str, Any]] = None,
    progress_callback: Optional[ProgressCallback] = None,
    skip_correction_agent: bool = False,
) -> Dict[str, Any]:
    """Execute LangGraph multi-agent Image quality detection pipeline."""
    return _invoke_graph(
        _COMPILED_IMAGE_GRAPH,
        preprocessed=preprocessed,
        initial_agents=initial_image_agent_states(),
        config=config,
        progress_callback=progress_callback,
        skip_correction_agent=skip_correction_agent,
    )


def run_multimodal_detection_pipeline(
    preprocessed: PreprocessedImageDataset,
    config: Optional[Dict[str, Any]] = None,
    progress_callback: Optional[ProgressCallback] = None,
    skip_correction_agent: bool = False,
) -> Dict[str, Any]:
    """Execute LangGraph Multimodal pipeline coordinating shared Image, Text, and Tabular agents."""
    return _invoke_graph(
        _COMPILED_MULTIMODAL_GRAPH,
        preprocessed=preprocessed,
        initial_agents=initial_multimodal_agent_states(),
        config=config,
        progress_callback=progress_callback,
        skip_correction_agent=skip_correction_agent,
    )
