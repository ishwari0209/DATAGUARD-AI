from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.agents.supervisor_agent import initial_agent_states
from app.evaluation.benchmark_manager import (
    derive_annotations_from_clean_and_corrupted,
    parse_annotations_payload,
    summarize_annotations,
)
from app.evaluation.correction_metrics import _extract_dropped_orig_indices, evaluate_corrections
from app.evaluation.detection_metrics import evaluate_detection
from app.evaluation.efficiency_metrics import build_efficiency_result, run_timed_detection_pipeline
from app.evaluation.model_evaluation import evaluate_downstream_ml
from app.evaluation.preservation_metrics import evaluate_preservation
from app.models.analysis import (
    AgentFinding,
    AnalysisRun,
    CleanedDatasetExport,
    CorrectionSuggestion,
    DataQualityScore,
)
from app.models.dataset import Dataset
from app.models.evaluation import EvaluationBenchmark, EvaluationRun
from app.models.user import User
from app.services.analysis_service import (
    _apply_suggestions_core,
    _make_session_factory,
    read_full_dataset_from_disk,
)
from app.services.file_service import (
    delete_evaluation_file,
    delete_stored_file,
    resolve_safe_cleaned_path,
    resolve_safe_evaluation_path,
    resolve_safe_file_path,
    save_evaluation_file,
    save_validated_file,
)
from app.services.profiling_service import validate_and_profile_bytes


def create_benchmark_from_upload(
    name: str,
    description: Optional[str],
    corrupted_filename: Optional[str],
    corrupted_bytes: bytes,
    clean_filename: Optional[str],
    clean_bytes: Optional[bytes],
    annotations_json: Optional[str],
    max_bytes: int,
    max_mb: int,
    current_user: User,
    db: Session,
) -> EvaluationBenchmark:
    """
    Validate and store an immutable benchmark dataset (corrupted dataset, optional clean
    reference dataset, and explicit or auto-derived ground-truth annotations).
    """
    user_id = current_user.id
    # Release DB read transaction before heavy file validation/profiling
    db.rollback()

    corr_profiled = validate_and_profile_bytes(
        raw_filename=corrupted_filename,
        content=corrupted_bytes,
        max_bytes=max_bytes,
        max_mb=max_mb,
    )

    clean_profiled = None
    if clean_bytes is not None and len(clean_bytes) > 0:
        clean_profiled = validate_and_profile_bytes(
            raw_filename=clean_filename,
            content=clean_bytes,
            max_bytes=max_bytes,
            max_mb=max_mb,
        )

    explicit_annotations: List[Dict[str, Any]] = []
    if annotations_json and annotations_json.strip():
        try:
            explicit_annotations = parse_annotations_payload(annotations_json)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid ground-truth annotations JSON: {exc}",
            ) from exc

    corr_eval_stored, corr_eval_path = save_evaluation_file(
        corrupted_bytes, corr_profiled.file_type, prefix="corrupted"
    )
    # Also register corrupted dataset in Dataset storage so standard DataGuard runs work natively
    corr_ds_stored, corr_ds_rel = save_validated_file(corrupted_bytes, corr_profiled.file_type)

    clean_eval_stored: Optional[str] = None
    clean_eval_path = None
    if clean_profiled is not None and clean_bytes is not None:
        clean_eval_stored, clean_eval_path = save_evaluation_file(
            clean_bytes, clean_profiled.file_type, prefix="clean"
        )

    try:
        annotations = list(explicit_annotations)
        if not annotations and clean_eval_path is not None and clean_profiled is not None:
            clean_df = read_full_dataset_from_disk(clean_eval_path, clean_profiled.file_type)
            corr_df = read_full_dataset_from_disk(corr_eval_path, corr_profiled.file_type)
            annotations = derive_annotations_from_clean_and_corrupted(clean_df, corr_df)

        has_gt = bool(annotations)
        ann_summary = summarize_annotations(annotations)

        ds_record = Dataset(
            user_id=user_id,
            filename=corr_profiled.display_filename,
            stored_filename=corr_ds_stored,
            file_path=corr_ds_rel,
            file_type=corr_profiled.file_type,
            file_size=corr_profiled.file_size,
            total_rows=corr_profiled.total_rows,
            total_columns=corr_profiled.total_columns,
            upload_status="validated",
        )
        db.add(ds_record)
        db.flush()

        bench = EvaluationBenchmark(
            user_id=user_id,
            name=(name or corr_profiled.display_filename).strip()[:255],
            description=description,
            clean_filename=clean_profiled.display_filename if clean_profiled else None,
            clean_stored_filename=clean_eval_stored,
            clean_file_type=clean_profiled.file_type if clean_profiled else None,
            corrupted_dataset_id=ds_record.id,
            corrupted_filename=corr_profiled.display_filename,
            corrupted_stored_filename=corr_eval_stored,
            corrupted_file_type=corr_profiled.file_type,
            total_rows=corr_profiled.total_rows,
            total_columns=corr_profiled.total_columns,
            has_ground_truth=has_gt,
            ground_truth_annotations=annotations,
            annotation_summary=ann_summary,
        )
        db.add(bench)
        db.commit()
        db.refresh(bench)
        return bench
    except Exception:
        db.rollback()
        delete_evaluation_file(corr_eval_stored)
        delete_stored_file(corr_ds_stored)
        if clean_eval_stored:
            delete_evaluation_file(clean_eval_stored)
        raise


def run_comprehensive_evaluation(
    user_id: int,
    db: Session,
    benchmark_id: Optional[int] = None,
    dataset_id: Optional[int] = None,
    analysis_run_id: Optional[int] = None,
    cleaned_export_id: Optional[int] = None,
    auto_apply_mode: str = "safe_auto",
    target_column: Optional[str] = None,
    task_type: str = "auto",
    duplicate_columns: Optional[List[str]] = None,
    composite_key_columns: Optional[List[str]] = None,
    similarity_threshold: float = 0.85,
) -> EvaluationRun:
    """
    Execute a comprehensive 5-parameter DataGuard AI evaluation without modifying
    original uploaded datasets or holding DB connections during CPU/ML processing.
    """
    session_factory = _make_session_factory(db)
    limitations: List[str] = []

    # --- Phase 1: Resolve benchmark / dataset / existing run & release DB connection ---
    bench: Optional[EvaluationBenchmark] = None
    dataset: Optional[Dataset] = None
    existing_run: Optional[AnalysisRun] = None
    existing_export: Optional[CleanedDatasetExport] = None

    if benchmark_id is not None:
        bench = (
            db.query(EvaluationBenchmark)
            .filter(
                EvaluationBenchmark.id == benchmark_id,
                EvaluationBenchmark.user_id == user_id,
            )
            .first()
        )
        if bench is None:
            raise HTTPException(status_code=404, detail="Benchmark not found.")
        if bench.corrupted_dataset_id:
            dataset = (
                db.query(Dataset)
                .filter(Dataset.id == bench.corrupted_dataset_id, Dataset.user_id == user_id)
                .first()
            )
    elif analysis_run_id is not None:
        existing_run = (
            db.query(AnalysisRun)
            .filter(AnalysisRun.id == analysis_run_id, AnalysisRun.user_id == user_id)
            .first()
        )
        if existing_run is None:
            raise HTTPException(status_code=404, detail="Analysis run not found.")
        dataset = (
            db.query(Dataset)
            .filter(Dataset.id == existing_run.dataset_id, Dataset.user_id == user_id)
            .first()
        )
    elif dataset_id is not None:
        dataset = (
            db.query(Dataset)
            .filter(Dataset.id == dataset_id, Dataset.user_id == user_id)
            .first()
        )
        if dataset is None:
            raise HTTPException(status_code=404, detail="Dataset not found.")
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide benchmark_id, dataset_id, or analysis_run_id to run evaluation.",
        )

    if cleaned_export_id is not None:
        existing_export = (
            db.query(CleanedDatasetExport)
            .filter(
                CleanedDatasetExport.id == cleaned_export_id,
                CleanedDatasetExport.user_id == user_id,
            )
            .first()
        )
        if existing_export is None:
            raise HTTPException(status_code=404, detail="Cleaned dataset export not found.")

    # Historical efficiency points for dataset size comparison
    prev_evals = (
        db.query(EvaluationRun)
        .filter(EvaluationRun.user_id == user_id, EvaluationRun.status == "completed")
        .order_by(desc(EvaluationRun.created_at))
        .limit(12)
        .all()
    )
    historical_points = [
        {
            "evaluation_id": e.id,
            "dataset_name": e.dataset_name,
            "dataset_rows": e.dataset_rows,
            "dataset_columns": e.dataset_columns,
            "total_processing_time_ms": (e.efficiency_metrics or {}).get("total_processing_time_ms", 0.0),
            "errors_detected": (e.efficiency_metrics or {}).get("errors_detected", 0),
        }
        for e in prev_evals
    ]

    # Snapshot plain values
    has_ground_truth = bool(bench and bench.has_ground_truth and bench.ground_truth_annotations)
    annotations = list(bench.ground_truth_annotations or []) if bench else []
    dataset_name = bench.name if bench else (dataset.filename if dataset else "Dataset")
    dataset_id_val = dataset.id if dataset else None
    bench_id_val = bench.id if bench else None

    if bench is not None:
        source_path = resolve_safe_evaluation_path(bench.corrupted_stored_filename)
        source_file_type = bench.corrupted_file_type
    elif dataset is not None:
        source_path = resolve_safe_file_path(dataset.stored_filename)
        source_file_type = dataset.file_type
    else:
        raise HTTPException(status_code=404, detail="Target dataset file not found.")

    existing_run_id = existing_run.id if existing_run else None
    existing_export_stored = existing_export.stored_filename if existing_export else None
    existing_export_id_val = existing_export.id if existing_export else None

    # Fetch user record snapshot for persistence if creating an analysis run / export
    user_obj = db.query(User).filter(User.id == user_id).first()
    if user_obj is None:
        raise HTTPException(status_code=401, detail="Authenticated user not found.")

    # Release DB connection before CPU / Pandas / ML work
    db.rollback()
    db.close()

    # --- Phase 2: Run timed multi-agent detection pipeline off-DB ---
    corrupted_df = read_full_dataset_from_disk(source_path, source_file_type).reset_index(drop=True)
    n_rows, n_cols = int(corrupted_df.shape[0]), int(corrupted_df.shape[1])

    pipeline_out, timings_ms, peak_mb = run_timed_detection_pipeline(
        df=corrupted_df,
        filename=dataset_name,
        duplicate_columns=duplicate_columns,
        composite_key_columns=composite_key_columns,
        similarity_threshold=similarity_threshold,
    )

    missing_report = pipeline_out["missing_report"]
    duplicate_report = pipeline_out["duplicate_report"]
    anomaly_report = pipeline_out["anomaly_report"]
    correction_out = pipeline_out["correction_out"]
    combined_findings = pipeline_out["combined_findings"]
    scored = pipeline_out["scored"]

    # Parameter A: Error Detection Evaluation
    detection_metrics = evaluate_detection(
        has_ground_truth=has_ground_truth,
        annotations=annotations,
        missing_report=missing_report,
        duplicate_report=duplicate_report,
        anomaly_report=anomaly_report,
    )
    if not detection_metrics["available"] and detection_metrics.get("reason"):
        limitations.append(detection_metrics["reason"])

    # Persist an AnalysisRun if none was passed and we have a registered Dataset,
    # and apply eligible corrections onto a separate cleaned export if requested.
    run_id_to_link: Optional[int] = existing_run_id
    cleaned_export_id_to_link: Optional[int] = existing_export_id_val
    persisted_suggestions: List[CorrectionSuggestion] = []
    cleaned_df: Optional[pd.DataFrame] = None

    if existing_run_id is None and dataset_id_val is not None:
        with session_factory() as write_db:
            new_run = AnalysisRun(
                dataset_id=dataset_id_val,
                user_id=user_id,
                status="completed",
                current_stage="completed",
                dataset_version="v1 (Original)",
                run_mode="evaluation_benchmark" if bench_id_val else "initial_analysis",
                agent_states={
                    k: {"status": "completed", "message": "Executed via Evaluation Engine", "summary": ""}
                    for k in initial_agent_states().keys()
                },
                summary_report={
                    "executive_summary": correction_out.get("executive_summary", ""),
                    "total_issues": len(combined_findings),
                },
                total_issues=len(combined_findings),
                affected_rows=len(
                    set(missing_report.get("affected_rows", []))
                    | set(duplicate_report.get("affected_rows", []))
                    | set(anomaly_report.get("affected_rows", []))
                ),
                completed_at=datetime.now(timezone.utc),
            )
            write_db.add(new_run)
            write_db.flush()

            for item in combined_findings:
                write_db.add(
                    AgentFinding(
                        analysis_run_id=new_run.id,
                        agent_name=item["agent_name"],
                        issue_type=item["issue_type"],
                        severity=item["severity"],
                        column_name=item.get("column_name"),
                        row_number=item.get("row_number"),
                        affected_count=int(item.get("affected_count", 1)),
                        affected_percentage=item.get("affected_percentage"),
                        observed_value=item.get("observed_value"),
                        score_or_metric=item.get("score_or_metric"),
                        title=item["title"],
                        description=item["description"],
                        recommendation=item["recommendation"],
                        details=item.get("details", {}),
                    )
                )

            qs = scored.get("quality_score", {})
            if qs:
                write_db.add(
                    DataQualityScore(
                        analysis_run_id=new_run.id,
                        overall_score=float(qs["overall_score"]),
                        completeness_score=float(qs["completeness_score"]),
                        uniqueness_score=float(qs["uniqueness_score"]),
                        validity_score=float(qs["validity_score"]),
                        consistency_score=float(qs["consistency_score"]),
                        severity_breakdown=qs.get("severity_breakdown", {}),
                        formula_notes=qs.get("formula_notes", ""),
                    )
                )

            for sp in correction_out.get("suggestions", []):
                s_status = "pending"
                if auto_apply_mode == "safe_auto" and sp.get("action_type") not in (
                    "manual_review",
                    "preserve_missing",
                    "keep_all",
                    "mark_not_duplicate",
                ):
                    s_status = "approved"
                sugg_row = CorrectionSuggestion(
                    analysis_run_id=new_run.id,
                    dataset_id=dataset_id_val,
                    agent_source=sp.get("agent_source", "data_correction"),
                    issue_category=sp["issue_category"],
                    severity=sp["severity"],
                    target_column=sp.get("target_column"),
                    row_number=sp.get("row_number"),
                    action_type=sp["action_type"],
                    original_value=sp.get("original_value"),
                    proposed_value=sp.get("proposed_value"),
                    strategy=sp["strategy"],
                    explanation=sp["explanation"],
                    ai_generated=bool(sp.get("ai_generated", False)),
                    explanation_source=sp.get("explanation_source", "Python Rules"),
                    evidence=sp.get("evidence", {}),
                    status=s_status,
                )
                write_db.add(sugg_row)
            write_db.commit()
            run_id_to_link = new_run.id

    # If existing_run_id or newly created run_id_to_link exists, check/apply corrections onto separate cleaned export
    if existing_export_stored is not None:
        cleaned_df = read_full_dataset_from_disk(
            resolve_safe_cleaned_path(existing_export_stored),
            source_file_type,
        ).reset_index(drop=True)

    if run_id_to_link is not None:
        with session_factory() as run_db:
            run_obj = run_db.query(AnalysisRun).filter(AnalysisRun.id == run_id_to_link).first()
            ds_obj = run_db.query(Dataset).filter(Dataset.id == dataset_id_val).first() if dataset_id_val else None
            usr_obj = run_db.query(User).filter(User.id == user_id).first()
            all_suggs = (
                run_db.query(CorrectionSuggestion)
                .filter(CorrectionSuggestion.analysis_run_id == run_id_to_link)
                .order_by(CorrectionSuggestion.id.asc())
                .all()
            )
            if cleaned_df is None and auto_apply_mode in ("safe_auto", "approved") and run_obj and ds_obj and usr_obj:
                approved_suggs = [s for s in all_suggs if s.status == "approved"]
                if approved_suggs:
                    t_apply = time.perf_counter()
                    # Note: _apply_suggestions_core handles releasing run_db before Pandas and persisting via a fresh session
                    export_rec, _ = _apply_suggestions_core(
                        run=run_obj,
                        dataset=ds_obj,
                        target_suggestions=approved_suggs,
                        current_user=usr_obj,
                        db=run_db,
                    )
                    timings_ms["correction_application"] = round((time.perf_counter() - t_apply) * 1000.0, 3)
                    cleaned_export_id_to_link = export_rec.id
                    cleaned_df = read_full_dataset_from_disk(
                        resolve_safe_cleaned_path(export_rec.stored_filename),
                        export_rec.file_type,
                    ).reset_index(drop=True)
                elif cleaned_export_id_to_link is None:
                    latest_exp = (
                        run_db.query(CleanedDatasetExport)
                        .filter(CleanedDatasetExport.analysis_run_id == run_id_to_link)
                        .order_by(desc(CleanedDatasetExport.id))
                        .first()
                    )
                    if latest_exp is not None:
                        cleaned_export_id_to_link = latest_exp.id
                        cleaned_df = read_full_dataset_from_disk(
                            resolve_safe_cleaned_path(latest_exp.stored_filename),
                            latest_exp.file_type,
                        ).reset_index(drop=True)

        # Reload fresh persisted suggestions snapshot
        with session_factory() as snap_db:
            rows = (
                snap_db.query(CorrectionSuggestion)
                .filter(CorrectionSuggestion.analysis_run_id == run_id_to_link)
                .order_by(CorrectionSuggestion.id.asc())
                .all()
            )
            persisted_suggestions = [
                {
                    "id": s.id,
                    "agent_source": s.agent_source,
                    "issue_category": s.issue_category,
                    "target_column": s.target_column,
                    "row_number": s.row_number,
                    "action_type": s.action_type,
                    "original_value": s.original_value,
                    "proposed_value": s.proposed_value,
                    "status": s.status,
                    "evidence": dict(s.evidence or {}),
                }
                for s in rows
            ]
    else:
        persisted_suggestions = list(correction_out.get("suggestions", []))

    # Parameter B: Correction Accuracy
    correction_metrics = evaluate_corrections(
        has_ground_truth=has_ground_truth,
        annotations=annotations,
        suggestions=persisted_suggestions,
        corrupted_df=corrupted_df,
        cleaned_df=cleaned_df,
    )
    if not correction_metrics["available"] and correction_metrics.get("reason"):
        limitations.append(correction_metrics["reason"])
    elif correction_metrics.get("reason"):
        limitations.append(correction_metrics["reason"])

    # Parameter C: Preservation of Valid Data
    preservation_metrics = evaluate_preservation(
        original_df=corrupted_df,
        cleaned_df=cleaned_df,
        has_ground_truth=has_ground_truth,
        annotations=annotations,
        suggestions=persisted_suggestions,
    )
    if not preservation_metrics["available"] and preservation_metrics.get("reason"):
        limitations.append(preservation_metrics["reason"])
    elif preservation_metrics.get("reason"):
        limitations.append(preservation_metrics["reason"])

    # Parameter D: Processing Efficiency
    efficiency_metrics = build_efficiency_result(
        dataset_rows=n_rows,
        dataset_columns=n_cols,
        timings_ms=timings_ms,
        peak_memory_mb=peak_mb,
        errors_detected=len(combined_findings),
        corrections_suggested=correction_metrics.get("total_suggested_corrections", 0),
        corrections_applied=correction_metrics.get("total_applied_corrections", 0),
        measured_live=True,
        historical_points=historical_points,
    )

    # Parameter E: Downstream ML Model Performance
    dropped_indices = _extract_dropped_orig_indices(persisted_suggestions)
    model_metrics = evaluate_downstream_ml(
        original_df=corrupted_df,
        cleaned_df=cleaned_df,
        target_column=target_column,
        task_type=task_type,
        dropped_indices_0based=dropped_indices,
    )
    if not model_metrics["available"] and model_metrics.get("reason"):
        limitations.append(f"ML Evaluation: {model_metrics['reason']}")

    # Deduplicate limitations preserving order
    unique_limitations = list(dict.fromkeys(limitations))

    # --- Phase 3: Persist EvaluationRun in a short-lived session ---
    with session_factory() as eval_db:
        eval_run = EvaluationRun(
            user_id=user_id,
            benchmark_id=bench_id_val,
            dataset_id=dataset_id_val,
            analysis_run_id=run_id_to_link,
            cleaned_export_id=cleaned_export_id_to_link,
            dataset_name=dataset_name[:255],
            dataset_rows=n_rows,
            dataset_columns=n_cols,
            has_ground_truth=has_ground_truth,
            status="completed",
            detection_metrics=detection_metrics,
            correction_metrics=correction_metrics,
            preservation_metrics=preservation_metrics,
            efficiency_metrics=efficiency_metrics,
            model_performance_metrics=model_metrics,
            limitations=unique_limitations,
        )
        eval_db.add(eval_run)
        eval_db.commit()
        eval_db.refresh(eval_run)

        # Append current run into size_comparison so the run itself appears in charts immediately
        eff_copy = dict(eval_run.efficiency_metrics or {})
        pts = list(eff_copy.get("size_comparison") or [])
        pts.insert(
            0,
            {
                "evaluation_id": eval_run.id,
                "dataset_name": eval_run.dataset_name,
                "dataset_rows": eval_run.dataset_rows,
                "dataset_columns": eval_run.dataset_columns,
                "total_processing_time_ms": eff_copy.get("total_processing_time_ms", 0.0),
                "errors_detected": eff_copy.get("errors_detected", 0),
            },
        )
        eff_copy["size_comparison"] = pts[:12]
        eval_run.efficiency_metrics = eff_copy
        eval_db.commit()
        eval_db.refresh(eval_run)
        eval_db.expunge(eval_run)
        return eval_run


def build_evaluation_report_markdown(eval_run: EvaluationRun) -> str:
    """Generate a structured Markdown evaluation report distinguishing measured vs unavailable metrics."""
    det = eval_run.detection_metrics or {}
    corr = eval_run.correction_metrics or {}
    pres = eval_run.preservation_metrics or {}
    eff = eval_run.efficiency_metrics or {}
    ml = eval_run.model_performance_metrics or {}
    lims = eval_run.limitations or []

    lines = [
        f"# DataGuard AI Evaluation Report (Run #{eval_run.id})",
        "",
        "## 1. Dataset & Evaluation Metadata",
        f"- **Dataset:** {eval_run.dataset_name}",
        f"- **Dimensions:** {eval_run.dataset_rows} rows x {eval_run.dataset_columns} columns",
        f"- **Evaluation Date:** {eval_run.created_at.isoformat()}",
        f"- **Ground Truth Available:** {'Yes' if eval_run.has_ground_truth else 'No'}",
        "",
        "## 2. Error Detection Evaluation",
    ]
    if det.get("available"):
        ov = det.get("overall", {})
        lines.append(
            f"- **Overall:** Precision={ov.get('precision')}, Recall={ov.get('recall')}, "
            f"F1={ov.get('f1_score')} (TP={ov.get('tp')}, FP={ov.get('fp')}, FN={ov.get('fn')})"
        )
        for agent_info in (det.get("agents") or {}).values():
            lines.append(
                f"- **{agent_info.get('label')}:** Precision={agent_info.get('precision')}, "
                f"Recall={agent_info.get('recall')}, F1={agent_info.get('f1_score')} "
                f"(TP={agent_info.get('tp')}, FP={agent_info.get('fp')}, FN={agent_info.get('fn')})"
            )
    else:
        lines.append(f"- **Unavailable:** {det.get('reason', 'Ground truth not provided.')}")

    lines.extend(["", "## 3. Correction Accuracy"])
    if corr.get("available"):
        lines.extend(
            [
                f"- **Applied Correction Accuracy:** {corr.get('correction_accuracy')}% "
                f"({corr.get('correct_corrections')}/{corr.get('total_evaluated_corrections')})",
                f"- **Suggested Correction Accuracy:** {corr.get('suggested_accuracy')}%",
                f"- **Total Ground-Truth Errors:** {corr.get('total_ground_truth_errors')}",
                f"- **Incorrect Corrections:** {corr.get('incorrect_corrections_count')}",
                f"- **Unresolved Errors:** {corr.get('unresolved_errors_count')}",
            ]
        )
    else:
        lines.append(f"- **Unavailable:** {corr.get('reason', 'Ground truth not provided.')}")

    lines.extend(["", "## 4. Valid Data Preservation"])
    if pres.get("available"):
        lines.extend(
            [
                f"- **Preservation Rate:** {pres.get('preservation_rate')}%",
                f"- **Valid Cells Preserved:** {pres.get('preserved_valid_cells')} / {pres.get('total_original_valid_cells')}",
                f"- **Accidentally Modified Valid Cells:** {pres.get('modified_valid_cells_count')}",
                f"- **Unintentionally Deleted Valid Rows:** {pres.get('unintended_deleted_rows_count')}",
            ]
        )
    else:
        lines.append(f"- **Unavailable:** {pres.get('reason', 'No cleaned export available.')}")

    lines.extend(
        [
            "",
            "## 5. Processing Efficiency",
            f"- **Total Processing Time:** {eff.get('total_processing_time_ms')} ms ({eff.get('total_processing_time_seconds')} s)",
            f"- **Peak Python Heap Memory:** {eff.get('peak_memory_mb')} MB",
            f"- **Errors Detected:** {eff.get('errors_detected')}",
            f"- **Corrections Applied:** {eff.get('corrections_applied')}",
        ]
    )
    for st in eff.get("agent_timings", []):
        lines.append(f"  - {st.get('label')}: {st.get('duration_ms')} ms ({st.get('share_pct')}%)")

    lines.extend(["", "## 6. Downstream ML Performance Comparison"])
    if ml.get("available"):
        lines.extend(
            [
                f"- **Task Type:** {ml.get('task_type')} | **Target:** `{ml.get('target_column')}` | **Model:** {ml.get('model_name')}",
                f"- **Split:** {ml.get('train_samples')} train / {ml.get('test_samples')} test (identical zero-leakage split)",
                f"- **Before Cleaning:** {json.dumps(ml.get('before_cleaning', {}))}",
                f"- **After Cleaning:** {json.dumps(ml.get('after_cleaning', {}))}",
                f"- **Summary:** {ml.get('summary')}",
            ]
        )
    else:
        lines.append(f"- **Unavailable:** {ml.get('reason', 'Not evaluated.')}")

    lines.extend(["", "## 7. Limitations & Unavailable Metrics"])
    if lims:
        for lim in lims:
            lines.append(f"- {lim}")
    else:
        lines.append("- None recorded; all five evaluation parameters were measured.")

    return "\n".join(lines) + "\n"
