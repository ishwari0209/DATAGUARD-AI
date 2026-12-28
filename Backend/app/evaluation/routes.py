import json
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import PlainTextResponse
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import get_current_user
from app.database.connection import get_db
from app.evaluation.completed_run_evaluator import list_completed_pipeline_runs
from app.evaluation.evaluation_engine import (
    build_evaluation_report_markdown,
    create_benchmark_from_upload,
    run_comprehensive_evaluation,
)
from app.evaluation.schemas import (
    BenchmarkDetailResponse,
    BenchmarkRead,
    BenchmarkUploadResponse,
    CompletedPipelineRunOption,
    CorrectionEvaluationResult,
    DetectionEvaluationResult,
    EfficiencyEvaluationResult,
    EvaluationRunRead,
    EvaluationRunRequest,
    EvaluationStatusResponse,
    ModelPerformanceComparisonResult,
    PreservationEvaluationResult,
)
from app.models.evaluation import EvaluationBenchmark, EvaluationRun
from app.models.user import User

router = APIRouter(prefix="/evaluation", tags=["Evaluation Engine"])


def _get_owned_evaluation(eval_id: int, current_user: User, db: Session) -> EvaluationRun:
    rec = (
        db.query(EvaluationRun)
        .filter(EvaluationRun.id == eval_id, EvaluationRun.user_id == current_user.id)
        .first()
    )
    if rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evaluation run not found.",
        )
    return rec


async def _read_upload_bounded(upload: UploadFile, max_bytes: int, max_mb: int) -> bytes:
    chunks: List[bytes] = []
    total = 0
    chunk_size = 1024 * 1024
    try:
        while True:
            chunk = await upload.read(chunk_size)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(
                    status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
                    detail=f"File exceeds maximum allowed size of {max_mb} MB.",
                )
            chunks.append(chunk)
    finally:
        await upload.close()
    return b"".join(chunks)


@router.post(
    "/benchmark/upload",
    response_model=BenchmarkUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_evaluation_benchmark(
    corrupted_file: UploadFile = File(...),
    clean_file: Optional[UploadFile] = File(default=None),
    cleaned_file: Optional[UploadFile] = File(default=None),
    name: str = Form(default=""),
    description: Optional[str] = Form(default=None),
    annotations_json: Optional[str] = Form(default=None),
    dataset_type_hint: Optional[str] = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BenchmarkUploadResponse:
    """
    Upload a corrupted dataset along with an optional clean reference dataset,
    an optional pre-cleaned AI output dataset, and/or JSON ground-truth error
    annotations across all supported DataGuard AI dataset types.
    """
    settings = get_settings()
    max_bytes = settings.max_upload_size_bytes
    corrupted_bytes = await _read_upload_bounded(corrupted_file, max_bytes, settings.MAX_UPLOAD_SIZE_MB)
    clean_bytes = (
        await _read_upload_bounded(clean_file, max_bytes, settings.MAX_UPLOAD_SIZE_MB)
        if clean_file is not None and clean_file.filename
        else None
    )
    cleaned_bytes = (
        await _read_upload_bounded(cleaned_file, max_bytes, settings.MAX_UPLOAD_SIZE_MB)
        if cleaned_file is not None and cleaned_file.filename
        else None
    )

    bench = create_benchmark_from_upload(
        name=name,
        description=description,
        corrupted_filename=corrupted_file.filename,
        corrupted_bytes=corrupted_bytes,
        clean_filename=clean_file.filename if clean_file and clean_file.filename else None,
        clean_bytes=clean_bytes,
        cleaned_filename=cleaned_file.filename if cleaned_file and cleaned_file.filename else None,
        cleaned_bytes=cleaned_bytes,
        annotations_json=annotations_json,
        max_bytes=max_bytes,
        max_mb=settings.MAX_UPLOAD_SIZE_MB,
        current_user=current_user,
        db=db,
        dataset_type_hint=dataset_type_hint,
    )
    return BenchmarkUploadResponse(
        message="Evaluation benchmark uploaded successfully.",
        benchmark=BenchmarkRead.model_validate(bench),
        annotations_count=len(bench.ground_truth_annotations or []),
    )


@router.get("/completed-runs", response_model=List[CompletedPipelineRunOption])
def list_completed_runs_for_evaluation(
    dataset_type: Optional[Literal["tabular", "text", "conversational", "image", "audio", "multimodal"]] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[CompletedPipelineRunOption]:
    """List completed pipeline analysis runs and their cleaned exports for read-only evaluation."""
    items = list_completed_pipeline_runs(
        user_id=current_user.id,
        db=db,
        dataset_type=dataset_type,
    )
    return [CompletedPipelineRunOption(**item) for item in items]


@router.get("/benchmarks", response_model=List[BenchmarkRead])
def list_evaluation_benchmarks(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[BenchmarkRead]:
    """List ground-truth benchmarks owned by the authenticated user."""
    items = (
        db.query(EvaluationBenchmark)
        .filter(EvaluationBenchmark.user_id == current_user.id)
        .order_by(desc(EvaluationBenchmark.created_at), desc(EvaluationBenchmark.id))
        .all()
    )
    return [BenchmarkRead.model_validate(b) for b in items]


@router.get("/benchmarks/{benchmark_id}", response_model=BenchmarkDetailResponse)
def get_evaluation_benchmark(
    benchmark_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BenchmarkDetailResponse:
    """Return benchmark metadata and ground-truth annotations."""
    bench = (
        db.query(EvaluationBenchmark)
        .filter(
            EvaluationBenchmark.id == benchmark_id,
            EvaluationBenchmark.user_id == current_user.id,
        )
        .first()
    )
    if bench is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Benchmark not found.")
    return BenchmarkDetailResponse.model_validate(bench)


@router.post("/run", response_model=EvaluationRunRead, status_code=status.HTTP_201_CREATED)
def run_evaluation_endpoint(
    payload: EvaluationRunRequest,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> EvaluationRunRead:
    """Execute the Modality-Aware DataGuard AI Evaluation Engine (sync or background async)."""
    eval_run = run_comprehensive_evaluation(
        user_id=current_user.id,
        db=db,
        benchmark_id=payload.benchmark_id,
        dataset_id=payload.dataset_id,
        source_dataset_type=payload.source_dataset_type,
        analysis_run_id=payload.analysis_run_id,
        cleaned_export_id=payload.cleaned_export_id,
        auto_apply_mode=payload.auto_apply_mode,
        target_column=payload.target_column,
        task_type=payload.task_type,
        duplicate_columns=payload.duplicate_columns,
        composite_key_columns=payload.composite_key_columns,
        similarity_threshold=payload.similarity_threshold,
        modality_config=payload.modality_config,
        async_execution=payload.async_execution,
        background_tasks=background_tasks,
    )
    return EvaluationRunRead.model_validate(eval_run)


@router.get("/{evaluation_id}/status", response_model=EvaluationStatusResponse)
def get_evaluation_status(
    evaluation_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> EvaluationStatusResponse:
    """Poll real 8-stage evaluation progress and per-agent execution status."""
    rec = _get_owned_evaluation(evaluation_id, current_user, db)
    return EvaluationStatusResponse.model_validate(rec)


@router.get("/history", response_model=List[EvaluationRunRead])
def list_evaluation_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[EvaluationRunRead]:
    """List persisted evaluation runs for the authenticated user."""
    runs = (
        db.query(EvaluationRun)
        .filter(EvaluationRun.user_id == current_user.id)
        .order_by(desc(EvaluationRun.created_at), desc(EvaluationRun.id))
        .all()
    )
    return [EvaluationRunRead.model_validate(r) for r in runs]


@router.get("/{evaluation_id}", response_model=EvaluationRunRead)
def get_evaluation_run(
    evaluation_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> EvaluationRunRead:
    """Fetch complete persisted results for an evaluation run."""
    rec = _get_owned_evaluation(evaluation_id, current_user, db)
    return EvaluationRunRead.model_validate(rec)


@router.get("/{evaluation_id}/detection", response_model=DetectionEvaluationResult)
def get_evaluation_detection(
    evaluation_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DetectionEvaluationResult:
    rec = _get_owned_evaluation(evaluation_id, current_user, db)
    return DetectionEvaluationResult(**(rec.detection_metrics or {"available": False}))


@router.get("/{evaluation_id}/corrections", response_model=CorrectionEvaluationResult)
def get_evaluation_corrections(
    evaluation_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CorrectionEvaluationResult:
    rec = _get_owned_evaluation(evaluation_id, current_user, db)
    return CorrectionEvaluationResult(**(rec.correction_metrics or {"available": False}))


@router.get("/{evaluation_id}/preservation", response_model=PreservationEvaluationResult)
def get_evaluation_preservation(
    evaluation_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> PreservationEvaluationResult:
    rec = _get_owned_evaluation(evaluation_id, current_user, db)
    return PreservationEvaluationResult(**(rec.preservation_metrics or {"available": False}))


@router.get("/{evaluation_id}/efficiency", response_model=EfficiencyEvaluationResult)
def get_evaluation_efficiency(
    evaluation_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> EfficiencyEvaluationResult:
    rec = _get_owned_evaluation(evaluation_id, current_user, db)
    return EfficiencyEvaluationResult(**(rec.efficiency_metrics or {"available": False}))


@router.get("/{evaluation_id}/model-performance", response_model=ModelPerformanceComparisonResult)
def get_evaluation_model_performance(
    evaluation_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ModelPerformanceComparisonResult:
    rec = _get_owned_evaluation(evaluation_id, current_user, db)
    return ModelPerformanceComparisonResult(**(rec.model_performance_metrics or {"available": False}))


@router.get("/{evaluation_id}/report")
def download_evaluation_report(
    evaluation_id: int,
    format: Literal["json", "markdown"] = Query(default="markdown"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Download a comprehensive evaluation report (Markdown or JSON)."""
    rec = _get_owned_evaluation(evaluation_id, current_user, db)
    if format == "json":
        payload = EvaluationRunRead.model_validate(rec).model_dump(mode="json")
        return PlainTextResponse(
            content=json.dumps(payload, indent=2),
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="dataguard_evaluation_{rec.id}.json"'
            },
        )
    md = build_evaluation_report_markdown(rec)
    return PlainTextResponse(
        content=md,
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="dataguard_evaluation_{rec.id}.md"'
        },
    )
