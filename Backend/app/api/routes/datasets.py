from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import asc, desc
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import get_current_user
from app.database.connection import get_db
from app.models.analysis import AnalysisRun, CleanedDatasetExport, CorrectionSuggestion
from app.models.dataset import Dataset
from app.models.user import User
from app.schemas.analysis import (
    DatasetColumnsResponse,
    DatasetValidationRuleRead,
    ValidationRuleCreateRequest,
    ValidationRulesResponse,
    ValidationRuleUpdateRequest,
)
from app.schemas.dataset import (
    DashboardStats,
    DatasetDetailResponse,
    DatasetListResponse,
    DatasetPreviewResponse,
    DatasetRead,
    DeleteDatasetResponse,
)
from app.services.analysis_service import (
    create_custom_validation_rule,
    delete_dataset_validation_rule,
    get_dataset_columns_profile,
    list_dataset_validation_rules,
    suggest_rules_for_dataset,
    update_dataset_validation_rule,
)
from app.services.file_service import (
    delete_cleaned_file,
    delete_stored_file,
    resolve_safe_file_path,
)
from app.services.profiling_service import get_dataset_preview_from_disk
from app.utils.validators import detect_csv_delimiter_from_bytes, format_delimiter_label

router = APIRouter(prefix="/datasets", tags=["Datasets"])


def _get_owned_dataset(dataset_id: int, current_user: User, db: Session) -> Dataset:
    """Fetch a dataset ensuring strict user-level ownership."""
    dataset = (
        db.query(Dataset)
        .filter(Dataset.id == dataset_id, Dataset.user_id == current_user.id)
        .first()
    )
    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found.",
        )
    return dataset


@router.get("", response_model=DatasetListResponse)
def list_datasets(
    search: Optional[str] = Query(default=None, max_length=120),
    date_filter: Literal["all", "today", "7d", "30d"] = Query(default="all"),
    sort_by: Literal["created_at", "filename", "file_size", "total_rows"] = Query(
        default="created_at"
    ),
    sort_order: Literal["asc", "desc"] = Query(default="desc"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DatasetListResponse:
    """List datasets owned by the authenticated user with search, date filtering, and sorting."""
    base_query = db.query(Dataset).filter(Dataset.user_id == current_user.id)
    total_owned = base_query.count()

    filtered_query = base_query
    if search and search.strip():
        pattern = f"%{search.strip()}%"
        filtered_query = filtered_query.filter(Dataset.filename.ilike(pattern))

    now = datetime.now(timezone.utc)
    if date_filter == "today":
        start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
        filtered_query = filtered_query.filter(Dataset.created_at >= start_of_day)
    elif date_filter == "7d":
        filtered_query = filtered_query.filter(Dataset.created_at >= now - timedelta(days=7))
    elif date_filter == "30d":
        filtered_query = filtered_query.filter(Dataset.created_at >= now - timedelta(days=30))

    sort_columns = {
        "created_at": Dataset.created_at,
        "filename": Dataset.filename,
        "file_size": Dataset.file_size,
        "total_rows": Dataset.total_rows,
    }
    sort_column = sort_columns[sort_by]
    order_fn = asc if sort_order == "asc" else desc
    datasets = filtered_query.order_by(order_fn(sort_column), desc(Dataset.id)).all()

    completed_runs = (
        db.query(AnalysisRun)
        .filter(
            AnalysisRun.user_id == current_user.id,
            AnalysisRun.status == "completed",
        )
        .order_by(desc(AnalysisRun.created_at), desc(AnalysisRun.id))
        .all()
    )
    latest_by_dataset = {}
    for run in completed_runs:
        if run.dataset_id not in latest_by_dataset:
            latest_by_dataset[run.dataset_id] = run

    datasets_analyzed = len(latest_by_dataset)
    issues_detected = sum(r.total_issues for r in latest_by_dataset.values())
    corrections_approved = (
        db.query(CorrectionSuggestion)
        .join(AnalysisRun, CorrectionSuggestion.analysis_run_id == AnalysisRun.id)
        .filter(
            AnalysisRun.user_id == current_user.id,
            CorrectionSuggestion.status.in_(["approved", "applied"]),
        )
        .count()
    )

    return DatasetListResponse(
        datasets=[DatasetRead.model_validate(ds) for ds in datasets],
        total_count=len(datasets),
        stats=DashboardStats(
            total_datasets=total_owned,
            datasets_analyzed=datasets_analyzed,
            issues_detected=issues_detected,
            corrections_approved=corrections_approved,
        ),
    )


@router.get("/{dataset_id}", response_model=DatasetDetailResponse)
def get_dataset_detail(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DatasetDetailResponse:
    """Return metadata and column schema for a specific user-owned dataset."""
    dataset = _get_owned_dataset(dataset_id, current_user, db)
    stored_filename = dataset.stored_filename
    file_type = dataset.file_type
    csv_delimiter = getattr(dataset, "csv_delimiter", None)
    dataset_data = DatasetRead.model_validate(dataset).model_dump()
    db.rollback()

    file_path = resolve_safe_file_path(stored_filename)
    columns, _ = get_dataset_preview_from_disk(
        file_path=file_path,
        file_type=file_type,
        limit=1,
        delimiter=csv_delimiter,
    )
    return DatasetDetailResponse(**dataset_data, columns=columns)


@router.get("/{dataset_id}/preview", response_model=DatasetPreviewResponse)
def preview_dataset(
    dataset_id: int,
    limit: int = Query(default=20, ge=1, le=20),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DatasetPreviewResponse:
    """Return up to 20 rows and inferred column types for a user-owned dataset."""
    settings = get_settings()
    effective_limit = min(limit, settings.PREVIEW_MAX_ROWS)

    dataset = _get_owned_dataset(dataset_id, current_user, db)
    stored_filename = dataset.stored_filename
    file_type = dataset.file_type
    csv_delimiter = getattr(dataset, "csv_delimiter", None)
    dataset_schema = DatasetRead.model_validate(dataset)
    db.rollback()

    file_path = resolve_safe_file_path(stored_filename)
    columns, rows = get_dataset_preview_from_disk(
        file_path=file_path,
        file_type=file_type,
        limit=effective_limit,
        delimiter=csv_delimiter,
    )
    if file_type == "csv" and not csv_delimiter and file_path.is_file():
        with file_path.open("rb") as fh:
            csv_delimiter = detect_csv_delimiter_from_bytes(fh.read(131072))[2].delimiter

    return DatasetPreviewResponse(
        dataset=dataset_schema,
        columns=columns,
        preview_row_count=len(rows),
        rows=rows,
        csv_delimiter=csv_delimiter,
        csv_delimiter_label=format_delimiter_label(csv_delimiter),
    )


@router.get("/{dataset_id}/columns", response_model=DatasetColumnsResponse)
def get_dataset_columns(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DatasetColumnsResponse:
    """Return dynamic dataset columns with semantic types and samples."""
    dataset = _get_owned_dataset(dataset_id, current_user, db)
    ds_snapshot = type(
        "_DatasetSnapshot",
        (),
        {
            "id": dataset.id,
            "filename": dataset.filename,
            "stored_filename": dataset.stored_filename,
            "file_type": dataset.file_type,
            "csv_delimiter": getattr(dataset, "csv_delimiter", None),
        },
    )()
    db.rollback()
    info = get_dataset_columns_profile(ds_snapshot)
    return DatasetColumnsResponse(**info)


@router.get("/{dataset_id}/rules", response_model=ValidationRulesResponse)
def list_validation_rules(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ValidationRulesResponse:
    """List persisted AI-suggested and custom validation rules for a dataset."""
    dataset = _get_owned_dataset(dataset_id, current_user, db)
    data = list_dataset_validation_rules(dataset, current_user, db)
    return ValidationRulesResponse(
        dataset_id=data["dataset_id"],
        filename=data["filename"],
        available_columns=data["available_columns"],
        rules=[DatasetValidationRuleRead.model_validate(r) for r in data["rules"]],
        compiled_validation_rules=data["compiled_validation_rules"],
        ai_status=data["ai_status"],
        message=data["message"],
    )


@router.post("/{dataset_id}/rules/suggest", response_model=ValidationRulesResponse)
def generate_ai_validation_rules(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ValidationRulesResponse:
    """Inspect uploaded dataset schema & distributions to suggest validation rules."""
    dataset = _get_owned_dataset(dataset_id, current_user, db)
    data = suggest_rules_for_dataset(dataset, current_user, db)
    return ValidationRulesResponse(
        dataset_id=data["dataset_id"],
        filename=data["filename"],
        available_columns=data["available_columns"],
        rules=[DatasetValidationRuleRead.model_validate(r) for r in data["rules"]],
        compiled_validation_rules=data["compiled_validation_rules"],
        ai_status=data["ai_status"],
        message=data["message"],
    )


@router.post(
    "/{dataset_id}/rules",
    response_model=DatasetValidationRuleRead,
    status_code=status.HTTP_201_CREATED,
)
def add_custom_validation_rule(
    dataset_id: int,
    payload: ValidationRuleCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DatasetValidationRuleRead:
    """Create a user-authored custom validation rule for a column."""
    dataset = _get_owned_dataset(dataset_id, current_user, db)
    rule = create_custom_validation_rule(
        dataset=dataset,
        column_name=payload.column_name,
        rule_type=payload.rule_type,
        rule_name=payload.rule_name,
        rule_definition=payload.rule_definition,
        explanation=payload.explanation,
        initial_status=payload.status,
        current_user=current_user,
        db=db,
    )
    return DatasetValidationRuleRead.model_validate(rule)


@router.put("/{dataset_id}/rules/{rule_id}", response_model=DatasetValidationRuleRead)
def modify_validation_rule(
    dataset_id: int,
    rule_id: int,
    payload: ValidationRuleUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DatasetValidationRuleRead:
    """Approve, reject, disable, or edit a persisted dataset validation rule."""
    dataset = _get_owned_dataset(dataset_id, current_user, db)
    rule = update_dataset_validation_rule(
        dataset=dataset,
        rule_id=rule_id,
        status_val=payload.status,
        rule_name=payload.rule_name,
        rule_definition=payload.rule_definition,
        explanation=payload.explanation,
        current_user=current_user,
        db=db,
    )
    return DatasetValidationRuleRead.model_validate(rule)


@router.delete("/{dataset_id}/rules/{rule_id}")
def remove_validation_rule(
    dataset_id: int,
    rule_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete a dataset validation rule."""
    dataset = _get_owned_dataset(dataset_id, current_user, db)
    deleted_id = delete_dataset_validation_rule(dataset, rule_id, current_user, db)
    return {"message": "Validation rule deleted.", "deleted_id": deleted_id}


@router.delete("/{dataset_id}", response_model=DeleteDatasetResponse)
def delete_dataset(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DeleteDatasetResponse:
    """Delete a user-owned dataset record and its stored file."""
    dataset = _get_owned_dataset(dataset_id, current_user, db)
    stored_filename = dataset.stored_filename
    cleaned_exports = (
        db.query(CleanedDatasetExport)
        .filter(CleanedDatasetExport.dataset_id == dataset.id)
        .all()
    )
    cleaned_files = [e.stored_filename for e in cleaned_exports]

    db.delete(dataset)
    db.commit()
    delete_stored_file(stored_filename)
    for cf in cleaned_files:
        delete_cleaned_file(cf)

    return DeleteDatasetResponse(
        message="Dataset deleted successfully.",
        deleted_id=dataset_id,
    )
