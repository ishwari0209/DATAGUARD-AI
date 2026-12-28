from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import get_current_user
from app.database.connection import get_db
from app.models.dataset import Dataset
from app.models.user import User
from app.schemas.dataset import DatasetRead, DatasetUploadResponse
from app.services.file_service import delete_stored_file, save_validated_file
from app.services.profiling_service import validate_and_profile_bytes

router = APIRouter(prefix="/datasets", tags=["Dataset Upload"])


@router.post(
    "/upload",
    response_model=DatasetUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_dataset(
    file: UploadFile = File(...),
    delimiter: Optional[str] = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DatasetUploadResponse:
    """Validate, persist, and profile an uploaded CSV or XLSX dataset."""
    user_id = current_user.id
    # Release any read transaction checked out during authentication before reading/parsing the upload.
    db.rollback()

    settings = get_settings()
    max_bytes = settings.max_upload_size_bytes

    # Read in chunks up to max_bytes + 1 to reject oversized payloads early
    chunks = []
    total_read = 0
    chunk_size = 1024 * 1024  # 1 MB
    try:
        while True:
            chunk = await file.read(chunk_size)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > max_bytes:
                raise HTTPException(
                    status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
                    detail=f"File exceeds the maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB} MB.",
                )
            chunks.append(chunk)
    finally:
        await file.close()

    content = b"".join(chunks)

    profiled = validate_and_profile_bytes(
        raw_filename=file.filename,
        content=content,
        max_bytes=max_bytes,
        max_mb=settings.MAX_UPLOAD_SIZE_MB,
        preview_limit=settings.PREVIEW_MAX_ROWS,
        explicit_delimiter=delimiter,
        reject_ambiguous_delimiter=True,
    )

    stored_filename, relative_path = save_validated_file(
        content=content,
        file_type=profiled.file_type,
    )

    dataset = Dataset(
        user_id=user_id,
        filename=profiled.display_filename,
        stored_filename=stored_filename,
        file_path=relative_path,
        file_type=profiled.file_type,
        csv_delimiter=profiled.csv_delimiter,
        file_size=profiled.file_size,
        total_rows=profiled.total_rows,
        total_columns=profiled.total_columns,
        upload_status="validated",
    )

    try:
        db.add(dataset)
        db.commit()
        db.refresh(dataset)
    except Exception as exc:
        db.rollback()
        delete_stored_file(stored_filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save dataset metadata.",
        ) from exc

    return DatasetUploadResponse(
        message="Dataset uploaded and validated successfully.",
        dataset=DatasetRead.model_validate(dataset),
        columns=profiled.columns,
        preview_row_count=len(profiled.preview_rows),
        rows=profiled.preview_rows,
        csv_delimiter=profiled.csv_delimiter,
        csv_delimiter_label=profiled.csv_delimiter_label,
    )
