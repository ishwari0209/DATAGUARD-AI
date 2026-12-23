import uuid
from pathlib import Path
from typing import Tuple

from fastapi import HTTPException, status

from app.core.config import get_settings


def ensure_upload_directory() -> Path:
    """Ensure the server upload directory exists and return its resolved path."""
    upload_dir = get_settings().upload_path.resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


def ensure_cleaned_directory() -> Path:
    """Ensure the separate cleaned dataset directory exists and return its resolved path."""
    cleaned_dir = get_settings().cleaned_path.resolve()
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    return cleaned_dir


def ensure_evaluation_directory() -> Path:
    """Ensure the evaluation benchmark directory exists and return its resolved path."""
    eval_dir = get_settings().evaluation_path.resolve()
    eval_dir.mkdir(parents=True, exist_ok=True)
    return eval_dir


def _resolve_in_dir(base_dir: Path, stored_filename: str) -> Path:
    if (
        not stored_filename
        or "/" in stored_filename
        or "\\" in stored_filename
        or ".." in stored_filename
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid dataset storage reference.",
        )

    candidate = (base_dir / stored_filename).resolve()
    if candidate.parent != base_dir:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access outside storage directory is prohibited.",
        )
    return candidate


def resolve_safe_file_path(stored_filename: str) -> Path:
    """Resolve a stored upload filename strictly inside the upload directory."""
    return _resolve_in_dir(ensure_upload_directory(), stored_filename)


def resolve_safe_cleaned_path(stored_filename: str) -> Path:
    """Resolve a cleaned export filename strictly inside the cleaned directory."""
    return _resolve_in_dir(ensure_cleaned_directory(), stored_filename)


def resolve_safe_evaluation_path(stored_filename: str) -> Path:
    """Resolve an evaluation benchmark filename strictly inside the evaluation directory."""
    return _resolve_in_dir(ensure_evaluation_directory(), stored_filename)


def save_validated_file(content: bytes, file_type: str) -> Tuple[str, str]:
    """
    Persist validated raw file bytes using a server-generated UUID filename.
    Returns (stored_filename, relative_storage_path). Never modifies file bytes.
    """
    upload_dir = ensure_upload_directory()
    stored_filename = f"{uuid.uuid4().hex}.{file_type}"
    target_path = (upload_dir / stored_filename).resolve()

    if target_path.parent != upload_dir:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to resolve safe storage path.",
        )

    target_path.write_bytes(content)
    return stored_filename, stored_filename


def save_cleaned_file(content: bytes, file_type: str) -> Tuple[str, Path]:
    """Persist a newly generated cleaned dataset export separately from original uploads."""
    cleaned_dir = ensure_cleaned_directory()
    stored_filename = f"cleaned_{uuid.uuid4().hex}.{file_type}"
    target_path = (cleaned_dir / stored_filename).resolve()

    if target_path.parent != cleaned_dir:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to resolve safe cleaned storage path.",
        )

    target_path.write_bytes(content)
    return stored_filename, target_path


def save_evaluation_file(content: bytes, file_type: str, prefix: str = "bench") -> Tuple[str, Path]:
    """Persist an immutable benchmark reference or corrupted file inside the evaluation directory."""
    eval_dir = ensure_evaluation_directory()
    stored_filename = f"{prefix}_{uuid.uuid4().hex}.{file_type}"
    target_path = (eval_dir / stored_filename).resolve()

    if target_path.parent != eval_dir:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to resolve safe evaluation storage path.",
        )

    target_path.write_bytes(content)
    return stored_filename, target_path


def delete_stored_file(stored_filename: str) -> None:
    """Delete a stored upload dataset file safely if present."""
    try:
        file_path = resolve_safe_file_path(stored_filename)
    except HTTPException:
        return
    if file_path.is_file():
        file_path.unlink()


def delete_cleaned_file(stored_filename: str) -> None:
    """Delete a cleaned dataset export file safely if present."""
    try:
        file_path = resolve_safe_cleaned_path(stored_filename)
    except HTTPException:
        return
    if file_path.is_file():
        file_path.unlink()


def delete_evaluation_file(stored_filename: str) -> None:
    """Delete an evaluation benchmark file safely if present."""
    try:
        file_path = resolve_safe_evaluation_path(stored_filename)
    except HTTPException:
        return
    if file_path.is_file():
        file_path.unlink()
