import json
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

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


def ensure_text_upload_directory() -> Path:
    """Ensure the text dataset storage directory exists and return its resolved path."""
    text_dir = get_settings().text_upload_path.resolve()
    text_dir.mkdir(parents=True, exist_ok=True)
    return text_dir


def ensure_pending_directory() -> Path:
    """Ensure the temporary unified classification staging directory exists."""
    pending_dir = get_settings().pending_upload_path.resolve()
    pending_dir.mkdir(parents=True, exist_ok=True)
    return pending_dir


def ensure_image_upload_directory() -> Path:
    """Ensure the image dataset storage directory exists and return its resolved path."""
    image_dir = get_settings().image_upload_path.resolve()
    image_dir.mkdir(parents=True, exist_ok=True)
    return image_dir


def ensure_image_thumbnail_directory() -> Path:
    """Ensure the image thumbnail cache directory exists and return its resolved path."""
    thumb_dir = get_settings().image_thumbnail_path.resolve()
    thumb_dir.mkdir(parents=True, exist_ok=True)
    return thumb_dir


def ensure_audio_upload_directory() -> Path:
    """Ensure the audio dataset storage directory exists and return its resolved path."""
    audio_dir = get_settings().audio_upload_path.resolve()
    audio_dir.mkdir(parents=True, exist_ok=True)
    return audio_dir


def ensure_conversation_upload_directory() -> Path:
    """Ensure the conversational dataset storage directory exists and return its resolved path."""
    conv_dir = get_settings().conversation_upload_path.resolve()
    conv_dir.mkdir(parents=True, exist_ok=True)
    return conv_dir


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


def resolve_safe_cleaned_image_dir(dir_name: str) -> Path:
    """Resolve a cleaned output directory strictly inside the cleaned directory."""
    if not dir_name or not dir_name.replace("_", "").replace("-", "").isalnum():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid cleaned output directory reference.",
        )
    base_dir = ensure_cleaned_directory()
    candidate = (base_dir / dir_name).resolve()
    if candidate.parent != base_dir:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access outside cleaned directory is prohibited.",
        )
    return candidate


def delete_cleaned_image_dir(dir_name: Optional[str]) -> None:
    """Remove a persisted cleaned output directory safely if present."""
    if not dir_name:
        return
    try:
        target = resolve_safe_cleaned_image_dir(dir_name)
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
    except HTTPException:
        pass


def resolve_safe_cleaned_audio_dir(dir_name: str) -> Path:
    """Resolve a cleaned audio output directory strictly inside the cleaned directory."""
    return resolve_safe_cleaned_image_dir(dir_name)


def delete_cleaned_audio_dir(dir_name: Optional[str]) -> None:
    """Remove a persisted cleaned audio output directory safely if present."""
    delete_cleaned_image_dir(dir_name)


def resolve_safe_evaluation_path(stored_filename: str) -> Path:
    """Resolve an evaluation benchmark filename strictly inside the evaluation directory."""
    return _resolve_in_dir(ensure_evaluation_directory(), stored_filename)


def resolve_safe_text_path(stored_filename: str) -> Path:
    """Resolve a text dataset filename strictly inside the text upload directory."""
    return _resolve_in_dir(ensure_text_upload_directory(), stored_filename)


def resolve_safe_conversation_path(stored_filename: str) -> Path:
    """Resolve a conversational dataset filename strictly inside the conversation upload directory."""
    return _resolve_in_dir(ensure_conversation_upload_directory(), stored_filename)


def resolve_safe_image_bundle_dir(bundle_id: str) -> Path:
    """Resolve an image dataset bundle directory strictly inside image_datasets."""
    if not bundle_id or not bundle_id.replace("_", "").replace("-", "").isalnum():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image dataset storage reference.",
        )
    base_dir = ensure_image_upload_directory()
    candidate = (base_dir / bundle_id).resolve()
    if candidate.parent != base_dir:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access outside image storage directory is prohibited.",
        )
    return candidate


def resolve_safe_image_member_path(bundle_dir: Path, relative_path: str) -> Path:
    """Resolve a relative member path strictly inside a bundle directory (prevents traversal)."""
    if not relative_path or relative_path.startswith(("/", "\\")) or ":" in relative_path:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid relative image path.",
        )
    base = bundle_dir.resolve()
    candidate = (base / relative_path).resolve()
    if candidate != base and base not in candidate.parents:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Path traversal outside dataset bundle is prohibited.",
        )
    return candidate


def resolve_safe_thumbnail_path(bundle_id: str, thumbnail_filename: str) -> Path:
    """Resolve a thumbnail image strictly inside the bundle thumbnail directory."""
    if not bundle_id or not bundle_id.replace("_", "").replace("-", "").isalnum():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid thumbnail bundle reference.",
        )
    base_dir = ensure_image_thumbnail_directory()
    bundle_thumb_dir = (base_dir / bundle_id).resolve()
    if bundle_thumb_dir.parent != base_dir:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access outside thumbnail directory is prohibited.",
        )
    bundle_thumb_dir.mkdir(parents=True, exist_ok=True)
    return _resolve_in_dir(bundle_thumb_dir, thumbnail_filename)


def resolve_record_image_disk_path(bundle_dir: Path, relative_path: str) -> Path:
    """Resolve an image record's disk path safely inside url_cache/ or extracted/ (never raw/)."""
    norm = (relative_path or "").replace("\\", "/")
    if norm.startswith("url_cache/"):
        sub = norm[len("url_cache/") :]
        return resolve_safe_image_member_path(bundle_dir / "url_cache", sub)
    return resolve_safe_image_member_path(bundle_dir / "extracted", norm)


def create_image_bundle_dirs() -> Tuple[str, Path, Path]:
    """Allocate a new immutable image dataset bundle workspace (raw/ + extracted/ + replacements/ + url_cache/)."""
    bundle_id = f"img_{uuid.uuid4().hex}"
    bundle_dir = resolve_safe_image_bundle_dir(bundle_id)
    raw_dir = bundle_dir / "raw"
    extracted_dir = bundle_dir / "extracted"
    replacements_dir = bundle_dir / "replacements"
    url_cache_dir = bundle_dir / "url_cache"
    raw_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)
    replacements_dir.mkdir(parents=True, exist_ok=True)
    url_cache_dir.mkdir(parents=True, exist_ok=True)
    return bundle_id, bundle_dir, extracted_dir


def delete_image_bundle(bundle_id: str) -> None:
    """Delete an image dataset bundle and its thumbnails safely."""
    try:
        bundle_dir = resolve_safe_image_bundle_dir(bundle_id)
        if bundle_dir.exists():
            shutil.rmtree(bundle_dir, ignore_errors=True)
    except HTTPException:
        pass


def resolve_safe_audio_bundle_dir(bundle_id: str) -> Path:
    """Resolve an audio dataset bundle directory strictly inside audio_datasets."""
    if not bundle_id or not bundle_id.replace("_", "").replace("-", "").isalnum():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid audio dataset storage reference.",
        )
    base_dir = ensure_audio_upload_directory()
    candidate = (base_dir / bundle_id).resolve()
    if candidate.parent != base_dir:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access outside audio storage directory is prohibited.",
        )
    return candidate


def resolve_safe_audio_member_path(bundle_dir: Path, relative_path: str) -> Path:
    """Resolve a relative audio member path strictly inside a bundle subdirectory."""
    return resolve_safe_image_member_path(bundle_dir, relative_path)


def resolve_record_audio_disk_path(bundle_dir: Path, relative_path: str) -> Path:
    """Resolve an audio record's disk path safely inside url_cache/ or extracted/ (never raw/)."""
    norm = (relative_path or "").replace("\\", "/")
    if norm.startswith("url_cache/"):
        sub = norm[len("url_cache/") :]
        return resolve_safe_audio_member_path(bundle_dir / "url_cache", sub)
    return resolve_safe_audio_member_path(bundle_dir / "extracted", norm)


def create_audio_bundle_dirs() -> Tuple[str, Path, Path]:
    """Allocate a new immutable audio dataset bundle workspace (raw/ + extracted/ + replacements/ + url_cache/ + waveforms/)."""
    bundle_id = f"aud_{uuid.uuid4().hex}"
    bundle_dir = resolve_safe_audio_bundle_dir(bundle_id)
    for sub in ("raw", "extracted", "replacements", "url_cache", "waveforms"):
        (bundle_dir / sub).mkdir(parents=True, exist_ok=True)
    return bundle_id, bundle_dir, bundle_dir / "extracted"


def delete_audio_bundle(bundle_id: str) -> None:
    """Delete an audio dataset bundle safely if present."""
    try:
        bundle_dir = resolve_safe_audio_bundle_dir(bundle_id)
        if bundle_dir.exists():
            shutil.rmtree(bundle_dir, ignore_errors=True)
    except HTTPException:
        pass
    try:
        thumb_base = ensure_image_thumbnail_directory()
        thumb_dir = (thumb_base / bundle_id).resolve()
        if thumb_dir.parent == thumb_base and thumb_dir.exists():
            shutil.rmtree(thumb_dir, ignore_errors=True)
    except HTTPException:
        pass


def resolve_safe_audio_bundle_dir(bundle_id: str) -> Path:
    """Resolve an audio dataset bundle directory strictly inside audio_datasets."""
    if not bundle_id or not bundle_id.replace("_", "").replace("-", "").isalnum():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid audio dataset storage reference.",
        )
    base_dir = ensure_audio_upload_directory()
    candidate = (base_dir / bundle_id).resolve()
    if candidate.parent != base_dir:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access outside audio storage directory is prohibited.",
        )
    return candidate


def resolve_safe_audio_member_path(bundle_dir: Path, relative_path: str) -> Path:
    """Resolve a relative audio member path strictly inside a bundle subdirectory."""
    return resolve_safe_image_member_path(bundle_dir, relative_path)


def resolve_record_audio_disk_path(bundle_dir: Path, relative_path: str) -> Path:
    """Resolve an audio record's disk path safely inside url_cache/ or extracted/ (never raw/)."""
    norm = (relative_path or "").replace("\\", "/")
    if norm.startswith("url_cache/"):
        sub = norm[len("url_cache/") :]
        return resolve_safe_audio_member_path(bundle_dir / "url_cache", sub)
    return resolve_safe_audio_member_path(bundle_dir / "extracted", norm)


def create_audio_bundle_dirs() -> Tuple[str, Path, Path]:
    """Allocate a new immutable audio dataset bundle workspace (raw/ + extracted/ + replacements/ + url_cache/ + waveforms/)."""
    bundle_id = f"aud_{uuid.uuid4().hex}"
    bundle_dir = resolve_safe_audio_bundle_dir(bundle_id)
    for sub in ("raw", "extracted", "replacements", "url_cache", "waveforms"):
        (bundle_dir / sub).mkdir(parents=True, exist_ok=True)
    return bundle_id, bundle_dir, bundle_dir / "extracted"


def delete_audio_bundle(bundle_id: str) -> None:
    """Delete an audio dataset bundle safely if present."""
    try:
        bundle_dir = resolve_safe_audio_bundle_dir(bundle_id)
        if bundle_dir.exists():
            shutil.rmtree(bundle_dir, ignore_errors=True)
    except HTTPException:
        pass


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


def save_conversation_file(content: bytes, file_type: str) -> Tuple[str, str]:
    """Persist a validated raw conversational dataset file without modifying original bytes."""
    conv_dir = ensure_conversation_upload_directory()
    stored_filename = f"conv_{uuid.uuid4().hex}.{file_type}"
    target_path = (conv_dir / stored_filename).resolve()

    if target_path.parent != conv_dir:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to resolve safe conversational storage path.",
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


def save_text_file(content: bytes, file_type: str) -> Tuple[str, str]:
    """Persist a validated raw text dataset file without modifying its original bytes."""
    text_dir = ensure_text_upload_directory()
    stored_filename = f"txt_{uuid.uuid4().hex}.{file_type}"
    target_path = (text_dir / stored_filename).resolve()

    if target_path.parent != text_dir:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to resolve safe text storage path.",
        )

    target_path.write_bytes(content)
    return stored_filename, stored_filename


def save_conversation_file(content: bytes, file_type: str) -> Tuple[str, str]:
    """Persist a validated raw conversational dataset file without modifying original bytes."""
    conv_dir = ensure_conversation_upload_directory()
    stored_filename = f"conv_{uuid.uuid4().hex}.{file_type}"
    target_path = (conv_dir / stored_filename).resolve()

    if target_path.parent != conv_dir:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to resolve safe conversational storage path.",
        )

    target_path.write_bytes(content)
    return stored_filename, stored_filename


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


def delete_text_file(stored_filename: str) -> None:
    """Delete a stored text dataset file safely if present."""
    try:
        file_path = resolve_safe_text_path(stored_filename)
    except HTTPException:
        return
    if file_path.is_file():
        file_path.unlink()


def delete_conversation_file(stored_filename: str) -> None:
    """Delete a stored conversational dataset file safely if present."""
    try:
        file_path = resolve_safe_conversation_path(stored_filename)
    except HTTPException:
        return
    if file_path.is_file():
        file_path.unlink()


def save_pending_raw_bytes(content: bytes) -> Tuple[str, str]:
    """Save staged raw uploaded bytes immediately without mutating a single byte."""
    pending_dir = ensure_pending_directory()
    pending_id = uuid.uuid4().hex
    stored_raw_filename = f"{pending_id}.bin"
    raw_path = _resolve_in_dir(pending_dir, stored_raw_filename)
    raw_path.write_bytes(content)
    return pending_id, stored_raw_filename


def resolve_pending_raw_path(stored_raw_filename: str) -> Path:
    """Resolve raw staged file inside pending_uploads securely."""
    return _resolve_in_dir(ensure_pending_directory(), stored_raw_filename)


def delete_pending_raw_bytes(stored_raw_filename: str) -> None:
    """Delete staged raw bytes safely after confirmation."""
    try:
        p = resolve_pending_raw_path(stored_raw_filename)
        if p.is_file():
            p.unlink()
    except HTTPException:
        pass


def resolve_safe_audio_bundle_dir(bundle_id: str) -> Path:
    """Resolve an audio dataset bundle directory strictly inside audio_datasets."""
    if not bundle_id or not bundle_id.replace("_", "").replace("-", "").isalnum():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid audio dataset storage reference.",
        )
    base_dir = ensure_audio_upload_directory()
    candidate = (base_dir / bundle_id).resolve()
    if candidate.parent != base_dir:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access outside audio storage directory is prohibited.",
        )
    return candidate


def resolve_safe_audio_member_path(bundle_dir: Path, relative_path: str) -> Path:
    """Resolve a relative audio member path strictly inside a bundle subdirectory."""
    return resolve_safe_image_member_path(bundle_dir, relative_path)


def resolve_record_audio_disk_path(bundle_dir: Path, relative_path: str) -> Path:
    """Resolve an audio record's disk path safely inside url_cache/ or extracted/ (never raw/)."""
    norm = (relative_path or "").replace("\\", "/")
    if norm.startswith("url_cache/"):
        sub = norm[len("url_cache/") :]
        return resolve_safe_audio_member_path(bundle_dir / "url_cache", sub)
    return resolve_safe_audio_member_path(bundle_dir / "extracted", norm)


def create_audio_bundle_dirs() -> Tuple[str, Path, Path]:
    """Allocate a new immutable audio dataset bundle workspace (raw/ + extracted/ + replacements/ + url_cache/ + waveforms/)."""
    bundle_id = f"aud_{uuid.uuid4().hex}"
    bundle_dir = resolve_safe_audio_bundle_dir(bundle_id)
    for sub in ("raw", "extracted", "replacements", "url_cache", "waveforms"):
        (bundle_dir / sub).mkdir(parents=True, exist_ok=True)
    return bundle_id, bundle_dir, bundle_dir / "extracted"


def delete_audio_bundle(bundle_id: str) -> None:
    """Delete an audio dataset bundle safely if present."""
    try:
        bundle_dir = resolve_safe_audio_bundle_dir(bundle_id)
        if bundle_dir.exists():
            shutil.rmtree(bundle_dir, ignore_errors=True)
    except HTTPException:
        pass


def save_pending_upload(content: bytes, metadata: Dict[str, Any]) -> str:
    """Persist staged raw file bytes + JSON classification metadata cleanly for confirmation."""
    pending_dir = ensure_pending_directory()
    pending_id = uuid.uuid4().hex
    raw_path = _resolve_in_dir(pending_dir, f"{pending_id}.bin")
    meta_path = _resolve_in_dir(pending_dir, f"{pending_id}.meta.json")
    raw_path.write_bytes(content)
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    return pending_id


def load_pending_upload(pending_id: str) -> Tuple[bytes, Dict[str, Any]]:
    """Load staged raw file bytes + metadata safely by pending_id."""
    if not pending_id or not pending_id.isalnum():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Staged dataset classification not found.",
        )
    pending_dir = ensure_pending_directory()
    raw_path = _resolve_in_dir(pending_dir, f"{pending_id}.bin")
    meta_path = _resolve_in_dir(pending_dir, f"{pending_id}.meta.json")
    if not raw_path.is_file() or not meta_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Staged dataset classification not found or already confirmed.",
        )
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return raw_path.read_bytes(), metadata


def delete_pending_upload(pending_id: str) -> None:
    """Remove staged pending raw bytes and metadata safely."""
    if not pending_id or not pending_id.isalnum():
        return
    pending_dir = ensure_pending_directory()
    for suffix in (".bin", ".meta.json"):
        try:
            p = _resolve_in_dir(pending_dir, f"{pending_id}{suffix}")
            if p.is_file():
                p.unlink()
        except HTTPException:
            pass
