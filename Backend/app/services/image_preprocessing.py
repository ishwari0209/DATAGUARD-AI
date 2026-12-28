"""Safe Image & Multimodal Dataset Preprocessing, ZIP Extraction, Metadata & Thumbnail Service.

Supports JPG/JPEG, PNG, WebP, BMP, TIFF, GIF as individual images, multi-file uploads,
ZIP archives (including nested folders), and Multimodal bundles (images + CSV/XLSX/JSON/JSONL).
Never mutates original uploaded bytes; generates previews/thumbnails separately and processes
images in memory-bounded batches.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import posixpath
import shutil
import stat
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from PIL import Image, ImageFile, UnidentifiedImageError
from scipy.fft import dct as scipy_dct

from app.services.file_service import (
    create_image_bundle_dirs,
    resolve_safe_image_member_path,
    resolve_safe_thumbnail_path,
)
from app.services.image_url_service import (
    fetch_image_urls_deduplicated,
    is_http_or_https_url,
)
from app.services.text_preprocessing import (
    ID_COLUMN_CANDIDATES,
    PREFERRED_LABEL_COLUMNS,
    PREFERRED_TEXT_COLUMNS,
    decode_text_bytes,
)
from app.utils.validators import DatasetValidationError, sanitize_display_filename

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - optional runtime speedup, NumPy/SciPy fallback active
    cv2 = None

ImageFile.LOAD_TRUNCATED_IMAGES = False

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp", "tiff", "tif", "gif"}
METADATA_EXTENSIONS = {"csv", "xlsx", "xls", "json", "jsonl"}

EXT_TO_PIL_FORMAT = {
    "jpg": "JPEG",
    "jpeg": "JPEG",
    "png": "PNG",
    "webp": "WEBP",
    "bmp": "BMP",
    "tiff": "TIFF",
    "tif": "TIFF",
    "gif": "GIF",
}

PIL_FORMAT_TO_CANONICAL = {
    "JPEG": "JPEG",
    "MPO": "JPEG",
    "PNG": "PNG",
    "WEBP": "WEBP",
    "BMP": "BMP",
    "TIFF": "TIFF",
    "GIF": "GIF",
}

PREFERRED_IMAGE_COLUMNS = (
    "image",
    "image_path",
    "img",
    "img_path",
    "image_file",
    "image_name",
    "file_path",
    "filepath",
    "filename",
    "file_name",
    "photo",
    "picture",
    "path",
)

NULL_IMAGE_TOKENS = {"", "null", "none", "nan", "n/a", "na", "nil", "missing", "undefined", "-"}

MAX_ZIP_MEMBERS = 15000
MAX_ZIP_UNCOMPRESSED_BYTES = 512 * 1024 * 1024  # 512 MB cap against zip bombs
MAX_ZIP_COMPRESSION_RATIO = 100.0
DEFAULT_BATCH_SIZE = 32
THUMBNAIL_MAX_SIZE = (256, 256)


@dataclass
class PreprocessedImageRecord:
    record_id: str
    row_number: int
    relative_path: Optional[str]
    filename: str
    image_exists: bool
    is_readable: bool
    is_corrupted: bool
    file_size: int = 0
    sha256_hash: Optional[str] = None
    phash: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    aspect_ratio: Optional[float] = None
    detected_format: Optional[str] = None
    declared_extension: Optional[str] = None
    color_mode: Optional[str] = None
    thumbnail_filename: Optional[str] = None
    label: Optional[str] = None
    has_label_field: bool = False
    text_value: Optional[str] = None
    error_reason: Optional[str] = None
    raw_record: Dict[str, Any] = field(default_factory=dict)
    quality_metrics: Dict[str, Any] = field(default_factory=dict)
    folder_label: Optional[str] = None
    source_url: Optional[str] = None
    fetch_status: Optional[str] = None


@dataclass
class PreprocessedImageDataset:
    dataset_mode: str  # "image" | "multimodal"
    source_type: str
    bundle_id: str
    extracted_dir: Path
    records: List[PreprocessedImageRecord]
    available_columns: List[str] = field(default_factory=list)
    selected_image_column: Optional[str] = None
    selected_text_column: Optional[str] = None
    selected_label_column: Optional[str] = None
    metadata_filename: Optional[str] = None
    metadata_file_type: Optional[str] = None
    image_stats: Dict[str, Any] = field(default_factory=dict)
    non_image_files: List[str] = field(default_factory=list)


def is_ignored_archive_entry(member_name: str) -> bool:
    norm = member_name.replace("\\", "/").strip("/")
    if not norm:
        return True
    parts = [p for p in norm.split("/") if p]
    if any(p == "__MACOSX" or p.startswith("._") for p in parts):
        return True
    base = parts[-1].lower()
    return base in {".ds_store", "thumbs.db", "desktop.ini"}


def validate_safe_zip_member_name(member_name: str) -> str:
    """Validate and normalize a ZIP member path, rejecting path traversal or drive prefixes."""
    raw = member_name.replace("\\", "/")
    if raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":"):
        raise DatasetValidationError(
            f"Unsafe absolute path detected inside ZIP archive: '{member_name}'."
        )
    parts = [p for p in raw.split("/") if p not in {"", "."}]
    if any(p == ".." for p in parts):
        raise DatasetValidationError(
            f"Unsafe path traversal ('..') detected inside ZIP archive: '{member_name}'."
        )
    normalized = posixpath.normpath("/".join(parts))
    if normalized in {"", "."} or normalized.startswith("../") or normalized == "..":
        raise DatasetValidationError(f"Invalid archive member path: '{member_name}'.")
    return normalized


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0o170000
    return stat.S_ISLNK(mode)


def inspect_zip_manifest(zip_bytes: bytes) -> Dict[str, Any]:
    """Safely inspect ZIP entries in-memory without extracting unsafe paths or zip bombs."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile as exc:
        raise DatasetValidationError("Uploaded .zip file is corrupted or not a valid ZIP archive.") from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_MEMBERS:
            raise DatasetValidationError(
                f"ZIP archive contains too many entries ({len(infos)} > {MAX_ZIP_MEMBERS})."
            )

        total_uncompressed = 0
        image_entries: List[str] = []
        metadata_entries: List[str] = []
        other_entries: List[str] = []

        for info in infos:
            if info.is_dir():
                if info.filename and not is_ignored_archive_entry(info.filename):
                    validate_safe_zip_member_name(info.filename)
                continue
            if is_ignored_archive_entry(info.filename):
                continue
            if _is_zip_symlink(info):
                raise DatasetValidationError(
                    f"Symbolic links are not permitted in ZIP archives: '{info.filename}'."
                )
            safe_rel = validate_safe_zip_member_name(info.filename)
            total_uncompressed += max(0, int(info.file_size))
            if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise DatasetValidationError(
                    "ZIP archive exceeds maximum uncompressed size limit (zip-bomb protection)."
                )
            if info.compress_size > 0 and (info.file_size / info.compress_size) > MAX_ZIP_COMPRESSION_RATIO and info.file_size > 10 * 1024 * 1024:
                raise DatasetValidationError(
                    f"Suspicious compression ratio detected for archive entry '{safe_rel}'."
                )

            ext = Path(safe_rel).suffix.lower().lstrip(".")
            if ext in SUPPORTED_IMAGE_EXTENSIONS:
                image_entries.append(safe_rel)
            elif ext in METADATA_EXTENSIONS:
                metadata_entries.append(safe_rel)
            else:
                other_entries.append(safe_rel)

        return {
            "image_entries": sorted(image_entries),
            "metadata_entries": sorted(metadata_entries),
            "other_entries": sorted(other_entries),
            "total_uncompressed_bytes": total_uncompressed,
        }


def safe_extract_zip_bytes(zip_bytes: bytes, dest_dir: Path) -> Dict[str, Any]:
    """Validate and safely extract ZIP archive into dest_dir preserving nested structure."""
    manifest = inspect_zip_manifest(zip_bytes)
    base_dir = dest_dir.resolve()
    base_dir.mkdir(parents=True, exist_ok=True)

    extracted_files: List[str] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            if info.is_dir() or is_ignored_archive_entry(info.filename):
                continue
            if _is_zip_symlink(info):
                raise DatasetValidationError(
                    f"Symbolic links are not permitted in ZIP archives: '{info.filename}'."
                )
            safe_rel = validate_safe_zip_member_name(info.filename)
            target_path = resolve_safe_image_member_path(base_dir, safe_rel)
            target_path.parent.mkdir(parents=True, exist_ok=True)

            # Stream member extraction in 64KB chunks with hard byte limit
            written = 0
            max_member_bytes = max(info.file_size + 1024, 64 * 1024)
            with zf.open(info, "r") as src, target_path.open("wb") as dst:
                while True:
                    chunk = src.read(65536)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > MAX_ZIP_UNCOMPRESSED_BYTES or written > max_member_bytes * 2:
                        raise DatasetValidationError(
                            f"Archive entry '{safe_rel}' exceeded declared uncompressed size."
                        )
                    dst.write(chunk)
            extracted_files.append(safe_rel)

    manifest["extracted_files"] = sorted(extracted_files)
    return manifest


def validate_image_magic_bytes(content: bytes, declared_ext: str) -> bool:
    """Quick magic-byte check for common image formats (does not reject mismatched extensions outright)."""
    if len(content) < 4:
        return False
    return (
        content.startswith(b"\xff\xd8\xff")
        or content.startswith(b"\x89PNG\r\n\x1a\n")
        or content.startswith((b"GIF87a", b"GIF89a"))
        or content.startswith(b"BM")
        or content.startswith((b"II*\x00", b"MM\x00*"))
        or (content.startswith(b"RIFF") and len(content) >= 12 and content[8:12] == b"WEBP")
    )


def compute_sha256_file(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _compute_phash_from_gray(gray_arr: np.ndarray) -> str:
    """Compute 64-bit perceptual hash (pHash) via 32x32 2D DCT low-frequency 8x8 median."""
    if cv2 is not None:
        resized = cv2.resize(gray_arr, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        dct_2d = cv2.dct(resized)
    else:
        pil_small = Image.fromarray(gray_arr.astype(np.uint8), mode="L").resize(
            (32, 32), Image.Resampling.BILINEAR
        )
        resized = np.asarray(pil_small, dtype=np.float32)
        dct_2d = scipy_dct(scipy_dct(resized, axis=0, norm="ortho"), axis=1, norm="ortho")

    low_freq = dct_2d[:8, :8].flatten()
    # Exclude DC component [0] when computing median so uniform brightness shifts are invariant
    ac_vals = low_freq[1:]
    median_val = float(np.median(ac_vals))
    bits = (low_freq > median_val).astype(np.uint8)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:016x}"


def _compute_quality_metrics(pil_img: Image.Image) -> Tuple[Dict[str, Any], str]:
    """Compute image sharpness (Laplacian variance), exposure, noise, and 64-bit pHash on bounded copy."""
    analysis_img = pil_img.convert("RGB")
    max_dim = max(analysis_img.size)
    if max_dim > 512:
        scale = 512.0 / max_dim
        new_w = max(1, int(round(analysis_img.width * scale)))
        new_h = max(1, int(round(analysis_img.height * scale)))
        analysis_img = analysis_img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    gray_img = analysis_img.convert("L")
    gray = np.asarray(gray_img, dtype=np.float32)
    phash = _compute_phash_from_gray(gray)

    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return {
            "blur_score": 0.0,
            "mean_brightness": round(float(np.mean(gray)), 2),
            "overexposed_ratio": round(float(np.mean(gray >= 245.0)), 4),
            "underexposed_ratio": round(float(np.mean(gray <= 10.0)), 4),
            "noise_level": 0.0,
            "dynamic_range": round(float(np.max(gray) - np.min(gray)), 2),
            "contrast_std": round(float(np.std(gray)), 2),
        }, phash

    if cv2 is not None:
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        blur_score = float(np.var(lap))
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        residual = np.abs(gray - blurred)
        noise_level = float(np.median(residual) * 1.4826)
    else:
        # Exact 3x3 4-neighbor Laplacian kernel: [[0,1,0],[1,-4,1],[0,1,0]]
        center = gray[1:-1, 1:-1]
        lap = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - 4.0 * center
        )
        blur_score = float(np.var(lap))
        # 3x3 box-smoothed residual MAD for noise estimation
        smoothed = (
            gray[:-2, :-2] + gray[:-2, 1:-1] + gray[:-2, 2:]
            + gray[1:-1, :-2] + center + gray[1:-1, 2:]
            + gray[2:, :-2] + gray[2:, 1:-1] + gray[2:, 2:]
        ) / 9.0
        residual = np.abs(center - smoothed)
        noise_level = float(np.median(residual) * 1.4826)

    mean_brightness = float(np.mean(gray))
    over_ratio = float(np.mean(gray >= 245.0))
    under_ratio = float(np.mean(gray <= 10.0))
    dyn_range = float(np.max(gray) - np.min(gray))
    contrast_std = float(np.std(gray))

    return {
        "blur_score": round(blur_score, 2),
        "mean_brightness": round(mean_brightness, 2),
        "overexposed_ratio": round(over_ratio, 4),
        "underexposed_ratio": round(under_ratio, 4),
        "noise_level": round(noise_level, 2),
        "dynamic_range": round(dyn_range, 2),
        "contrast_std": round(contrast_std, 2),
    }, phash


def _save_thumbnail(pil_img: Image.Image, bundle_id: str, thumb_key: str) -> Optional[str]:
    """Generate a compact thumbnail file in image_thumbnails/<bundle_id>/ without altering original."""
    try:
        thumb_filename = f"{thumb_key}.jpg"
        thumb_path = resolve_safe_thumbnail_path(bundle_id, thumb_filename)
        thumb = pil_img.copy()
        if thumb.mode not in ("RGB", "L"):
            thumb = thumb.convert("RGB")
        elif thumb.mode == "L":
            thumb = thumb.convert("RGB")
        thumb.thumbnail(THUMBNAIL_MAX_SIZE, Image.Resampling.LANCZOS)
        thumb.save(thumb_path, format="JPEG", quality=82)
        return thumb_filename
    except Exception:
        return None


def inspect_single_image_file(
    file_path: Path,
    bundle_id: str,
    thumb_key: str,
    declared_extension: Optional[str] = None,
) -> Dict[str, Any]:
    """Inspect one image file safely from disk, extracting metadata, hashes, quality metrics, and thumbnail."""
    if not file_path.is_file():
        return {
            "image_exists": False,
            "is_readable": False,
            "is_corrupted": False,
            "file_size": 0,
            "error_reason": "Image file not found on disk.",
        }

    file_size = file_path.stat().st_size
    ext = (declared_extension or file_path.suffix.lstrip(".")).lower()
    if file_size == 0:
        return {
            "image_exists": True,
            "is_readable": False,
            "is_corrupted": True,
            "file_size": 0,
            "declared_extension": ext,
            "error_reason": "Image file is empty (0 bytes).",
        }

    sha256_hash = compute_sha256_file(file_path)

    try:
        with Image.open(file_path) as probe:
            raw_format = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return {
            "image_exists": True,
            "is_readable": False,
            "is_corrupted": True,
            "file_size": file_size,
            "sha256_hash": sha256_hash,
            "declared_extension": ext,
            "error_reason": f"Corrupted or unreadable image: {exc}",
        }

    try:
        with Image.open(file_path) as img:
            img.load()
            width, height = img.size
            color_mode = str(img.mode or "UNKNOWN")
            detected_format = PIL_FORMAT_TO_CANONICAL.get(
                (img.format or raw_format).upper(),
                (img.format or raw_format or "UNKNOWN").upper(),
            )
            aspect_ratio = round(width / height, 4) if height > 0 else None
            quality_metrics, phash = _compute_quality_metrics(img)
            thumb_name = _save_thumbnail(img, bundle_id, thumb_key)
    except Exception as exc:
        return {
            "image_exists": True,
            "is_readable": False,
            "is_corrupted": True,
            "file_size": file_size,
            "sha256_hash": sha256_hash,
            "declared_extension": ext,
            "error_reason": f"Failed to decode image pixels: {exc}",
        }

    return {
        "image_exists": True,
        "is_readable": True,
        "is_corrupted": False,
        "file_size": file_size,
        "sha256_hash": sha256_hash,
        "phash": phash,
        "width": int(width),
        "height": int(height),
        "aspect_ratio": aspect_ratio,
        "detected_format": detected_format,
        "declared_extension": ext,
        "color_mode": color_mode,
        "thumbnail_filename": thumb_name,
        "quality_metrics": quality_metrics,
        "error_reason": None,
    }


def _parse_metadata_table(file_path: Path, ext: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Read CSV, XLSX, XLS, JSON, or JSONL metadata table into ordered columns and row dicts."""
    raw = file_path.read_bytes()
    if ext == "csv":
        from app.utils.validators import detect_csv_delimiter_from_text

        decoded, _, _, _ = decode_text_bytes(raw)
        det = detect_csv_delimiter_from_text(decoded)
        reader = csv.DictReader(
            io.StringIO(decoded, newline=""),
            delimiter=det.delimiter,
            quotechar='"',
            doublequote=True,
        )
        cols = [str(c) for c in (reader.fieldnames or []) if c is not None]
        rows = [{c: row.get(c) for c in cols} for row in reader]
        return cols, rows
    if ext in {"xlsx", "xls"}:
        engine = "openpyxl" if ext == "xlsx" else "xlrd"
        df = pd.read_excel(io.BytesIO(raw), engine=engine)
        cols = [str(c) for c in df.columns]
        rows = df.where(pd.notna(df), None).to_dict(orient="records")
        return cols, rows
    if ext == "json":
        decoded, _, _, _ = decode_text_bytes(raw)
        parsed = json.loads(decoded)
        if isinstance(parsed, dict):
            for wrapper in ("records", "data", "items", "rows", "annotations", "images"):
                if isinstance(parsed.get(wrapper), list):
                    parsed = parsed[wrapper]
                    break
            else:
                parsed = [parsed]
        rows: List[Dict[str, Any]] = []
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict):
                    rows.append(dict(item))
                elif item is not None:
                    rows.append({"text": str(item)})
        cols = list(dict.fromkeys(k for r in rows for k in r.keys()))
        return cols, rows
    if ext == "jsonl":
        decoded, _, _, _ = decode_text_bytes(raw)
        rows = []
        for line in decoded.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    rows.append(obj)
                elif obj is not None:
                    rows.append({"text": str(obj)})
            except json.JSONDecodeError:
                continue
        cols = list(dict.fromkeys(k for r in rows for k in r.keys()))
        return cols, rows
    raise DatasetValidationError(f"Unsupported metadata file type '.{ext}'.")


def _looks_like_image_ref(val: Any) -> bool:
    if val is None:
        return False
    s = str(val).strip()
    if not s or s.lower() in NULL_IMAGE_TOKENS:
        return False
    if is_http_or_https_url(s):
        path_part = urlsplit(s).path or ""
        ext = Path(path_part).suffix.lower().lstrip(".")
        if ext in SUPPORTED_IMAGE_EXTENSIONS:
            return True
        if any(tok in s.lower() for tok in ("format=jpg", "format=png", "format=webp", "fm=jpg", "fm=png", "fm=webp", "/images/", "/img/", "/photos/")):
            return True
        return False
    ext = Path(s.replace("\\", "/")).suffix.lower().lstrip(".")
    return ext in SUPPORTED_IMAGE_EXTENSIONS


def detect_multimodal_columns(
    columns: List[str],
    rows: List[Dict[str, Any]],
    available_image_paths: Optional[Iterable[str]] = None,
    requested_image_col: Optional[str] = None,
    requested_text_col: Optional[str] = None,
    requested_label_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Identify image reference column, optional text column, and optional label column."""
    available_set = {p.replace("\\", "/").lstrip("./") for p in (available_image_paths or [])}
    available_basenames = {posixpath.basename(p).lower(): p for p in available_set}

    image_col: Optional[str] = requested_image_col if requested_image_col in columns else None
    matched_count_best = 0

    if image_col is None:
        best_score = -1.0
        for col in columns:
            vals = [r.get(col) for r in rows[:200]]
            non_null = [str(v).strip() for v in vals if v is not None and str(v).strip() != ""]
            if not non_null:
                continue
            ext_hits = sum(1 for v in non_null if _looks_like_image_ref(v))
            match_hits = 0
            for v in non_null:
                norm_v = v.replace("\\", "/").lstrip("./")
                if norm_v in available_set or posixpath.basename(norm_v).lower() in available_basenames:
                    match_hits += 1
            col_low = col.strip().lower()
            name_bonus = 2.0 if col_low in PREFERRED_IMAGE_COLUMNS else (1.0 if "image" in col_low or "img" in col_low else 0.0)
            score = (ext_hits / len(non_null)) * 3.0 + (match_hits / len(non_null)) * 5.0 + name_bonus
            if (ext_hits > 0 or match_hits > 0 or col_low in PREFERRED_IMAGE_COLUMNS) and score > best_score:
                best_score = score
                image_col = col
                matched_count_best = match_hits
    else:
        for r in rows[:200]:
            v = r.get(image_col)
            if v is not None:
                norm_v = str(v).strip().replace("\\", "/").lstrip("./")
                if norm_v in available_set or posixpath.basename(norm_v).lower() in available_basenames:
                    matched_count_best += 1

    text_col: Optional[str] = requested_text_col if (requested_text_col and requested_text_col in columns and requested_text_col != image_col) else None
    if requested_text_col is None:
        lower_cols = {c.lower(): c for c in columns if c != image_col}
        for hint in PREFERRED_TEXT_COLUMNS:
            if hint in lower_cols:
                text_col = lower_cols[hint]
                break
        if text_col is None:
            # Pick a column containing prose sentences (avg >= 3.5 words)
            best_words = 0.0
            for col in columns:
                if col == image_col or col.lower() in ID_COLUMN_CANDIDATES:
                    continue
                vals = [
                    str(r.get(col)).strip()
                    for r in rows[:150]
                    if r.get(col) is not None and str(r.get(col)).strip() != ""
                ]
                if not vals:
                    continue
                avg_w = sum(len(v.split()) for v in vals) / len(vals)
                if avg_w >= 3.5 and avg_w > best_words:
                    best_words = avg_w
                    text_col = col

    label_col: Optional[str] = None
    if requested_label_col is not None:
        if requested_label_col != "" and requested_label_col in columns and requested_label_col != image_col:
            label_col = requested_label_col
    else:
        lower_cols = {c.lower(): c for c in columns if c not in {image_col, text_col}}
        for hint in PREFERRED_LABEL_COLUMNS:
            if hint in lower_cols:
                label_col = lower_cols[hint]
                break

    return {
        "image_column": image_col,
        "text_column": text_col,
        "label_column": label_col,
        "sample_matched_images": matched_count_best,
    }


def _resolve_image_reference(
    raw_ref: Any,
    extracted_dir: Path,
    rel_lookup: Dict[str, str],
    basename_lookup: Dict[str, List[str]],
) -> Tuple[Optional[str], Optional[Path], Optional[str]]:
    """Match a metadata image path reference safely against extracted bundle files."""
    if raw_ref is None:
        return None, None, "null_reference"
    raw_str = str(raw_ref).strip()
    if raw_str.lower() in NULL_IMAGE_TOKENS:
        return raw_str if raw_str else None, None, "empty_or_null_reference"

    norm = raw_str.replace("\\", "/")
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":") or ".." in norm.split("/"):
        return raw_str, None, "unsafe_or_external_path"

    norm_clean = posixpath.normpath(norm).lstrip("./")
    if norm_clean in rel_lookup:
        matched_rel = rel_lookup[norm_clean]
        return matched_rel, resolve_safe_image_member_path(extracted_dir, matched_rel), None

    low_clean = norm_clean.lower()
    if low_clean in rel_lookup:
        matched_rel = rel_lookup[low_clean]
        return matched_rel, resolve_safe_image_member_path(extracted_dir, matched_rel), None

    # Handle single top-level wrapper folder mismatch (e.g. ZIP contains dataset/imgs/a.jpg, CSV says imgs/a.jpg)
    for rel_key, actual_rel in rel_lookup.items():
        if rel_key.endswith("/" + low_clean):
            return actual_rel, resolve_safe_image_member_path(extracted_dir, actual_rel), None

    base = posixpath.basename(norm_clean).lower()
    matches = basename_lookup.get(base, [])
    if len(matches) == 1:
        matched_rel = matches[0]
        return matched_rel, resolve_safe_image_member_path(extracted_dir, matched_rel), None

    return raw_str, None, "broken_or_missing_path"


def _compute_image_stats(records: List[PreprocessedImageRecord]) -> Dict[str, Any]:
    format_counts: Counter = Counter()
    mode_counts: Counter = Counter()
    resolution_counts: Counter = Counter()
    widths: List[int] = []
    heights: List[int] = []
    total_size = 0
    readable_count = 0
    corrupted_count = 0
    missing_count = 0

    for rec in records:
        total_size += int(rec.file_size or 0)
        if not rec.image_exists:
            missing_count += 1
        elif rec.is_corrupted or not rec.is_readable:
            corrupted_count += 1
        else:
            readable_count += 1
            if rec.detected_format:
                format_counts[rec.detected_format] += 1
            if rec.color_mode:
                mode_counts[rec.color_mode] += 1
            if rec.width and rec.height:
                widths.append(rec.width)
                heights.append(rec.height)
                resolution_counts[f"{rec.width}x{rec.height}"] += 1

    return {
        "total_records": len(records),
        "readable_images": readable_count,
        "corrupted_images": corrupted_count,
        "missing_images": missing_count,
        "total_image_bytes": total_size,
        "formats": dict(format_counts),
        "color_modes": dict(mode_counts),
        "top_resolutions": dict(resolution_counts.most_common(10)),
        "dominant_format": format_counts.most_common(1)[0][0] if format_counts else None,
        "dominant_color_mode": mode_counts.most_common(1)[0][0] if mode_counts else None,
        "dominant_resolution": resolution_counts.most_common(1)[0][0] if resolution_counts else None,
        "min_width": min(widths) if widths else 0,
        "max_width": max(widths) if widths else 0,
        "min_height": min(heights) if heights else 0,
        "max_height": max(heights) if heights else 0,
    }


def _iter_batches(items: List[Any], batch_size: int) -> Iterable[List[Any]]:
    for i in range(0, len(items), max(1, batch_size)):
        yield items[i : i + max(1, batch_size)]


def ingest_image_bundle(
    files_payload: List[Tuple[str, bytes]],
    *,
    dataset_mode: str = "image",
    selected_image_column: Optional[str] = None,
    selected_text_column: Optional[str] = None,
    selected_label_column: Optional[str] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    url_transport: Any = None,
    url_resolver: Optional[Callable[[str, int], List[str]]] = None,
) -> PreprocessedImageDataset:
    """Persist uploaded raw files immutably, safely extract ZIPs, and preprocess in batches."""
    if not files_payload:
        raise DatasetValidationError("No files provided for image dataset ingestion.")

    bundle_id, bundle_dir, extracted_dir = create_image_bundle_dirs()
    raw_dir = bundle_dir / "raw"

    try:
        extracted_images: List[str] = []
        extracted_metadata: List[str] = []
        non_image_files: List[str] = []
        source_type = "multi_image"

        if len(files_payload) == 1 and Path(files_payload[0][0]).suffix.lower().lstrip(".") == "zip":
            raw_name, raw_bytes = files_payload[0]
            clean_zip_name = sanitize_display_filename(raw_name)
            (raw_dir / clean_zip_name).write_bytes(raw_bytes)
            manifest = safe_extract_zip_bytes(raw_bytes, extracted_dir)
            extracted_images = manifest["image_entries"]
            extracted_metadata = manifest["metadata_entries"]
            non_image_files = manifest["other_entries"]
            source_type = "multimodal_zip" if (dataset_mode == "multimodal" or extracted_metadata) else "zip"
        else:
            if len(files_payload) == 1:
                source_type = "single_image"
            elif dataset_mode == "multimodal":
                source_type = "multimodal_bundle"

            seen_rel: Set[str] = set()
            for raw_name, raw_bytes in files_payload:
                clean_name = sanitize_display_filename(raw_name)
                # Preserve immutable raw copy
                raw_target = resolve_safe_image_member_path(raw_dir, clean_name)
                if raw_target.exists():
                    stem = raw_target.stem
                    suf = raw_target.suffix
                    idx = 1
                    while (raw_dir / f"{stem}_{idx}{suf}").exists():
                        idx += 1
                    clean_name = f"{stem}_{idx}{suf}"
                    raw_target = resolve_safe_image_member_path(raw_dir, clean_name)
                raw_target.write_bytes(raw_bytes)

                ext = Path(clean_name).suffix.lower().lstrip(".")
                if ext == "zip":
                    manifest = safe_extract_zip_bytes(raw_bytes, extracted_dir)
                    extracted_images.extend(manifest["image_entries"])
                    extracted_metadata.extend(manifest["metadata_entries"])
                    non_image_files.extend(manifest["other_entries"])
                else:
                    rel_name = clean_name
                    if rel_name in seen_rel:
                        stem = Path(clean_name).stem
                        suf = Path(clean_name).suffix
                        rel_name = f"{stem}_{len(seen_rel)}{suf}"
                    seen_rel.add(rel_name)
                    target = resolve_safe_image_member_path(extracted_dir, rel_name)
                    target.write_bytes(raw_bytes)
                    if ext in SUPPORTED_IMAGE_EXTENSIONS:
                        extracted_images.append(rel_name)
                    elif ext in METADATA_EXTENSIONS:
                        extracted_metadata.append(rel_name)
                    else:
                        non_image_files.append(rel_name)

        records: List[PreprocessedImageRecord] = []
        available_columns: List[str] = []
        chosen_img_col: Optional[str] = None
        chosen_txt_col: Optional[str] = None
        chosen_lbl_col: Optional[str] = None
        meta_filename: Optional[str] = None
        meta_file_type: Optional[str] = None

        if (dataset_mode == "multimodal" and extracted_metadata) or (not extracted_images and extracted_metadata):
            url_cache_dir = bundle_dir / "url_cache"
            if not extracted_images:
                source_type = "url_multimodal" if dataset_mode == "multimodal" else "url_image"

            # Prefer CSV > XLSX/XLS > JSON/JSONL for primary metadata table
            priority = {"csv": 0, "xlsx": 1, "xls": 2, "json": 3, "jsonl": 4}
            extracted_metadata.sort(key=lambda p: (priority.get(Path(p).suffix.lower().lstrip("."), 9), p))
            meta_rel = extracted_metadata[0]
            meta_path = resolve_safe_image_member_path(extracted_dir, meta_rel)
            meta_filename = posixpath.basename(meta_rel)
            meta_file_type = Path(meta_rel).suffix.lower().lstrip(".")
            available_columns, rows = _parse_metadata_table(meta_path, meta_file_type)

            detected_cols = detect_multimodal_columns(
                columns=available_columns,
                rows=rows,
                available_image_paths=extracted_images,
                requested_image_col=selected_image_column,
                requested_text_col=selected_text_column,
                requested_label_col=selected_label_column,
            )
            chosen_img_col = detected_cols["image_column"]
            if dataset_mode == "multimodal":
                chosen_txt_col = detected_cols["text_column"]
                chosen_lbl_col = detected_cols["label_column"]
            else:
                chosen_txt_col = selected_text_column or None
                chosen_lbl_col = selected_label_column or None

            rel_lookup: Dict[str, str] = {}
            basename_lookup: Dict[str, List[str]] = {}
            for img_rel in extracted_images:
                norm_rel = img_rel.replace("\\", "/").lstrip("./")
                rel_lookup[norm_rel] = img_rel
                rel_lookup[norm_rel.lower()] = img_rel
                basename_lookup.setdefault(posixpath.basename(norm_rel).lower(), []).append(img_rel)

            # Collect unique external/malformed URLs to fetch once safely via url_cache
            is_url_only_table = not extracted_images
            candidate_urls: List[Optional[str]] = []
            if chosen_img_col:
                for row in rows:
                    raw_ref = row.get(chosen_img_col)
                    if raw_ref is None:
                        continue
                    s_ref = str(raw_ref).strip()
                    if not s_ref or s_ref.lower() in NULL_IMAGE_TOKENS:
                        continue
                    norm_ref = s_ref.replace("\\", "/").lstrip("./")
                    has_local_match = (
                        norm_ref in rel_lookup
                        or norm_ref.lower() in rel_lookup
                        or posixpath.basename(norm_ref).lower() in basename_lookup
                    )
                    if not has_local_match and (is_url_only_table or is_http_or_https_url(s_ref) or "://" in s_ref):
                        candidate_urls.append(s_ref)

            url_results = (
                fetch_image_urls_deduplicated(
                    candidate_urls,
                    url_cache_dir,
                    transport=url_transport,
                    resolver=url_resolver,
                )
                if candidate_urls
                else {}
            )

            seen_ids: Set[str] = set()
            for batch in _iter_batches(list(enumerate(rows, start=1)), batch_size):
                for row_num, row in batch:
                    rec_id = None
                    for id_key in ID_COLUMN_CANDIDATES:
                        for col_k in row.keys():
                            if str(col_k).lower() == id_key and row.get(col_k) is not None and str(row.get(col_k)).strip():
                                rec_id = str(row.get(col_k)).strip()
                                break
                        if rec_id:
                            break
                    base_id = rec_id or f"img_{row_num}"
                    final_id = base_id if base_id not in seen_ids else f"{base_id}__r{row_num}"
                    seen_ids.add(final_id)

                    raw_img_ref = row.get(chosen_img_col) if chosen_img_col else None
                    raw_ref_str = "" if raw_img_ref is None else str(raw_img_ref).strip()

                    lbl_val: Optional[str] = None
                    has_lbl = False
                    if chosen_lbl_col:
                        has_lbl = chosen_lbl_col in row
                        raw_l = row.get(chosen_lbl_col)
                        if raw_l is not None:
                            lbl_val = str(raw_l)

                    txt_val: Optional[str] = None
                    if chosen_txt_col and row.get(chosen_txt_col) is not None:
                        txt_val = str(row.get(chosen_txt_col))

                    # Decide local file vs URL image vs empty/missing reference
                    matched_rel, disk_path, ref_err = (None, None, "null_reference")
                    if raw_ref_str and raw_ref_str.lower() not in NULL_IMAGE_TOKENS:
                        matched_rel, disk_path, ref_err = _resolve_image_reference(
                            raw_img_ref, extracted_dir, rel_lookup, basename_lookup
                        )

                    use_url_flow = (
                        disk_path is None
                        and (is_url_only_table or is_http_or_https_url(raw_ref_str) or "://" in raw_ref_str)
                    )

                    if use_url_flow:
                        if not raw_ref_str or raw_ref_str.lower() in NULL_IMAGE_TOKENS:
                            records.append(
                                PreprocessedImageRecord(
                                    record_id=final_id,
                                    row_number=row_num,
                                    relative_path=None,
                                    filename=f"missing_url_{row_num}",
                                    image_exists=False,
                                    is_readable=False,
                                    is_corrupted=False,
                                    source_url=raw_ref_str,
                                    fetch_status="empty_url",
                                    label=lbl_val,
                                    has_label_field=has_lbl,
                                    text_value=txt_val,
                                    error_reason="empty_url: Image URL reference is null or empty.",
                                    raw_record=dict(row),
                                )
                            )
                            continue

                        fres = url_results.get(raw_ref_str)
                        parsed_path = urlsplit(fres.final_url or raw_ref_str).path if fres else urlsplit(raw_ref_str).path
                        url_basename = posixpath.basename(parsed_path) or f"url_image_{row_num}"
                        url_path_ext = Path(parsed_path).suffix.lower().lstrip(".") or None

                        if fres and fres.ok and fres.cached_disk_path is not None and fres.cached_disk_path.is_file():
                            meta = inspect_single_image_file(
                                fres.cached_disk_path,
                                bundle_id=bundle_id,
                                thumb_key=f"rec_{row_num}",
                                declared_extension=url_path_ext or "",
                            )
                            cached_rel = f"url_cache/{fres.cached_filename}"
                            q_metrics = dict(meta.get("quality_metrics") or {})
                            q_metrics["url_fetch"] = {
                                "final_url": fres.final_url,
                                "http_status": fres.http_status,
                                "content_type": fres.content_type,
                            }
                            records.append(
                                PreprocessedImageRecord(
                                    record_id=final_id,
                                    row_number=row_num,
                                    relative_path=cached_rel,
                                    filename=url_basename[:255],
                                    image_exists=bool(meta["image_exists"]),
                                    is_readable=bool(meta["is_readable"]),
                                    is_corrupted=bool(meta["is_corrupted"]),
                                    file_size=int(meta.get("file_size", 0)),
                                    sha256_hash=meta.get("sha256_hash"),
                                    phash=meta.get("phash"),
                                    width=meta.get("width"),
                                    height=meta.get("height"),
                                    aspect_ratio=meta.get("aspect_ratio"),
                                    detected_format=meta.get("detected_format"),
                                    declared_extension=url_path_ext,
                                    color_mode=meta.get("color_mode"),
                                    thumbnail_filename=meta.get("thumbnail_filename"),
                                    label=lbl_val,
                                    has_label_field=has_lbl,
                                    text_value=txt_val,
                                    error_reason=meta.get("error_reason"),
                                    raw_record=dict(row),
                                    quality_metrics=q_metrics,
                                    source_url=raw_ref_str,
                                    fetch_status="fetched",
                                )
                            )
                        else:
                            err_cat = fres.error_category if fres else "invalid_url"
                            err_det = fres.error_detail if fres else "Malformed or unreachable URL."
                            records.append(
                                PreprocessedImageRecord(
                                    record_id=final_id,
                                    row_number=row_num,
                                    relative_path=raw_ref_str[:512],
                                    filename=url_basename[:255],
                                    image_exists=False,
                                    is_readable=False,
                                    is_corrupted=False,
                                    declared_extension=url_path_ext,
                                    label=lbl_val,
                                    has_label_field=has_lbl,
                                    text_value=txt_val,
                                    error_reason=f"{err_cat}: {err_det}",
                                    raw_record=dict(row),
                                    quality_metrics={
                                        "url_fetch": {
                                            "final_url": fres.final_url if fres else None,
                                            "http_status": fres.http_status if fres else None,
                                            "content_type": fres.content_type if fres else None,
                                        }
                                    },
                                    source_url=raw_ref_str,
                                    fetch_status=err_cat,
                                )
                            )
                        continue

                    if disk_path is not None and disk_path.is_file():
                        ext = Path(disk_path).suffix.lower().lstrip(".")
                        meta = inspect_single_image_file(
                            disk_path,
                            bundle_id=bundle_id,
                            thumb_key=f"rec_{row_num}",
                            declared_extension=ext,
                        )
                        records.append(
                            PreprocessedImageRecord(
                                record_id=final_id,
                                row_number=row_num,
                                relative_path=matched_rel,
                                filename=posixpath.basename(matched_rel or raw_img_ref or f"record_{row_num}"),
                                image_exists=bool(meta["image_exists"]),
                                is_readable=bool(meta["is_readable"]),
                                is_corrupted=bool(meta["is_corrupted"]),
                                file_size=int(meta.get("file_size", 0)),
                                sha256_hash=meta.get("sha256_hash"),
                                phash=meta.get("phash"),
                                width=meta.get("width"),
                                height=meta.get("height"),
                                aspect_ratio=meta.get("aspect_ratio"),
                                detected_format=meta.get("detected_format"),
                                declared_extension=meta.get("declared_extension"),
                                color_mode=meta.get("color_mode"),
                                thumbnail_filename=meta.get("thumbnail_filename"),
                                label=lbl_val,
                                has_label_field=has_lbl,
                                text_value=txt_val,
                                error_reason=meta.get("error_reason"),
                                raw_record=dict(row),
                                quality_metrics=dict(meta.get("quality_metrics") or {}),
                            )
                        )
                    else:
                        disp_name = posixpath.basename(str(raw_img_ref)) if raw_img_ref else f"missing_row_{row_num}"
                        records.append(
                            PreprocessedImageRecord(
                                record_id=final_id,
                                row_number=row_num,
                                relative_path=str(raw_img_ref).strip() if raw_img_ref is not None else None,
                                filename=disp_name,
                                image_exists=False,
                                is_readable=False,
                                is_corrupted=False,
                                declared_extension=Path(disp_name).suffix.lower().lstrip(".") or None,
                                label=lbl_val,
                                has_label_field=has_lbl,
                                text_value=txt_val,
                                error_reason=ref_err or "missing_image_file",
                                raw_record=dict(row),
                            )
                        )
        else:
            # Image-only mode: process all extracted image files (and optionally any standalone non-image files flagged)
            for batch in _iter_batches(list(enumerate(sorted(extracted_images), start=1)), batch_size):
                for row_num, rel_path in batch:
                    disk_path = resolve_safe_image_member_path(extracted_dir, rel_path)
                    ext = Path(rel_path).suffix.lower().lstrip(".")
                    parts = [p for p in rel_path.replace("\\", "/").split("/") if p]
                    folder_label = parts[-2] if len(parts) >= 2 else None
                    meta = inspect_single_image_file(
                        disk_path,
                        bundle_id=bundle_id,
                        thumb_key=f"rec_{row_num}",
                        declared_extension=ext,
                    )
                    records.append(
                        PreprocessedImageRecord(
                            record_id=f"img_{row_num}",
                            row_number=row_num,
                            relative_path=rel_path,
                            filename=posixpath.basename(rel_path),
                            image_exists=bool(meta["image_exists"]),
                            is_readable=bool(meta["is_readable"]),
                            is_corrupted=bool(meta["is_corrupted"]),
                            file_size=int(meta.get("file_size", 0)),
                            sha256_hash=meta.get("sha256_hash"),
                            phash=meta.get("phash"),
                            width=meta.get("width"),
                            height=meta.get("height"),
                            aspect_ratio=meta.get("aspect_ratio"),
                            detected_format=meta.get("detected_format"),
                            declared_extension=meta.get("declared_extension"),
                            color_mode=meta.get("color_mode"),
                            thumbnail_filename=meta.get("thumbnail_filename"),
                            label=None,
                            has_label_field=False,
                            error_reason=meta.get("error_reason"),
                            raw_record={},
                            quality_metrics=dict(meta.get("quality_metrics") or {}),
                            folder_label=folder_label,
                        )
                    )

        if not records and non_image_files:
            # Handle archives containing invalid/unsupported image extensions
            for row_num, rel_path in enumerate(sorted(non_image_files), start=1):
                ext = Path(rel_path).suffix.lower().lstrip(".")
                records.append(
                    PreprocessedImageRecord(
                        record_id=f"file_{row_num}",
                        row_number=row_num,
                        relative_path=rel_path,
                        filename=posixpath.basename(rel_path),
                        image_exists=True,
                        is_readable=False,
                        is_corrupted=False,
                        file_size=resolve_safe_image_member_path(extracted_dir, rel_path).stat().st_size,
                        declared_extension=ext or None,
                        error_reason=f"Unsupported file format '.{ext}'.",
                    )
                )

        stats = _compute_image_stats(records)
        stats["non_image_files_count"] = len(non_image_files)
        return PreprocessedImageDataset(
            dataset_mode=dataset_mode,
            source_type=source_type,
            bundle_id=bundle_id,
            extracted_dir=extracted_dir,
            records=records,
            available_columns=available_columns,
            selected_image_column=chosen_img_col,
            selected_text_column=chosen_txt_col,
            selected_label_column=chosen_lbl_col,
            metadata_filename=meta_filename,
            metadata_file_type=meta_file_type,
            image_stats=stats,
            non_image_files=non_image_files,
        )
    except Exception:
        shutil.rmtree(bundle_dir, ignore_errors=True)
        raise
