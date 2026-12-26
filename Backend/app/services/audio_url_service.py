"""Secure HTTP/HTTPS audio URL fetching, audio container/MIME validation, and caching service.

Reuses SSRF, DNS-resolution, scheme, and IP-range validation helpers from
app.services.image_url_service without duplicating security policy logic.
"""

from __future__ import annotations

import hashlib
import mimetypes
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urljoin, urlsplit

import httpx

from app.services.image_url_service import (
    DEFAULT_MAX_REDIRECTS,
    DEFAULT_MAX_UNIQUE_URLS,
    DEFAULT_URL_RETRIES,
    DEFAULT_URL_TIMEOUT_SECONDS,
    is_http_or_https_url,
    validate_image_url_syntax as validate_url_syntax,
    validate_url_and_resolve,
)

SUPPORTED_AUDIO_EXTENSIONS = {
    "wav",
    "mp3",
    "flac",
    "ogg",
    "m4a",
    "aac",
    "wma",
    "aiff",
    "aif",
    "opus",
}

DEFAULT_MAX_AUDIO_DOWNLOAD_BYTES = 25 * 1024 * 1024  # 25 MB streaming limit per recording

_ASF_GUID_PREFIX = b"\x30\x26\xb2\x75\x8e\x66\xcf\x11\xa6\xd9\x00\xaa\x00\x62\xce\x6c"
_HTML_OR_DOC_MARKERS = (
    b"<!doctype html",
    b"<html",
    b"<head",
    b"<body",
    b"<script",
    b"<?xml",
    b"<svg",
    b"%pdf-",
)
_NON_AUDIO_CONTENT_TYPES = (
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "application/json",
    "application/xml",
    "text/xml",
    "application/pdf",
)

_EXT_FROM_AUDIO_MIME = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/vnd.wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/ogg": "ogg",
    "application/ogg": "ogg",
    "audio/opus": "opus",
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
    "audio/m4a": "m4a",
    "audio/aac": "aac",
    "audio/x-aac": "aac",
    "audio/aacp": "aac",
    "audio/x-ms-wma": "wma",
    "video/x-ms-asf": "wma",
    "audio/aiff": "aiff",
    "audio/x-aiff": "aiff",
}


@dataclass
class AudioUrlFetchResult:
    url: str
    final_url: Optional[str]
    ok: bool
    cached_filename: Optional[str] = None
    cached_disk_path: Optional[Path] = None
    detected_format: Optional[str] = None
    http_status: Optional[int] = None
    content_type: Optional[str] = None
    file_size: int = 0
    error_category: Optional[str] = None
    error_detail: Optional[str] = None


def detect_audio_signature(head_bytes: bytes) -> Optional[str]:
    """Identify audio container format from file header bytes without trusting extension."""
    if not head_bytes or len(head_bytes) < 4:
        return None

    if len(head_bytes) >= 12 and head_bytes[:4] == b"RIFF" and head_bytes[8:12] == b"WAVE":
        return "WAV"
    if len(head_bytes) >= 12 and head_bytes[:4] == b"FORM" and head_bytes[8:12] in {b"AIFF", b"AIFC"}:
        return "AIFF"
    if head_bytes[:4] == b"fLaC":
        return "FLAC"
    if head_bytes[:4] == b"OggS":
        if b"OpusHead" in head_bytes[:64]:
            return "OPUS"
        return "OGG"
    if head_bytes[:3] == b"ID3":
        return "MP3"
    if head_bytes[:4] == b"ADIF":
        return "AAC"
    if head_bytes.startswith(_ASF_GUID_PREFIX):
        return "WMA"

    # ISO BMFF ftyp box (M4A / MP4 audio)
    if len(head_bytes) >= 12 and head_bytes[4:8] == b"ftyp":
        brand = head_bytes[8:12]
        if brand in {b"M4A ", b"M4B ", b"M4P ", b"mp42", b"isom", b"iso2", b"3gp4"}:
            return "M4A"

    # Raw MPEG Audio / ADTS frame sync (11-bit or 12-bit syncword 0xFFE)
    b0, b1 = head_bytes[0], head_bytes[1]
    if b0 == 0xFF and (b1 & 0xE0) == 0xE0:
        layer_bits = (b1 & 0x06) >> 1
        if layer_bits == 0:  # ADTS AAC
            return "AAC"
        if layer_bits in {1, 2, 3}:  # MPEG Layer III / II / I
            return "MP3"

    return None


def validate_audio_magic_bytes(content: bytes, declared_ext: str = "") -> Tuple[bool, Optional[str], Optional[str]]:
    """Validate audio header signature and reject HTML/documents/images/corrupt payloads."""
    if not content or len(content) < 4:
        return False, None, "Audio payload is empty or too short."

    head = content[:128]
    stripped = head.lstrip().lower()
    if any(stripped.startswith(m) for m in _HTML_OR_DOC_MARKERS):
        return False, None, "Payload contains HTML/XML/document markup instead of audio."
    if (
        head.startswith(b"\x89PNG\r\n\x1a\n")
        or head.startswith(b"\xff\xd8\xff")
        or head.startswith((b"GIF87a", b"GIF89a"))
        or (head.startswith(b"PK\x03\x04") and declared_ext.lower() != "zip")
    ):
        return False, None, "Payload contains image or archive data instead of audio."

    sig_fmt = detect_audio_signature(head)
    if sig_fmt:
        return True, sig_fmt, None

    return False, None, "Unrecognized or unsupported audio container signature."


def _looks_like_non_audio_response(content_type: Optional[str], head_bytes: bytes) -> Optional[str]:
    ct = (content_type or "").split(";", 1)[0].strip().lower()
    if ct in _NON_AUDIO_CONTENT_TYPES or ct.startswith(("text/", "image/")):
        return f"URL returned non-audio Content-Type '{ct}'."
    stripped = head_bytes.lstrip().lower()
    if any(stripped.startswith(m) for m in _HTML_OR_DOC_MARKERS):
        return "URL returned HTML/XML/document markup instead of audio data."
    if head_bytes.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a")):
        return "URL returned image bytes instead of audio data."
    return None


def _pick_audio_cache_extension(url: str, content_type: Optional[str], detected_format: Optional[str]) -> str:
    if detected_format:
        fmt_low = detected_format.lower()
        return "aiff" if fmt_low == "aif" else fmt_low
    ct = (content_type or "").split(";", 1)[0].strip().lower()
    if ct in _EXT_FROM_AUDIO_MIME:
        return _EXT_FROM_AUDIO_MIME[ct]
    guessed = mimetypes.guess_extension(ct) if ct else None
    if guessed:
        clean_g = guessed.lstrip(".").lower()
        if clean_g in SUPPORTED_AUDIO_EXTENSIONS:
            return clean_g
    path_ext = Path(urlsplit(url).path).suffix.lower().lstrip(".")
    if path_ext in SUPPORTED_AUDIO_EXTENSIONS:
        return "aiff" if path_ext == "aif" else path_ext
    return "bin"


def fetch_and_cache_audio_url(
    url: str,
    cache_dir: Path,
    *,
    timeout_seconds: float = DEFAULT_URL_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_URL_RETRIES,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
    max_bytes: int = DEFAULT_MAX_AUDIO_DOWNLOAD_BYTES,
    transport: Optional[httpx.BaseTransport] = None,
    resolver: Optional[Callable[[str, int], List[str]]] = None,
) -> AudioUrlFetchResult:
    """Safely fetch HTTP/HTTPS audio with shared SSRF guard, redirect checks, timeouts, and size cap."""
    clean_url = str(url).strip() if url is not None else ""
    valid, err_cat, err_msg, _ = validate_url_and_resolve(clean_url, resolver=resolver)
    if not valid:
        return AudioUrlFetchResult(
            url=clean_url,
            final_url=None,
            ok=False,
            error_category=err_cat,
            error_detail=err_msg,
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    headers = {
        "User-Agent": "DataGuardAI-AudioInspector/1.0",
        "Accept": "audio/wav,audio/mpeg,audio/flac,audio/ogg,audio/mp4,audio/aac,audio/opus,audio/*;q=0.9,*/*;q=0.5",
    }

    last_err_cat = "inaccessible_url"
    last_err_detail = "Failed to fetch audio URL."
    last_status: Optional[int] = None

    client_kwargs: Dict[str, Any] = {
        "follow_redirects": False,
        "timeout": httpx.Timeout(timeout_seconds),
        "headers": headers,
        "trust_env": False,
    }
    if transport is not None:
        client_kwargs["transport"] = transport

    with httpx.Client(**client_kwargs) as client:
        for attempt in range(max(0, max_retries) + 1):
            current_url = clean_url
            retryable = False
            try:
                for hop in range(max_redirects + 1):
                    hop_valid, hop_err_cat, hop_err_msg, _ = validate_url_and_resolve(
                        current_url, resolver=resolver
                    )
                    if not hop_valid:
                        return AudioUrlFetchResult(
                            url=clean_url,
                            final_url=current_url,
                            ok=False,
                            error_category=hop_err_cat,
                            error_detail=(
                                f"Redirect destination blocked: {hop_err_msg}" if hop > 0 else hop_err_msg
                            ),
                        )

                    with client.stream("GET", current_url) as resp:
                        last_status = resp.status_code
                        if resp.status_code in {301, 302, 303, 307, 308}:
                            loc = resp.headers.get("location")
                            if not loc:
                                return AudioUrlFetchResult(
                                    url=clean_url,
                                    final_url=current_url,
                                    ok=False,
                                    http_status=resp.status_code,
                                    error_category="http_error",
                                    error_detail=f"HTTP {resp.status_code} redirect missing Location header.",
                                )
                            if hop >= max_redirects:
                                return AudioUrlFetchResult(
                                    url=clean_url,
                                    final_url=current_url,
                                    ok=False,
                                    http_status=resp.status_code,
                                    error_category="inaccessible_url",
                                    error_detail=f"Exceeded maximum redirect limit ({max_redirects}).",
                                )
                            current_url = urljoin(current_url, loc.strip())
                            continue

                        if resp.status_code >= 400:
                            last_err_cat = "http_error"
                            last_err_detail = f"HTTP {resp.status_code} returned for '{current_url}'."
                            if resp.status_code in {429, 502, 503, 504} and attempt < max_retries:
                                retryable = True
                                break
                            return AudioUrlFetchResult(
                                url=clean_url,
                                final_url=current_url,
                                ok=False,
                                http_status=resp.status_code,
                                error_category="http_error",
                                error_detail=last_err_detail,
                            )

                        content_type = resp.headers.get("content-type")
                        content_len_hdr = resp.headers.get("content-length")
                        if content_len_hdr:
                            try:
                                declared_len = int(content_len_hdr)
                                if declared_len > max_bytes:
                                    return AudioUrlFetchResult(
                                        url=clean_url,
                                        final_url=current_url,
                                        ok=False,
                                        http_status=resp.status_code,
                                        content_type=content_type,
                                        error_category="size_limit_exceeded",
                                        error_detail=(
                                            f"Remote audio size ({declared_len} bytes) exceeds limit ({max_bytes} bytes)."
                                        ),
                                    )
                            except ValueError:
                                pass

                        chunks: List[bytes] = []
                        total_bytes = 0
                        first_chunk = b""
                        for chunk in resp.iter_bytes(65536):
                            if not chunk:
                                continue
                            if not first_chunk:
                                first_chunk = chunk[:512]
                                early_msg = _looks_like_non_audio_response(content_type, first_chunk)
                                if early_msg:
                                    return AudioUrlFetchResult(
                                        url=clean_url,
                                        final_url=current_url,
                                        ok=False,
                                        http_status=resp.status_code,
                                        content_type=content_type,
                                        error_category="html_or_non_audio",
                                        error_detail=early_msg,
                                    )
                            total_bytes += len(chunk)
                            if total_bytes > max_bytes:
                                return AudioUrlFetchResult(
                                    url=clean_url,
                                    final_url=current_url,
                                    ok=False,
                                    http_status=resp.status_code,
                                    content_type=content_type,
                                    file_size=total_bytes,
                                    error_category="size_limit_exceeded",
                                    error_detail=f"Download aborted after exceeding {max_bytes} byte limit.",
                                )
                            chunks.append(chunk)

                        if total_bytes == 0:
                            non_audio_msg = _looks_like_non_audio_response(content_type, b"")
                            if non_audio_msg:
                                return AudioUrlFetchResult(
                                    url=clean_url,
                                    final_url=current_url,
                                    ok=False,
                                    http_status=resp.status_code,
                                    content_type=content_type,
                                    error_category="html_or_non_audio",
                                    error_detail=non_audio_msg,
                                )
                            return AudioUrlFetchResult(
                                url=clean_url,
                                final_url=current_url,
                                ok=False,
                                http_status=resp.status_code,
                                content_type=content_type,
                                error_category="inaccessible_url",
                                error_detail="Remote server returned an empty response body.",
                            )

                        raw_bytes = b"".join(chunks)
                        decl_ext = Path(urlsplit(current_url).path).suffix.lower().lstrip(".")
                        sig_ok, sig_fmt, sig_err = validate_audio_magic_bytes(raw_bytes, decl_ext)
                        if not sig_ok:
                            return AudioUrlFetchResult(
                                url=clean_url,
                                final_url=current_url,
                                ok=False,
                                http_status=resp.status_code,
                                content_type=content_type,
                                file_size=total_bytes,
                                error_category="unsupported_or_invalid_audio",
                                error_detail=sig_err,
                            )

                        url_key = hashlib.sha256(clean_url.encode("utf-8")).hexdigest()[:24]
                        ext = _pick_audio_cache_extension(current_url, content_type, sig_fmt)
                        cached_name = f"{url_key}.{ext}"
                        cached_path = (cache_dir / cached_name).resolve()
                        if cached_path.parent != cache_dir.resolve():
                            raise ValueError("Resolved cache path escapes audio bundle cache directory.")
                        cached_path.write_bytes(raw_bytes)
                        return AudioUrlFetchResult(
                            url=clean_url,
                            final_url=current_url,
                            ok=True,
                            cached_filename=cached_name,
                            cached_disk_path=cached_path,
                            detected_format=sig_fmt,
                            http_status=resp.status_code,
                            content_type=content_type,
                            file_size=total_bytes,
                        )
            except httpx.TimeoutException as exc:
                last_err_cat = "timeout"
                last_err_detail = f"Request timed out fetching '{current_url}': {exc}"
                retryable = attempt < max_retries
            except httpx.RequestError as exc:
                last_err_cat = "inaccessible_url"
                last_err_detail = f"Network error fetching '{current_url}': {exc}"
                retryable = attempt < max_retries

            if not retryable:
                break
            time.sleep(0.15 * (attempt + 1))

    return AudioUrlFetchResult(
        url=clean_url,
        final_url=None,
        ok=False,
        http_status=last_status,
        error_category=last_err_cat,
        error_detail=last_err_detail,
    )


def fetch_audio_urls_deduplicated(
    urls: Iterable[Optional[str]],
    cache_dir: Path,
    *,
    max_unique_urls: int = DEFAULT_MAX_UNIQUE_URLS,
    timeout_seconds: float = DEFAULT_URL_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_URL_RETRIES,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
    max_bytes: int = DEFAULT_MAX_AUDIO_DOWNLOAD_BYTES,
    transport: Optional[httpx.BaseTransport] = None,
    resolver: Optional[Callable[[str, int], List[str]]] = None,
) -> Dict[str, AudioUrlFetchResult]:
    """Fetch each unique non-empty audio URL at most once and enforce per-dataset request caps."""
    results: Dict[str, AudioUrlFetchResult] = {}
    unique_ordered: List[str] = []
    seen = set()

    for raw in urls:
        if raw is None:
            continue
        s = str(raw).strip()
        if not s or s in seen:
            continue
        seen.add(s)
        unique_ordered.append(s)

    for idx, u in enumerate(unique_ordered):
        if idx >= max_unique_urls:
            results[u] = AudioUrlFetchResult(
                url=u,
                final_url=None,
                ok=False,
                error_category="inaccessible_url",
                error_detail=f"Exceeded maximum unique audio URL fetch limit ({max_unique_urls}) for this dataset.",
            )
            continue
        results[u] = fetch_and_cache_audio_url(
            u,
            cache_dir,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            max_redirects=max_redirects,
            max_bytes=max_bytes,
            transport=transport,
            resolver=resolver,
        )
    return results


__all__ = [
    "SUPPORTED_AUDIO_EXTENSIONS",
    "DEFAULT_MAX_AUDIO_DOWNLOAD_BYTES",
    "AudioUrlFetchResult",
    "detect_audio_signature",
    "validate_audio_magic_bytes",
    "is_http_or_https_url",
    "validate_url_syntax",
    "validate_url_and_resolve",
    "fetch_and_cache_audio_url",
    "fetch_audio_urls_deduplicated",
]
