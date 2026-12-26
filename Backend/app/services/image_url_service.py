"""Secure HTTP/HTTPS image URL validation, SSRF prevention, and bounded caching service."""

from __future__ import annotations

import hashlib
import ipaddress
import mimetypes
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urljoin, urlsplit

import httpx

ALLOWED_URL_SCHEMES = {"http", "https"}
DEFAULT_URL_TIMEOUT_SECONDS = 6.0
DEFAULT_URL_RETRIES = 1
DEFAULT_MAX_REDIRECTS = 5
DEFAULT_MAX_DOWNLOAD_BYTES = 15 * 1024 * 1024  # 15 MB per image
DEFAULT_MAX_UNIQUE_URLS = 500

_FORBIDDEN_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata",
    "metadata.google.internal",
    "metadata.goog",
    "instance-data",
    "169.254.169.254",
    "100.100.100.200",
    "fd00:ec2::254",
}
_FORBIDDEN_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".arpa")

_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_METADATA_NET = ipaddress.ip_network("169.254.0.0/16")

_HTML_MARKERS = (b"<!doctype html", b"<html", b"<head", b"<body", b"<script")
_TEXT_ERROR_CONTENT_TYPES = (
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "application/json",
    "application/xml",
    "text/xml",
    "image/svg+xml",
)

_EXT_FROM_MIME = {
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/pjpeg": "jpg",
    "image/png": "png",
    "image/webp": "webp",
    "image/bmp": "bmp",
    "image/x-ms-bmp": "bmp",
    "image/tiff": "tiff",
    "image/gif": "gif",
}


@dataclass
class UrlFetchResult:
    url: str
    final_url: Optional[str]
    ok: bool
    cached_filename: Optional[str] = None
    cached_disk_path: Optional[Path] = None
    http_status: Optional[int] = None
    content_type: Optional[str] = None
    file_size: int = 0
    error_category: Optional[str] = None
    error_detail: Optional[str] = None


def is_http_or_https_url(value: Any) -> bool:
    if value is None:
        return False
    s = str(value).strip()
    if len(s) < 8 or any(ch.isspace() for ch in s):
        return False
    low = s.lower()
    return low.startswith("http://") or low.startswith("https://")


def validate_image_url_syntax(raw_url: str) -> Tuple[bool, Optional[str], Optional[str]]:
    """Validate basic HTTP/HTTPS URL syntax without trusting extensions or resolving DNS."""
    if raw_url is None:
        return False, "empty_url", "URL is null or missing."
    s = str(raw_url).strip()
    if not s:
        return False, "empty_url", "URL is empty."
    if any(ord(ch) < 32 or ch.isspace() for ch in s):
        return False, "invalid_url", "URL contains invalid whitespace or control characters."

    try:
        parsed = urlsplit(s)
    except Exception as exc:
        return False, "invalid_url", f"Malformed URL syntax: {exc}"

    scheme = (parsed.scheme or "").lower()
    if not scheme:
        return False, "invalid_url", "URL is missing an http:// or https:// scheme."
    if scheme not in ALLOWED_URL_SCHEMES:
        return False, "unsafe_url_ssrf", f"Disallowed URL scheme '{scheme}'. Only HTTP/HTTPS are permitted."

    if parsed.username or parsed.password:
        return False, "unsafe_url_ssrf", "Embedded credentials in URLs are not permitted."

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname or not parsed.netloc:
        return False, "invalid_url", "URL must specify a valid host."

    try:
        port = parsed.port
        if port is not None and not (1 <= port <= 65535):
            return False, "invalid_url", "URL port is out of valid range."
    except ValueError as exc:
        return False, "invalid_url", f"Invalid URL port: {exc}"

    return True, None, None


def _is_forbidden_hostname(hostname: str) -> Optional[str]:
    host = hostname.strip().rstrip(".").lower()
    if not host:
        return "Empty hostname."
    if host in _FORBIDDEN_HOSTNAMES or any(host.endswith(suf) for suf in _FORBIDDEN_HOST_SUFFIXES):
        return f"Host '{host}' is blocked by SSRF policy."
    return None


def _is_forbidden_ip(ip_str: str) -> Optional[str]:
    try:
        ip_obj = ipaddress.ip_address(ip_str.split("%", 1)[0])
    except ValueError:
        return f"Invalid IP address '{ip_str}'."

    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped

    if ip_obj.is_loopback:
        return f"Loopback IP '{ip_obj}' is blocked."
    if ip_obj.is_private:
        return f"Private/internal IP '{ip_obj}' is blocked."
    if ip_obj.is_link_local or (isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _METADATA_NET):
        return f"Link-local/metadata IP '{ip_obj}' is blocked."
    if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _CGNAT_NET:
        return f"Shared CGNAT/internal IP '{ip_obj}' is blocked."
    if ip_obj.is_multicast or ip_obj.is_reserved or ip_obj.is_unspecified or not ip_obj.is_global:
        return f"Non-public IP '{ip_obj}' is blocked."
    return None


def _resolve_host_ips(hostname: str, port: int) -> List[str]:
    """Resolve hostname to unique IP strings using system DNS."""
    infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    ips: List[str] = []
    seen = set()
    for info in infos:
        sockaddr = info[4]
        if sockaddr and len(sockaddr) >= 1:
            ip_val = str(sockaddr[0])
            if ip_val not in seen:
                seen.add(ip_val)
                ips.append(ip_val)
    return ips


def validate_url_and_resolve(
    raw_url: str,
    *,
    resolver: Optional[Callable[[str, int], List[str]]] = None,
) -> Tuple[bool, Optional[str], Optional[str], List[str]]:
    """Validate URL syntax, enforce SSRF hostname & resolved-IP rules before connecting."""
    ok, err_cat, err_msg = validate_image_url_syntax(raw_url)
    if not ok:
        return False, err_cat, err_msg, []

    parsed = urlsplit(raw_url.strip())
    hostname = (parsed.hostname or "").strip().lower()
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)

    host_err = _is_forbidden_hostname(hostname)
    if host_err:
        return False, "unsafe_url_ssrf", host_err, []

    # Direct IP literal check first (prevents decimal/hex/ipv6 tricks reaching HTTP client)
    try:
        ip_lit_err = _is_forbidden_ip(hostname)
        try:
            ipaddress.ip_address(hostname.split("%", 1)[0])
            is_ip_literal = True
        except ValueError:
            is_ip_literal = False
        if is_ip_literal:
            if ip_lit_err:
                return False, "unsafe_url_ssrf", ip_lit_err, []
            return True, None, None, [hostname]
    except Exception:
        pass

    resolve_fn = resolver or _resolve_host_ips
    try:
        ips = resolve_fn(hostname, port)
    except OSError as exc:
        return False, "inaccessible_url", f"DNS resolution failed for '{hostname}': {exc}", []

    if not ips:
        return False, "inaccessible_url", f"No addresses resolved for '{hostname}'.", []

    for ip_val in ips:
        ip_err = _is_forbidden_ip(ip_val)
        if ip_err:
            return False, "unsafe_url_ssrf", f"Resolved address blocked for '{hostname}': {ip_err}", []

    return True, None, None, ips


def _pick_cache_extension(url: str, content_type: Optional[str]) -> str:
    ct = (content_type or "").split(";", 1)[0].strip().lower()
    if ct in _EXT_FROM_MIME:
        return _EXT_FROM_MIME[ct]
    guessed = mimetypes.guess_extension(ct) if ct else None
    if guessed:
        clean_g = guessed.lstrip(".").lower()
        if clean_g == "jpeg":
            return "jpg"
        if clean_g in {"jpg", "png", "webp", "bmp", "tiff", "tif", "gif"}:
            return clean_g

    path_ext = Path(urlsplit(url).path).suffix.lower().lstrip(".")
    if path_ext == "jpeg":
        return "jpg"
    if path_ext in {"jpg", "png", "webp", "bmp", "tiff", "tif", "gif"}:
        return path_ext
    return "bin"


def _looks_like_html_or_text(content_type: Optional[str], head_bytes: bytes) -> Optional[str]:
    ct = (content_type or "").split(";", 1)[0].strip().lower()
    if ct in _TEXT_ERROR_CONTENT_TYPES or ct.startswith("text/"):
        return f"URL returned non-image Content-Type '{ct}'."
    stripped = head_bytes.lstrip().lower()
    if any(stripped.startswith(marker) for marker in _HTML_MARKERS):
        return "URL returned HTML markup instead of image data."
    if stripped.startswith(b"<svg"):
        return "URL returned SVG/XML markup rather than a supported raster image."
    return None


def fetch_and_cache_image_url(
    url: str,
    cache_dir: Path,
    *,
    timeout_seconds: float = DEFAULT_URL_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_URL_RETRIES,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    transport: Optional[httpx.BaseTransport] = None,
    resolver: Optional[Callable[[str, int], List[str]]] = None,
) -> UrlFetchResult:
    """Safely fetch an HTTP/HTTPS image URL with per-hop SSRF validation, timeouts, retries & size caps."""
    clean_url = str(url).strip() if url is not None else ""
    valid, err_cat, err_msg, _ = validate_url_and_resolve(clean_url, resolver=resolver)
    if not valid:
        return UrlFetchResult(
            url=clean_url,
            final_url=None,
            ok=False,
            error_category=err_cat,
            error_detail=err_msg,
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    headers = {
        "User-Agent": "DataGuardAI-ImageInspector/1.0",
        "Accept": "image/jpeg,image/png,image/webp,image/gif,image/bmp,image/tiff,image/*;q=0.9,*/*;q=0.5",
    }

    last_err_cat = "inaccessible_url"
    last_err_detail = "Failed to fetch image URL."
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
                    # Validate every single hop before issuing request (prevents open-redirect SSRF)
                    hop_valid, hop_err_cat, hop_err_msg, _ = validate_url_and_resolve(
                        current_url, resolver=resolver
                    )
                    if not hop_valid:
                        return UrlFetchResult(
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
                                return UrlFetchResult(
                                    url=clean_url,
                                    final_url=current_url,
                                    ok=False,
                                    http_status=resp.status_code,
                                    error_category="http_error",
                                    error_detail=f"HTTP {resp.status_code} redirect missing Location header.",
                                )
                            if hop >= max_redirects:
                                return UrlFetchResult(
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
                            return UrlFetchResult(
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
                                    return UrlFetchResult(
                                        url=clean_url,
                                        final_url=current_url,
                                        ok=False,
                                        http_status=resp.status_code,
                                        content_type=content_type,
                                        error_category="size_limit_exceeded",
                                        error_detail=(
                                            f"Remote file size ({declared_len} bytes) exceeds limit ({max_bytes} bytes)."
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
                                early_msg = _looks_like_html_or_text(content_type, first_chunk)
                                if early_msg:
                                    return UrlFetchResult(
                                        url=clean_url,
                                        final_url=current_url,
                                        ok=False,
                                        http_status=resp.status_code,
                                        content_type=content_type,
                                        error_category="html_or_non_image",
                                        error_detail=early_msg,
                                    )
                            total_bytes += len(chunk)
                            if total_bytes > max_bytes:
                                return UrlFetchResult(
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
                            non_img_msg = _looks_like_html_or_text(content_type, b"")
                            if non_img_msg:
                                return UrlFetchResult(
                                    url=clean_url,
                                    final_url=current_url,
                                    ok=False,
                                    http_status=resp.status_code,
                                    content_type=content_type,
                                    error_category="html_or_non_image",
                                    error_detail=non_img_msg,
                                )
                            return UrlFetchResult(
                                url=clean_url,
                                final_url=current_url,
                                ok=False,
                                http_status=resp.status_code,
                                content_type=content_type,
                                error_category="inaccessible_url",
                                error_detail="Remote server returned an empty response body.",
                            )

                        raw_bytes = b"".join(chunks)
                        url_key = hashlib.sha256(clean_url.encode("utf-8")).hexdigest()[:24]
                        ext = _pick_cache_extension(current_url, content_type)
                        cached_name = f"{url_key}.{ext}"
                        cached_path = (cache_dir / cached_name).resolve()
                        if cached_path.parent != cache_dir.resolve():
                            raise ValueError("Resolved cache path escapes bundle cache directory.")
                        cached_path.write_bytes(raw_bytes)
                        return UrlFetchResult(
                            url=clean_url,
                            final_url=current_url,
                            ok=True,
                            cached_filename=cached_name,
                            cached_disk_path=cached_path,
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

    return UrlFetchResult(
        url=clean_url,
        final_url=None,
        ok=False,
        http_status=last_status,
        error_category=last_err_cat,
        error_detail=last_err_detail,
    )


def fetch_image_urls_deduplicated(
    urls: Iterable[Optional[str]],
    cache_dir: Path,
    *,
    max_unique_urls: int = DEFAULT_MAX_UNIQUE_URLS,
    timeout_seconds: float = DEFAULT_URL_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_URL_RETRIES,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    transport: Optional[httpx.BaseTransport] = None,
    resolver: Optional[Callable[[str, int], List[str]]] = None,
) -> Dict[str, UrlFetchResult]:
    """Fetch each unique non-empty URL at most once and enforce per-dataset request caps."""
    results: Dict[str, UrlFetchResult] = {}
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
            results[u] = UrlFetchResult(
                url=u,
                final_url=None,
                ok=False,
                error_category="inaccessible_url",
                error_detail=f"Exceeded maximum unique URL fetch limit ({max_unique_urls}) for this dataset.",
            )
            continue
        results[u] = fetch_and_cache_image_url(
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
