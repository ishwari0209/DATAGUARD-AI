"""Generalized Image Quality & Dimension Correction Processor.

Executes real Pillow/NumPy/OpenCV image-processing operations on copies in cleaned
output storage while strictly preserving aspect ratio (padding or cropping, never
stretching) and keeping original uploaded files immutable.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None

IMAGE_TRANSFORM_ORDER = {
    "convert_color_mode": 1,
    "denoise_image": 2,
    "adjust_brightness": 3,
    "adjust_exposure": 3,
    "enhance_contrast": 4,
    "upscale_image": 5,
    "sharpen_image": 6,
    "normalize_dimensions": 7,
    "normalize_dimensions_crop": 7,
    "convert_format": 8,
}

IMAGE_PROCESSING_ACTIONS = frozenset(IMAGE_TRANSFORM_ORDER.keys())

_DIM_RE = re.compile(r"(\d{1,5})\s*[x×*]\s*(\d{1,5})", re.IGNORECASE)


def parse_dimensions_spec(
    spec: Optional[str],
    default_width: Optional[int],
    default_height: Optional[int],
    default_strategy: str = "pad",
) -> Tuple[int, int, str]:
    """Parse target `(width, height, strategy)` from user text or fallback reference dimensions."""
    strategy = default_strategy
    tw = int(default_width) if default_width else 0
    th = int(default_height) if default_height else 0

    if spec:
        raw = str(spec).strip()
        low = raw.lower()
        if "crop" in low:
            strategy = "crop"
        elif "pad" in low or "letterbox" in low:
            strategy = "pad"
        m = _DIM_RE.search(raw)
        if m:
            tw = int(m.group(1))
            th = int(m.group(2))
        elif raw and low not in {"standard", "pad", "crop"}:
            raise ValueError(
                f"Invalid dimension specification '{spec}'. Expected format like '640x427' or '640x427 (crop)'."
            )

    if tw <= 0 or th <= 0 or tw > 8192 or th > 8192:
        raise ValueError(f"Target dimensions ({tw}x{th}) must be between 1 and 8192 pixels.")
    if strategy not in {"pad", "crop"}:
        strategy = "pad"
    return tw, th, strategy


def _ensure_filterable(im: Image.Image) -> Tuple[Image.Image, Optional[Image.Image]]:
    """Split alpha channel if present and ensure RGB or L mode for spatial/tonal filters."""
    if im.mode == "RGBA":
        return im.convert("RGB"), im.getchannel("A")
    if im.mode == "LA":
        return im.convert("L"), im.getchannel("A")
    if im.mode == "PA":
        rgba = im.convert("RGBA")
        return rgba.convert("RGB"), rgba.getchannel("A")
    if im.mode not in {"RGB", "L"}:
        return im.convert("RGB"), None
    return im.copy(), None


def _reattach_alpha(work: Image.Image, alpha: Optional[Image.Image], orig_mode: str) -> Image.Image:
    if alpha is not None:
        if alpha.size != work.size:
            alpha = alpha.resize(work.size, Image.Resampling.LANCZOS)
        if work.mode == "L" and orig_mode == "LA":
            return Image.merge("LA", (work, alpha))
        rgb = work.convert("RGB")
        r, g, b = rgb.split()
        return Image.merge("RGBA", (r, g, b, alpha))
    return work


def _edge_fill_color(im: Image.Image) -> Any:
    """Estimate neutral border fill from perimeter pixels so letterbox padding looks natural."""
    arr = np.asarray(im)
    if arr.ndim == 2:
        border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
        return int(round(float(np.median(border)))) if border.size else 0
    if arr.ndim == 3:
        border = np.vstack([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]])
        med = np.median(border, axis=0)
        return tuple(int(round(float(x))) for x in med)
    return 0


def resize_preserving_aspect(
    im: Image.Image,
    target_width: int,
    target_height: int,
    strategy: str = "pad",
) -> Tuple[Image.Image, str]:
    """
    Resize an image to `(target_width, target_height)` while strictly preserving aspect ratio
    via either letterbox padding (`pad`) or centered cropping (`crop`). Never stretches content.
    """
    if target_width <= 0 or target_height <= 0:
        raise ValueError(f"Invalid target dimensions: {target_width}x{target_height}")

    src_w, src_h = im.size
    if src_w <= 0 or src_h <= 0:
        raise ValueError("Source image has invalid zero dimensions.")
    if src_w == target_width and src_h == target_height:
        return im.copy(), "No resize needed; already matches target dimensions"

    work = im.copy()
    if work.mode in {"P", "1", "I", "F"}:
        work = work.convert("RGBA" if "transparency" in work.info else "RGB")

    if strategy == "crop":
        fitted = ImageOps.fit(
            work,
            (target_width, target_height),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )
        return fitted, f"Aspect-preserving LANCZOS resize + center crop to {target_width}x{target_height}"

    # Default: uniform scale + centered edge-matched letterbox padding
    scale = min(target_width / float(src_w), target_height / float(src_h))
    scaled_w = max(1, min(target_width, int(round(src_w * scale))))
    scaled_h = max(1, min(target_height, int(round(src_h * scale))))
    scaled = work.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)

    if scaled_w == target_width and scaled_h == target_height:
        return scaled, f"Uniform aspect-preserving LANCZOS scale to {target_width}x{target_height}"

    fill = _edge_fill_color(scaled)
    canvas = Image.new(scaled.mode, (target_width, target_height), color=fill)
    offset_x = (target_width - scaled_w) // 2
    offset_y = (target_height - scaled_h) // 2
    canvas.paste(scaled, (offset_x, offset_y))
    return canvas, f"Aspect-preserving LANCZOS resize + letterbox padding to {target_width}x{target_height}"


def upscale_image_quality(
    im: Image.Image,
    min_width: int = 128,
    min_height: int = 128,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
    max_scale: float = 4.0,
    method_preset: Optional[str] = None,
) -> Tuple[Image.Image, str]:
    """Upscale low-resolution image while preserving aspect ratio cleanly."""
    src_w, src_h = im.size
    if src_w <= 0 or src_h <= 0:
        raise ValueError("Source image has invalid zero dimensions.")

    req_w = int(target_width or min_width or src_w * 2)
    req_h = int(target_height or min_height or src_h * 2)
    scale = max(req_w / float(src_w), req_h / float(src_h), 2.0)
    scale = min(max_scale, max(1.25, scale))

    new_w = max(src_w + 1, int(round(src_w * scale)))
    new_h = max(src_h + 1, int(round(src_h * scale)))

    work, alpha = _ensure_filterable(im)
    preset = (method_preset or "").lower()
    if "bicubic" in preset:
        upscaled = work.resize((new_w, new_h), Image.Resampling.BICUBIC)
        label = f"Aspect-preserving BICUBIC upscaling ({scale:.2f}x to {new_w}x{new_h})"
    else:
        upscaled = work.resize((new_w, new_h), Image.Resampling.LANCZOS)
        upscaled = upscaled.filter(ImageFilter.UnsharpMask(radius=1.0, percent=60, threshold=3))
        label = f"Aspect-preserving LANCZOS upscaling ({scale:.2f}x to {new_w}x{new_h}) with mild edge crispness"
    out = _reattach_alpha(upscaled, alpha, im.mode)
    return out, label


def sharpen_blurry_image(
    im: Image.Image,
    blur_score: Optional[float] = None,
    blur_threshold: float = 80.0,
    method_preset: Optional[str] = None,
) -> Tuple[Image.Image, str]:
    """Apply controlled unsharp-mask or detail sharpening calibrated to measured blur deficit."""
    work, alpha = _ensure_filterable(im)
    score = float(blur_score) if blur_score is not None else 25.0
    deficit_ratio = max(0.0, min(1.0, (blur_threshold - score) / max(blur_threshold, 1.0)))
    preset = (method_preset or "").lower()
    if "gentle" in preset:
        percent = int(round(80 + deficit_ratio * 45))
        radius = 1.0
        sharpened = work.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=3))
        method = f"Gentle UnsharpMask sharpening (radius={radius}, percent={percent}%)"
    elif "detail" in preset or "edge" in preset:
        detail = work.filter(ImageFilter.DETAIL)
        blended = Image.blend(work, detail, alpha=0.45)
        percent = int(round(105 + deficit_ratio * 60))
        radius = 1.2
        sharpened = blended.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=2))
        method = f"Edge-detail blend + controlled UnsharpMask (radius={radius}, percent={percent}%)"
    else:
        percent = int(round(115 + deficit_ratio * 95))
        radius = round(1.15 + deficit_ratio * 0.55, 2)
        sharpened = work.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=2))
        if deficit_ratio > 0.65:
            sharpened = sharpened.filter(ImageFilter.UnsharpMask(radius=1.0, percent=90, threshold=3))
        method = f"Controlled UnsharpMask sharpening (radius={radius}, percent={percent}%)"
    out = _reattach_alpha(sharpened, alpha, im.mode)
    return out, method


def denoise_noisy_image(
    im: Image.Image,
    noise_level: Optional[float] = None,
    method_preset: Optional[str] = None,
) -> Tuple[Image.Image, str]:
    """Apply edge-preserving denoising (bilateral filter when OpenCV available, else blended median filter)."""
    work, alpha = _ensure_filterable(im)
    lvl = float(noise_level) if noise_level is not None else 25.0
    preset = (method_preset or "").lower()

    if "mild" in preset or "light" in preset:
        filtered_im = work.filter(ImageFilter.MedianFilter(size=3))
        denoised = Image.blend(work, filtered_im, alpha=0.55)
        method = "Gentle 3x3 median denoising (blend=0.55)"
    elif cv2 is not None and work.mode == "RGB":
        arr = np.asarray(work, dtype=np.uint8)
        sigma_color = max(35.0, min(85.0, lvl * 2.2))
        sigma_space = 7.0
        filtered = cv2.bilateralFilter(arr, d=5, sigmaColor=sigma_color, sigmaSpace=sigma_space)
        if lvl >= 32.0:
            filtered = cv2.medianBlur(filtered, 3)
        denoised = Image.fromarray(filtered, mode="RGB")
        method = f"Edge-preserving bilateral denoising (sigmaColor={sigma_color:.0f})"
    else:
        filtered_im = work.filter(ImageFilter.MedianFilter(size=3))
        blend_alpha = 0.90 if lvl >= 30.0 else 0.78
        denoised = Image.blend(work, filtered_im, alpha=blend_alpha)
        method = f"Controlled 3x3 median denoising (blend={blend_alpha:.2f})"

    out = _reattach_alpha(denoised, alpha, im.mode)
    return out, method


def adjust_image_brightness(
    im: Image.Image,
    mean_brightness: Optional[float] = None,
    mode: str = "brighten",
    target_brightness: float = 128.0,
) -> Tuple[Image.Image, str]:
    """Apply smooth luminance-preserving gamma adjustment for underexposed or overexposed images."""
    work, alpha = _ensure_filterable(im)
    arr = np.asarray(work, dtype=np.float32)

    if mean_brightness is None:
        gray_mean = float(np.mean(np.asarray(work.convert("L"), dtype=np.float32)))
    else:
        gray_mean = float(mean_brightness)

    clamped_mean = max(6.0, min(249.0, gray_mean))
    if mode == "darken" or clamped_mean > 195.0:
        target = min(175.0, max(135.0, target_brightness + 15.0))
        gamma = math.log(target / 255.0) / math.log(clamped_mean / 255.0)
        gamma = max(1.18, min(2.15, gamma))
        label = "exposure highlight recovery"
    else:
        target = max(110.0, min(145.0, target_brightness))
        gamma = math.log(target / 255.0) / math.log(clamped_mean / 255.0)
        gamma = max(0.42, min(0.85, gamma))
        label = "shadow/brightness gamma lift"

    normalized = np.clip(arr / 255.0, 0.0, 1.0)
    corrected = np.clip(np.power(normalized, gamma) * 255.0, 0.0, 255.0).astype(np.uint8)
    adj = Image.fromarray(corrected, mode=work.mode)
    out = _reattach_alpha(adj, alpha, im.mode)
    return out, f"Adaptive luminance {label} (gamma={gamma:.2f})"


def enhance_image_contrast(
    im: Image.Image,
    contrast_std: Optional[float] = None,
) -> Tuple[Image.Image, str]:
    """Apply percentile autocontrast blended smoothly with subtle local contrast boost."""
    work, alpha = _ensure_filterable(im)
    auto = ImageOps.autocontrast(work, cutoff=1.0, preserve_tone=True)
    blend_alpha = 0.80 if (contrast_std is None or float(contrast_std) < 15.0) else 0.65
    blended = Image.blend(work, auto, alpha=blend_alpha)
    boosted = ImageEnhance.Contrast(blended).enhance(1.12)
    out = _reattach_alpha(boosted, alpha, im.mode)
    return out, f"Tone-preserving autocontrast enhancement (blend={blend_alpha:.2f}, contrast=1.12x)"


def apply_single_image_operation(
    im: Image.Image,
    action: str,
    *,
    reference_values: Optional[Dict[str, Any]] = None,
    edited_value: Optional[str] = None,
    suggested_value: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[Image.Image, str]:
    """Dispatch and execute a single approved image-processing correction step."""
    ref = dict(reference_values or {})
    cfg = dict(config or {})

    if action == "convert_color_mode":
        target_mode = str(edited_value or suggested_value or ref.get("target_color_mode") or "RGB").upper()
        if im.mode == target_mode:
            return im.copy(), f"Already in {target_mode} color mode"
        return im.convert(target_mode), f"Color mode conversion ({im.mode} -> {target_mode})"

    if action in {"normalize_dimensions", "normalize_dimensions_crop"}:
        default_strat = "crop" if action == "normalize_dimensions_crop" else str(ref.get("aspect_strategy_default") or "pad")
        dw, dh, strat = parse_dimensions_spec(
            edited_value or suggested_value,
            ref.get("target_width") or ref.get("dominant_width"),
            ref.get("target_height") or ref.get("dominant_height"),
            default_strategy=default_strat,
        )
        return resize_preserving_aspect(im, dw, dh, strategy=strat)

    if action == "upscale_image":
        min_w = int(ref.get("target_width") or ref.get("min_width") or cfg.get("min_width") or 128)
        min_h = int(ref.get("target_height") or ref.get("min_height") or cfg.get("min_height") or 128)
        preset = edited_value or suggested_value
        if edited_value and _DIM_RE.search(str(edited_value)):
            ew, eh, _ = parse_dimensions_spec(edited_value, min_w, min_h)
            min_w, min_h = ew, eh
        return upscale_image_quality(im, min_width=min_w, min_height=min_h, method_preset=preset)

    if action == "sharpen_image":
        return sharpen_blurry_image(
            im,
            blur_score=ref.get("blur_score"),
            blur_threshold=float(ref.get("blur_threshold") or cfg.get("blur_threshold") or 80.0),
            method_preset=edited_value or suggested_value,
        )

    if action == "denoise_image":
        return denoise_noisy_image(
            im,
            noise_level=ref.get("noise_level"),
            method_preset=edited_value or suggested_value,
        )

    if action == "adjust_brightness":
        preset = (edited_value or suggested_value or "").lower()
        out_im, m_label = adjust_image_brightness(
            im,
            mean_brightness=ref.get("mean_brightness"),
            mode="brighten",
        )
        if "contrast" in preset:
            out_im, c_label = enhance_image_contrast(out_im, contrast_std=ref.get("contrast_std"))
            return out_im, f"{m_label} + {c_label}"
        return out_im, m_label

    if action == "adjust_exposure":
        return adjust_image_brightness(
            im,
            mean_brightness=ref.get("mean_brightness"),
            mode="darken",
        )

    if action == "enhance_contrast":
        preset = (edited_value or suggested_value or "").lower()
        if "mild" in preset or "1.25" in preset:
            work, alpha = _ensure_filterable(im)
            boosted = ImageEnhance.Contrast(work).enhance(1.25)
            return _reattach_alpha(boosted, alpha, im.mode), "Mild contrast boost (1.25x)"
        return enhance_image_contrast(im, contrast_std=ref.get("contrast_std"))

    raise ValueError(f"Unsupported image processing action '{action}'.")
