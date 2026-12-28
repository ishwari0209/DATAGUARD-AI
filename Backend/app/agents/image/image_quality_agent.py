"""Agent 3: Image Quality Detection Agent (Blur, Resolution, Size, Exposure, Aspect Ratio, Noise)."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

from app.services.image_preprocessing import PreprocessedImageRecord


class ImageQualityAgent:
    """Detects blurry, low-resolution, tiny, over/underexposed, low-contrast, extreme-aspect, and noisy images."""

    agent_name = "Image Quality Agent"
    issue_category = "image_quality"

    def detect(
        self,
        records: List[PreprocessedImageRecord],
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        cfg = dict(config or {})
        blur_threshold = float(cfg.get("blur_threshold", 80.0))
        min_width = int(cfg.get("min_width", 64))
        min_height = int(cfg.get("min_height", 64))
        extreme_small_dim = int(cfg.get("extremely_small_dim", 32))
        extreme_small_bytes = int(cfg.get("extremely_small_bytes", 128))
        max_aspect_ratio = float(cfg.get("max_aspect_ratio", 4.0))
        noise_threshold = float(cfg.get("noise_threshold", 22.0))
        overexposure_brightness = float(cfg.get("overexposure_brightness", 225.0))
        underexposure_brightness = float(cfg.get("underexposure_brightness", 30.0))
        low_contrast_threshold = float(cfg.get("low_contrast_threshold", 22.0))
        min_dynamic_range = float(cfg.get("min_dynamic_range", 60.0))

        readable = [r for r in records if r.image_exists and r.is_readable and not r.is_corrupted]
        dim_counts = Counter(f"{r.width}x{r.height}" for r in readable if r.width and r.height)
        dom_dim = dim_counts.most_common(1)[0][0] if dim_counts else None
        dom_w, dom_h = (int(x) for x in dom_dim.split("x")) if dom_dim else (None, None)

        issues: List[Dict[str, Any]] = []
        counts = {
            "extremely_small_image": 0,
            "low_resolution_image": 0,
            "blurry_image": 0,
            "overexposed_image": 0,
            "underexposed_image": 0,
            "low_contrast_image": 0,
            "unusual_aspect_ratio": 0,
            "noisy_image": 0,
        }

        for rec in records:
            if not rec.image_exists or not rec.is_readable or rec.is_corrupted:
                continue

            w = int(rec.width or 0)
            h = int(rec.height or 0)
            qm = dict(rec.quality_metrics or {})
            img_path = rec.relative_path or rec.filename

            # 1. Extremely small vs Low resolution
            base_qm_details = {
                "width": w,
                "height": h,
                "blur_score": qm.get("blur_score"),
                "noise_level": qm.get("noise_level"),
                "contrast_std": qm.get("contrast_std"),
                "mean_brightness": qm.get("mean_brightness"),
                "dynamic_range": qm.get("dynamic_range"),
            }
            if w > 0 and h > 0 and (w < extreme_small_dim or h < extreme_small_dim or rec.file_size < extreme_small_bytes):
                counts["extremely_small_image"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "extremely_small_image",
                        "severity": "high",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "image_path": img_path,
                        "field_name": None,
                        "observed_value": f"{w}x{h} ({rec.file_size} bytes)",
                        "matched_record_id": None,
                        "matched_image_path": None,
                        "similarity_score": None,
                        "suggested_action": "remove_row",
                        "explanation": (
                            f"Image '{img_path}' is extremely small ({w}×{h}px, {rec.file_size} bytes), "
                            f"below minimum viable thresholds ({extreme_small_dim}px / {extreme_small_bytes} bytes)."
                        ),
                        "details": {
                            "width": w,
                            "height": h,
                            "file_size": rec.file_size,
                            "threshold_dim": extreme_small_dim,
                            "threshold_bytes": extreme_small_bytes,
                        },
                    }
                )
            elif w > 0 and h > 0 and (w < min_width or h < min_height):
                counts["low_resolution_image"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "low_resolution_image",
                        "severity": "medium",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "image_path": img_path,
                        "field_name": None,
                        "observed_value": f"{w}x{h}",
                        "matched_record_id": None,
                        "matched_image_path": None,
                        "similarity_score": None,
                        "suggested_action": "upscale_image",
                        "explanation": (
                            f"Image '{img_path}' has very low resolution ({w}×{h}px), below configured "
                            f"minimum {min_width}×{min_height}px."
                        ),
                        "details": {
                            **base_qm_details,
                            "min_width": min_width,
                            "min_height": min_height,
                            "target_width": max(min_width, dom_w or min_width),
                            "target_height": max(min_height, dom_h or min_height),
                        },
                    }
                )

            # 2. Unusual aspect ratio
            if w > 0 and h > 0:
                ratio = max(w / h, h / w)
                if ratio > max_aspect_ratio:
                    counts["unusual_aspect_ratio"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "unusual_aspect_ratio",
                            "severity": "low",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "image_path": img_path,
                            "field_name": None,
                            "observed_value": f"{w}x{h} (ratio {ratio:.2f}:1)",
                            "matched_record_id": None,
                            "matched_image_path": None,
                            "similarity_score": None,
                            "suggested_action": "normalize_dimensions",
                            "explanation": (
                                f"Image '{img_path}' has an extreme aspect ratio ({ratio:.2f}:1 for {w}×{h}px), "
                                f"exceeding {max_aspect_ratio:.1f}:1."
                            ),
                            "details": {
                                "width": w,
                                "height": h,
                                "observed_dimensions": f"{w}x{h}",
                                "target_width": dom_w or min(w, max(h, int(round(h * max_aspect_ratio)))),
                                "target_height": dom_h or min(h, max(w, int(round(w * max_aspect_ratio)))),
                                "aspect_ratio": round(ratio, 3),
                                "max_aspect_ratio": max_aspect_ratio,
                            },
                        }
                    )

            # 3. Blur detection (Laplacian variance) - skip flat/solid tiny images already flagged as tiny
            blur_score = qm.get("blur_score")
            dyn_range = float(qm.get("dynamic_range", 255.0))
            if blur_score is not None and float(blur_score) < blur_threshold and w >= 16 and h >= 16:
                counts["blurry_image"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "blurry_image",
                        "severity": "medium" if float(blur_score) >= blur_threshold * 0.35 else "high",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "image_path": img_path,
                        "field_name": None,
                        "observed_value": f"Laplacian variance={blur_score}",
                        "matched_record_id": None,
                        "matched_image_path": None,
                        "similarity_score": None,
                        "suggested_action": "sharpen_image",
                        "explanation": (
                            f"Image '{img_path}' appears blurry or low-detail (Laplacian variance={blur_score:.2f} < "
                            f"threshold {blur_threshold:.1f}, dynamic range={dyn_range:.1f})."
                        ),
                        "details": {
                            **base_qm_details,
                            "blur_threshold": blur_threshold,
                            "dynamic_range": dyn_range,
                        },
                    }
                )

            # 4. Overexposure / Underexposure
            mean_bright = qm.get("mean_brightness")
            over_ratio = float(qm.get("overexposed_ratio", 0.0))
            under_ratio = float(qm.get("underexposed_ratio", 0.0))
            if mean_bright is not None:
                if float(mean_bright) >= overexposure_brightness or over_ratio >= 0.45:
                    counts["overexposed_image"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "overexposed_image",
                            "severity": "medium",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "image_path": img_path,
                            "field_name": None,
                            "observed_value": f"mean_brightness={mean_bright}, clipped_white={over_ratio:.1%}",
                            "matched_record_id": None,
                            "matched_image_path": None,
                            "similarity_score": None,
                            "suggested_action": "adjust_exposure",
                            "explanation": (
                                f"Image '{img_path}' is overexposed (mean luminance={mean_bright:.1f}/255, "
                                f"{over_ratio:.1%} saturated pixels >= 245)."
                            ),
                            "details": {
                                **base_qm_details,
                                "overexposed_ratio": over_ratio,
                                "threshold": overexposure_brightness,
                            },
                        }
                    )
                elif float(mean_bright) <= underexposure_brightness or under_ratio >= 0.55:
                    counts["underexposed_image"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "underexposed_image",
                            "severity": "medium",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "image_path": img_path,
                            "field_name": None,
                            "observed_value": f"mean_brightness={mean_bright}, clipped_dark={under_ratio:.1%}",
                            "matched_record_id": None,
                            "matched_image_path": None,
                            "similarity_score": None,
                            "suggested_action": "adjust_brightness",
                            "explanation": (
                                f"Image '{img_path}' is underexposed/too dark (mean luminance={mean_bright:.1f}/255, "
                                f"{under_ratio:.1%} dark pixels <= 10)."
                            ),
                            "details": {
                                **base_qm_details,
                                "underexposed_ratio": under_ratio,
                                "threshold": underexposure_brightness,
                            },
                        }
                    )

            # 5. Low contrast detection (skip completely flat 0-variance dummy patches caught as blurry)
            contrast_std = qm.get("contrast_std")
            if (
                contrast_std is not None
                and w >= 16
                and h >= 16
                and dyn_range >= 2.0
                and (float(contrast_std) < low_contrast_threshold or dyn_range < min_dynamic_range)
            ):
                counts["low_contrast_image"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "low_contrast_image",
                        "severity": "medium",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "image_path": img_path,
                        "field_name": None,
                        "observed_value": f"contrast_std={contrast_std}, dynamic_range={dyn_range:.1f}",
                        "matched_record_id": None,
                        "matched_image_path": None,
                        "similarity_score": None,
                        "suggested_action": "enhance_contrast",
                        "explanation": (
                            f"Image '{img_path}' has low tonal contrast (std={float(contrast_std):.1f} < "
                            f"{low_contrast_threshold:.1f}, dynamic range={dyn_range:.1f}/255)."
                        ),
                        "details": {
                            **base_qm_details,
                            "dynamic_range": dyn_range,
                            "low_contrast_threshold": low_contrast_threshold,
                        },
                    }
                )

            # 6. Noise estimation
            noise_lvl = qm.get("noise_level")
            if noise_lvl is not None and float(noise_lvl) >= noise_threshold:
                counts["noisy_image"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "noisy_image",
                        "severity": "low",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "image_path": img_path,
                        "field_name": None,
                        "observed_value": f"noise_mad={noise_lvl}",
                        "matched_record_id": None,
                        "matched_image_path": None,
                        "similarity_score": None,
                        "suggested_action": "denoise_image",
                        "explanation": (
                            f"Image '{img_path}' shows elevated high-frequency pixel noise (residual MAD={noise_lvl:.2f} >= "
                            f"threshold {noise_threshold:.1f})."
                        ),
                        "details": {
                            **base_qm_details,
                            "noise_threshold": noise_threshold,
                        },
                    }
                )

        return {
            "agent_name": self.agent_name,
            "status": "completed",
            "issues": issues,
            "summary": {
                "total_issues": len(issues),
                "breakdown": counts,
            },
        }
