"""Agent 4: Image Format, Extension, Color Mode & Dimension Consistency Agent."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

from app.services.image_preprocessing import (
    EXT_TO_PIL_FORMAT,
    SUPPORTED_IMAGE_EXTENSIONS,
    PreprocessedImageRecord,
)

STANDARD_COLOR_MODES = {"RGB", "L", "RGBA"}


class ImageFormatAgent:
    """Detects unsupported formats, wrong extensions, unusual color modes, and format/dimension inconsistencies."""

    agent_name = "Image Format Agent"
    issue_category = "image_format"

    def detect(
        self,
        records: List[PreprocessedImageRecord],
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        cfg = dict(config or {})
        issues: List[Dict[str, Any]] = []
        counts = {
            "unsupported_image_format": 0,
            "incorrect_extension": 0,
            "inconsistent_image_format": 0,
            "unusual_color_mode": 0,
            "inconsistent_dimensions": 0,
        }

        # Flag explicitly unsupported files discovered in bundle
        for rec in records:
            ext = (rec.declared_extension or "").lower()
            if rec.image_exists and not rec.is_readable and not rec.is_corrupted:
                if ext not in SUPPORTED_IMAGE_EXTENSIONS:
                    counts["unsupported_image_format"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "unsupported_image_format",
                            "severity": "high",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "image_path": rec.relative_path or rec.filename,
                            "field_name": None,
                            "observed_value": f".{ext}" if ext else "unknown",
                            "matched_record_id": None,
                            "matched_image_path": None,
                            "similarity_score": None,
                            "suggested_action": "remove_row",
                            "explanation": (
                                f"File '{rec.relative_path or rec.filename}' has unsupported format '.{ext}'. "
                                "Supported image formats: JPG/JPEG, PNG, WebP, BMP, TIFF, GIF."
                            ),
                            "details": {"declared_extension": ext},
                        }
                    )

        readable = [r for r in records if r.image_exists and r.is_readable and not r.is_corrupted]
        if not readable:
            return {
                "agent_name": self.agent_name,
                "status": "completed",
                "issues": issues,
                "summary": {"total_issues": len(issues), "breakdown": counts},
            }

        format_counts = Counter(r.detected_format for r in readable if r.detected_format)
        mode_counts = Counter(r.color_mode for r in readable if r.color_mode)
        dim_counts = Counter(f"{r.width}x{r.height}" for r in readable if r.width and r.height)

        dominant_format, dom_fmt_count = format_counts.most_common(1)[0] if format_counts else (None, 0)
        dominant_mode, dom_mode_count = mode_counts.most_common(1)[0] if mode_counts else (None, 0)
        dominant_dim, dom_dim_count = dim_counts.most_common(1)[0] if dim_counts else (None, 0)

        n_readable = len(readable)
        target_format = str(cfg.get("target_format") or dominant_format or "PNG").upper()
        if target_format == "JPG":
            target_format = "JPEG"
        enforce_dim_consistency = bool(cfg.get("check_dimension_consistency", True))
        has_dominant_format = n_readable >= 3 and (dom_fmt_count / n_readable) >= 0.60
        has_dominant_dim = enforce_dim_consistency and n_readable >= 3 and (dom_dim_count / n_readable) >= 0.60

        for rec in readable:
            img_path = rec.relative_path or rec.filename
            ext = (rec.declared_extension or "").lower()
            actual_fmt = (rec.detected_format or "").upper()

            # 1. Incorrect extension vs actual detected image header/format
            expected_fmt = EXT_TO_PIL_FORMAT.get(ext)
            if expected_fmt and actual_fmt and expected_fmt != actual_fmt:
                counts["incorrect_extension"] += 1
                correct_ext = "jpg" if actual_fmt == "JPEG" else actual_fmt.lower()
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "incorrect_extension",
                        "severity": "medium",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "image_path": img_path,
                        "field_name": None,
                        "observed_value": f".{ext} (actual {actual_fmt})",
                        "matched_record_id": None,
                        "matched_image_path": None,
                        "similarity_score": None,
                        "suggested_action": "convert_format",
                        "explanation": (
                            f"File '{img_path}' declares extension '.{ext}' (expects {expected_fmt}) "
                            f"but actual image content is {actual_fmt}. Safe export can normalize to '.{correct_ext}'."
                        ),
                        "details": {
                            "declared_extension": ext,
                            "expected_format": expected_fmt,
                            "actual_format": actual_fmt,
                            "target_format": actual_fmt,
                            "target_extension": correct_ext,
                        },
                    }
                )

            # 2. Inconsistent format across dataset
            if has_dominant_format and dominant_format and actual_fmt and actual_fmt != dominant_format:
                counts["inconsistent_image_format"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "inconsistent_image_format",
                        "severity": "low",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "image_path": img_path,
                        "field_name": None,
                        "observed_value": actual_fmt,
                        "matched_record_id": None,
                        "matched_image_path": None,
                        "similarity_score": None,
                        "suggested_action": "convert_format",
                        "explanation": (
                            f"Image '{img_path}' is {actual_fmt}, whereas {dom_fmt_count}/{n_readable} "
                            f"({dom_fmt_count / n_readable:.0%}) images in this dataset use {dominant_format}."
                        ),
                        "details": {
                            "actual_format": actual_fmt,
                            "dominant_format": dominant_format,
                            "dominant_ratio": round(dom_fmt_count / n_readable, 3),
                            "target_format": target_format,
                        },
                    }
                )

            # 3. Unusual color mode (e.g., CMYK, 1-bit, Palette P, LA, I, F, or minority RGBA when RGB dominates)
            mode = (rec.color_mode or "").upper()
            is_nonstandard = mode not in STANDARD_COLOR_MODES
            is_minority_alpha = (
                n_readable >= 3
                and dominant_mode == "RGB"
                and (dom_mode_count / n_readable) >= 0.60
                and mode in {"RGBA", "LA", "PA"}
            )
            if mode and (is_nonstandard or is_minority_alpha):
                counts["unusual_color_mode"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "unusual_color_mode",
                        "severity": "medium" if is_nonstandard else "low",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "image_path": img_path,
                        "field_name": None,
                        "observed_value": mode,
                        "matched_record_id": None,
                        "matched_image_path": None,
                        "similarity_score": None,
                        "suggested_action": "convert_color_mode",
                        "explanation": (
                            f"Image '{img_path}' uses color mode '{mode}' (dataset dominant: '{dominant_mode or 'RGB'}'). "
                            "Safe conversion to RGB is recommended for model/pipeline consistency."
                        ),
                        "details": {
                            "color_mode": mode,
                            "dominant_color_mode": dominant_mode or "RGB",
                            "target_color_mode": "RGB",
                        },
                    }
                )

            # 4. Inconsistent dimensions vs dataset dominant resolution
            if has_dominant_dim and dominant_dim and rec.width and rec.height:
                dim_str = f"{rec.width}x{rec.height}"
                if dim_str != dominant_dim:
                    counts["inconsistent_dimensions"] += 1
                    dw, dh = (int(x) for x in dominant_dim.split("x"))
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "inconsistent_dimensions",
                            "severity": "low",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "image_path": img_path,
                            "field_name": None,
                            "observed_value": dim_str,
                            "matched_record_id": None,
                            "matched_image_path": None,
                            "similarity_score": None,
                            "suggested_action": "normalize_dimensions",
                            "explanation": (
                                f"Image '{img_path}' has dimensions {dim_str}, differing from the dataset standard "
                                f"{dominant_dim} ({dom_dim_count}/{n_readable} images)."
                            ),
                            "details": {
                                "observed_dimensions": dim_str,
                                "dominant_dimensions": dominant_dim,
                                "target_width": dw,
                                "target_height": dh,
                                "width": rec.width,
                                "height": rec.height,
                                "aspect_strategy_default": "pad",
                                "dominant_ratio": round(dom_dim_count / n_readable, 3),
                            },
                        }
                    )

        return {
            "agent_name": self.agent_name,
            "status": "completed",
            "issues": issues,
            "summary": {
                "total_issues": len(issues),
                "dominant_format": dominant_format,
                "dominant_color_mode": dominant_mode,
                "dominant_resolution": dominant_dim,
                "breakdown": counts,
            },
        }
