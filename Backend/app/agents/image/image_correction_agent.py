"""Agent 6: Image & Multimodal Correction Agent — generates explainable correction suggestions."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.services.image_preprocessing import PreprocessedImageRecord


class ImageCorrectionAgent:
    """Synthesizes evidence-backed correction proposals from specialized Image & Multimodal detection agents."""

    agent_name = "Image Correction Agent"

    def generate_suggestions(
        self,
        issues: List[Dict[str, Any]],
        records: List[PreprocessedImageRecord],
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        suggestions: List[Dict[str, Any]] = []
        by_category: Dict[str, int] = {}
        safe_bulk_count = 0
        manual_review_count = 0

        rec_by_id = {r.record_id: r for r in records}

        for idx, issue in enumerate(issues):
            sugg = self._build_suggestion(
                issue=issue,
                issue_index=idx,
                record=rec_by_id.get(str(issue.get("record_id", ""))),
            )
            if sugg is None:
                continue
            suggestions.append(sugg)
            cat = sugg["issue_category"]
            by_category[cat] = by_category.get(cat, 0) + 1
            if sugg["requires_manual_review"]:
                manual_review_count += 1
            else:
                safe_bulk_count += 1

        return {
            "agent_name": self.agent_name,
            "status": "completed",
            "suggestions": suggestions,
            "summary": {
                "total_suggestions": len(suggestions),
                "safe_bulk_eligible": safe_bulk_count,
                "manual_review_required": manual_review_count,
                "by_category": by_category,
            },
        }

    def _build_suggestion(
        self,
        issue: Dict[str, Any],
        issue_index: int,
        record: Optional[PreprocessedImageRecord] = None,
    ) -> Optional[Dict[str, Any]]:
        cat = str(issue.get("issue_category", ""))
        itype = str(issue.get("issue_type", ""))
        severity = str(issue.get("severity", "medium"))
        rec_id = str(issue.get("record_id", "img_0"))
        row_num = issue.get("row_number")
        img_path = issue.get("image_path")
        field_name = issue.get("field_name")
        observed = issue.get("observed_value")
        matched_id = issue.get("matched_record_id")
        matched_img = issue.get("matched_image_path")
        sim_score = issue.get("similarity_score")
        details = dict(issue.get("details") or {})
        explanation = str(issue.get("explanation", ""))
        is_url_record = bool(
            details.get("is_url_record")
            or (record is not None and (record.source_url is not None or record.fetch_status))
        )
        if is_url_record and record is not None:
            details.setdefault("is_url_record", True)
            if record.source_url is not None:
                details.setdefault("source_url", record.source_url)
            if record.fetch_status is not None:
                details.setdefault("fetch_status", record.fetch_status)

        recommended_action = str(issue.get("suggested_action") or "manual_review")
        suggested_value: Optional[str] = None
        available_methods: List[Dict[str, str]] = []
        confidence = 0.72
        requires_manual_review = True
        expected_impact = "Improves dataset integrity without altering original uploaded files."
        available_actions: List[Dict[str, str]] = [
            {"key": "remove_row", "label": "Remove Row"},
            {"key": "reject", "label": "Reject (Keep Original)"},
        ]

        if cat == "missing_image":
            if is_url_record:
                recommended_action = "edit_url"
                confidence = 0.85
                requires_manual_review = True
                expected_impact = (
                    "Replaces or corrects the image URL in cleaned metadata, or removes the failed URL record cleanly."
                )
                available_actions = [
                    {"key": "edit_url", "label": "Edit URL"},
                    {"key": "replace_url", "label": "Replace URL"},
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "reject", "label": "Reject (Keep Original)"},
                ]
            else:
                recommended_action = "replace_image"
                confidence = 0.85
                requires_manual_review = True
                expected_impact = "Restores image completeness if replaced, or removes broken record from cleaned export."
                available_actions = [
                    {"key": "replace_image", "label": "Replace Image"},
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "reject", "label": "Reject (Keep Original)"},
                ]

        elif cat == "duplicate_image":
            if itype == "exact_image_duplicate":
                recommended_action = "keep_original_delete_copy"
                confidence = 0.97
                requires_manual_review = False
                expected_impact = "Eliminates byte-identical duplicate image from cleaned export while keeping original."
                available_actions = [
                    {"key": "keep_original_delete_copy", "label": "Keep Original & Remove Copy"},
                    {"key": "keep_both", "label": "Keep Both"},
                    {"key": "delete_both", "label": "Remove Both"},
                ]
            else:  # near_image_duplicate
                recommended_action = "manual_review"
                confidence = round(min(float(sim_score or 0.85), 0.84), 3)
                requires_manual_review = True
                expected_impact = "Requires manual review before resolving near-duplicate pHash pair; never auto-deleted."
                available_actions = [
                    {"key": "keep_both", "label": "Keep Both"},
                    {"key": "keep_original_delete_copy", "label": "Keep Original & Remove Copy"},
                    {"key": "delete_both", "label": "Remove Both"},
                ]

        elif cat == "image_quality":
            alt_replace_actions = (
                [
                    {"key": "replace_url", "label": "Optional: Replace URL"},
                    {"key": "edit_url", "label": "Optional: Edit URL"},
                ]
                if is_url_record
                else [{"key": "replace_image", "label": "Optional: Replace Image"}]
            )

            if itype == "extremely_small_image":
                recommended_action = "remove_row"
                confidence = 0.82
                requires_manual_review = True
                expected_impact = (
                    "Removes non-viable tiny image, or allows optional replacement / lossy upscaling after review."
                )
                available_actions = [
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "upscale_image", "label": "Upscale (Lossy Review)"},
                    *alt_replace_actions,
                    {"key": "reject", "label": "Reject (Keep Original)"},
                ]
            elif itype == "low_resolution_image":
                tw = details.get("target_width") or details.get("min_width")
                th = details.get("target_height") or details.get("min_height")
                recommended_action = "upscale_image"
                suggested_value = (
                    f"{tw}x{th} (LANCZOS)" if tw and th else "LANCZOS Aspect-Preserving Upscale"
                )
                confidence = 0.68
                requires_manual_review = True
                expected_impact = (
                    "Upscales dimensions via aspect-preserving LANCZOS interpolation; fine details absent at capture cannot be recovered."
                )
                available_methods = [
                    {"key": "LANCZOS Aspect-Preserving Upscale", "label": "LANCZOS Sharp Upscale (Recommended)"},
                    {"key": "BICUBIC Smooth Upscale", "label": "BICUBIC Smooth Upscale"},
                ]
                available_actions = [
                    {"key": "upscale_image", "label": f"Upscale ({tw}x{th})" if tw and th else "Upscale Image"},
                    *alt_replace_actions,
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "reject", "label": "Reject (Keep Original)"},
                ]
            elif itype == "blurry_image":
                recommended_action = "sharpen_image"
                suggested_value = "Controlled UnsharpMask (Balanced)"
                confidence = 0.66
                requires_manual_review = True
                expected_impact = (
                    "Applies controlled unsharp masking to sharpen existing image edges; heavy motion or out-of-focus blur cannot restore lost capture details."
                )
                available_methods = [
                    {"key": "Controlled UnsharpMask (Balanced)", "label": "Controlled UnsharpMask (Recommended)"},
                    {"key": "Gentle UnsharpMask", "label": "Gentle UnsharpMask"},
                    {"key": "Edge Detail Enhancement", "label": "Edge Detail Enhancement"},
                ]
                available_actions = [
                    {"key": "sharpen_image", "label": "Sharpen Image"},
                    {"key": "enhance_contrast", "label": "Boost Edge Contrast"},
                    *alt_replace_actions,
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "reject", "label": "Reject (Keep Original)"},
                ]
            elif itype == "noisy_image":
                recommended_action = "denoise_image"
                suggested_value = "Edge-Preserving Denoise"
                confidence = 0.72
                requires_manual_review = True
                expected_impact = (
                    "Applies edge-preserving denoising to reduce high-frequency noise; mild softening of fine textures may occur."
                )
                available_methods = [
                    {"key": "Edge-Preserving Denoise", "label": "Edge-Preserving Denoise (Recommended)"},
                    {"key": "Mild Median Smooth", "label": "Mild 3x3 Median Blend"},
                ]
                available_actions = [
                    {"key": "denoise_image", "label": "Denoise Image"},
                    *alt_replace_actions,
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "reject", "label": "Reject (Keep Original)"},
                ]
            elif itype == "underexposed_image":
                recommended_action = "adjust_brightness"
                suggested_value = "Luminance Gamma Lift"
                confidence = 0.74
                requires_manual_review = True
                expected_impact = (
                    "Brightens dark image via adaptive luminance gamma; deeply crushed shadows may still lack recoverable detail."
                )
                available_methods = [
                    {"key": "Luminance Gamma Lift", "label": "Luminance Gamma Lift (Recommended)"},
                    {"key": "Luminance Gamma + Contrast Lift", "label": "Brightness + Contrast Lift"},
                ]
                available_actions = [
                    {"key": "adjust_brightness", "label": "Adjust Brightness"},
                    {"key": "enhance_contrast", "label": "Enhance Contrast"},
                    *alt_replace_actions,
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "reject", "label": "Reject (Keep Original)"},
                ]
            elif itype == "overexposed_image":
                recommended_action = "adjust_exposure"
                suggested_value = "Exposure Gamma Recovery"
                confidence = 0.68
                requires_manual_review = True
                expected_impact = (
                    "Balances overexposed midtones via adaptive gamma; saturated white clipped regions cannot recover lost texture."
                )
                available_methods = [
                    {"key": "Exposure Gamma Recovery", "label": "Exposure Gamma Recovery (Recommended)"},
                ]
                available_actions = [
                    {"key": "adjust_exposure", "label": "Adjust Exposure"},
                    {"key": "enhance_contrast", "label": "Enhance Contrast"},
                    *alt_replace_actions,
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "reject", "label": "Reject (Keep Original)"},
                ]
            elif itype == "low_contrast_image":
                recommended_action = "enhance_contrast"
                suggested_value = "Tone-Preserving Autocontrast"
                confidence = 0.75
                requires_manual_review = True
                expected_impact = (
                    "Improves tonal contrast cleanly via tone-preserving autocontrast without hard clipping."
                )
                available_methods = [
                    {"key": "Tone-Preserving Autocontrast", "label": "Tone-Preserving Autocontrast (Recommended)"},
                    {"key": "Mild Contrast Boost (1.25x)", "label": "Mild Contrast Boost (1.25x)"},
                ]
                available_actions = [
                    {"key": "enhance_contrast", "label": "Enhance Contrast"},
                    {"key": "adjust_brightness", "label": "Adjust Brightness"},
                    *alt_replace_actions,
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "reject", "label": "Reject (Keep Original)"},
                ]
            elif itype == "unusual_aspect_ratio":
                dw = details.get("target_width")
                dh = details.get("target_height")
                dim_label = f"{dw}x{dh}" if dw and dh else "standard"
                recommended_action = "normalize_dimensions"
                suggested_value = dim_label
                confidence = 0.74
                requires_manual_review = True
                expected_impact = (
                    f"Normalizes extreme aspect ratio to {dim_label} using aspect-preserving padding or crop without stretching."
                )
                available_actions = [
                    {"key": "normalize_dimensions", "label": f"Pad to {dim_label}"},
                    {"key": "normalize_dimensions_crop", "label": f"Crop to {dim_label}"},
                    *alt_replace_actions,
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "reject", "label": "Reject (Keep Original)"},
                ]
            else:
                recommended_action = "replace_url" if is_url_record else "replace_image"
                confidence = 0.70
                requires_manual_review = True
                expected_impact = "Allows replacing or filtering low-quality image in cleaned export."
                available_actions = [
                    *alt_replace_actions,
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "reject", "label": "Reject (Keep Original)"},
                ]

        elif cat == "image_format":
            if itype == "unsupported_image_format":
                recommended_action = "remove_row"
                confidence = 0.86
                requires_manual_review = True
                expected_impact = "Removes unsupported file from cleaned image dataset."
                available_actions = (
                    [
                        {"key": "edit_url", "label": "Edit URL"},
                        {"key": "replace_url", "label": "Replace URL"},
                        {"key": "remove_row", "label": "Remove Row"},
                        {"key": "reject", "label": "Reject (Keep Original)"},
                    ]
                    if is_url_record
                    else [
                        {"key": "replace_image", "label": "Replace Image"},
                        {"key": "remove_row", "label": "Remove Row"},
                        {"key": "reject", "label": "Reject (Keep Original)"},
                    ]
                )
            elif itype in {"incorrect_extension", "inconsistent_image_format"}:
                target_fmt = str(details.get("target_format") or details.get("actual_format") or "PNG")
                recommended_action = "convert_format"
                suggested_value = target_fmt
                confidence = 0.92 if itype == "incorrect_extension" else 0.86
                requires_manual_review = itype != "incorrect_extension"
                expected_impact = f"Safely converts cleaned copy to {target_fmt} without modifying original file."
                available_actions = [
                    {"key": "convert_format", "label": f"Convert to {target_fmt}"},
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "reject", "label": "Reject (Keep Original)"},
                ]
            elif itype == "unusual_color_mode":
                target_mode = str(details.get("target_color_mode") or "RGB")
                recommended_action = "convert_color_mode"
                suggested_value = target_mode
                confidence = 0.90
                requires_manual_review = False
                expected_impact = f"Converts cleaned copy color mode to {target_mode} for model uniformity."
                available_actions = [
                    {"key": "convert_color_mode", "label": f"Convert to {target_mode}"},
                    {"key": "reject", "label": "Reject (Keep Original)"},
                ]
            else:  # inconsistent_dimensions
                dw = details.get("target_width")
                dh = details.get("target_height")
                dim_label = f"{dw}x{dh}" if dw and dh else "standard"
                recommended_action = "normalize_dimensions"
                suggested_value = dim_label
                confidence = 0.80
                requires_manual_review = True
                expected_impact = (
                    f"Resizes cleaned copy to dataset standard {dim_label} while preserving aspect ratio (padding or crop, never stretching) and keeping original intact."
                )
                available_actions = [
                    {"key": "normalize_dimensions", "label": f"Resize to {dim_label} (Pad)"},
                    {"key": "normalize_dimensions_crop", "label": f"Resize to {dim_label} (Center Crop)"},
                    {"key": "replace_image", "label": "Replace Image"},
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "reject", "label": "Reject (Keep Original)"},
                ]

        elif cat == "image_label":
            if itype == "image_label_conflict":
                recommended_action = "manual_review"
                confidence = 0.65
                requires_manual_review = True
                expected_impact = "Resolves conflicting labels on identical images only after human review."
                available_actions = [
                    {"key": "edit_label", "label": "Edit / Standardize Label"},
                    {"key": "keep_both", "label": "Keep Both Labels"},
                    {"key": "remove_row", "label": "Remove Duplicate Row"},
                ]
            elif itype == "inconsistent_label_format":
                canonical = details.get("canonical_label")
                recommended_action = "normalize_label"
                suggested_value = str(canonical) if canonical is not None else None
                confidence = 0.91
                requires_manual_review = False
                expected_impact = f"Standardizes label casing/whitespace to '{canonical}'."
                available_actions = [
                    {"key": "normalize_label", "label": "Normalize Label"},
                    {"key": "edit_label", "label": "Edit Label"},
                    {"key": "reject", "label": "Reject (Keep Original)"},
                ]
            else:
                recommended_action = "edit_label"
                confidence = 0.72
                requires_manual_review = True
                expected_impact = "Supplies a valid annotation label or removes unlabeled record."
                available_actions = [
                    {"key": "edit_label", "label": "Edit Label"},
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "reject", "label": "Reject (Keep Original)"},
                ]

        elif cat == "text_metadata":
            if itype == "exact_duplicate":
                recommended_action = "keep_original_delete_copy"
                confidence = 0.94
                requires_manual_review = False
                expected_impact = "Removes duplicate multimodal text record while keeping original."
            else:
                recommended_action = "keep_both"
                confidence = 0.74
                requires_manual_review = True
                expected_impact = "Preserves semantically/normalized matching text unless reviewer removes copy."
            available_actions = [
                {"key": "keep_both", "label": "Keep Both"},
                {"key": "keep_original_delete_copy", "label": "Keep Original & Remove Copy"},
                {"key": "reject", "label": "Reject"},
            ]

        elif cat == "tabular_metadata":
            suggested_value = issue.get("suggested_correction")
            conflicting_cols = list(details.get("conflicting_columns") or [])
            distinct_id_cols = list(details.get("distinct_identifier_columns") or [])
            upstream_action = str(issue.get("suggested_action") or "").strip()
            has_conflict_or_distinct = bool(conflicting_cols or distinct_id_cols or upstream_action == "manual_review")

            if itype in {"missing_value", "invalid_value"} and suggested_value is not None:
                recommended_action = "edit_metadata"
                confidence = 0.80
                requires_manual_review = True
                expected_impact = "Updates structured metadata cell value in cleaned export."
                available_actions = [
                    {"key": "edit_metadata", "label": "Apply / Edit Value"},
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "reject", "label": "Reject"},
                ]
            elif itype == "potential_key_conflict" or (
                itype in {"key_based_duplicate", "composite_key_duplicate"} and has_conflict_or_distinct
            ):
                recommended_action = "manual_review"
                confidence = 0.65
                requires_manual_review = True
                expected_impact = "Flags potential key conflict for human review without automatic deletion."
                available_actions = [
                    {"key": "dismiss_issue", "label": "Mark as False Positive / Dismiss Issue"},
                    {"key": "keep_both", "label": "Keep Both"},
                    {"key": "manual_review", "label": "Review Manually"},
                ]
            elif itype in {"exact_duplicate", "key_based_duplicate", "composite_key_duplicate"}:
                recommended_action = "keep_original_delete_copy"
                confidence = 0.88 if itype == "exact_duplicate" else 0.75
                requires_manual_review = itype != "exact_duplicate"
                expected_impact = "Removes redundant structured record from cleaned multimodal export."
                available_actions = [
                    {"key": "keep_original_delete_copy", "label": "Keep Original & Remove Copy"},
                    {"key": "keep_both", "label": "Keep Both"},
                    {"key": "dismiss_issue", "label": "Mark as False Positive / Dismiss Issue"},
                ]
            else:
                recommended_action = "manual_review"
                confidence = 0.65
                requires_manual_review = True
                expected_impact = "Flags structured metadata outlier or conflict for human review."
                available_actions = [
                    {"key": "edit_metadata", "label": "Edit Metadata Value"},
                    {"key": "remove_row", "label": "Remove Row"},
                    {"key": "reject", "label": "Reject"},
                ]

        evidence = {
            "detection_method": issue.get("agent_name", "Image Quality Agent"),
            "rule_applied": f"{cat}:{itype}",
            "reference_values": details,
            "duplicate_group": (
                {
                    "group_id": details.get("group_id"),
                    "duplicate_type": details.get("duplicate_type"),
                    "duplicate_method": details.get("duplicate_method"),
                    "similarity_score": details.get("similarity_score", sim_score),
                    "hamming_distance": details.get("hamming_distance"),
                    "image_paths": details.get("image_paths"),
                    "hashes": details.get("hashes"),
                }
                if (cat == "duplicate_image" or itype == "image_label_conflict")
                else None
            ),
            "calculation": (
                f"similarity={sim_score:.2%}" if sim_score is not None else details.get("observed_dimensions") or observed
            ),
            "explanation": explanation,
            "confidence": confidence,
            "requires_manual_review": requires_manual_review,
            "explanation_source": "Python Rules",
            "available_actions": available_actions,
            "available_methods": available_methods,
            "expected_impact": expected_impact,
        }

        return {
            "issue_index": issue_index,
            "agent_name": self.agent_name,
            "issue_category": cat,
            "issue_type": itype,
            "severity": severity,
            "record_id": rec_id,
            "row_number": row_num,
            "image_path": img_path,
            "field_name": field_name,
            "original_value": None if observed is None else str(observed),
            "suggested_value": suggested_value,
            "matched_record_id": matched_id,
            "matched_image_path": matched_img,
            "recommended_action": recommended_action,
            "reasoning": explanation,
            "evidence": evidence,
            "expected_impact": expected_impact,
            "confidence": confidence,
            "requires_manual_review": requires_manual_review,
        }
