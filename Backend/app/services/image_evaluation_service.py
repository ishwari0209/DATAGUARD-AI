"""Image & Multimodal Before-and-After Data Quality Scoring Service.

Reuses DataGuard AI's canonical formula:
  DQS = 0.30 * Completeness + 0.25 * Uniqueness + 0.25 * Validity + 0.20 * Consistency

Explicitly tracks denominators, skips optional labels when absent, respects applied 'keep_both'
duplicate policy, and marks metrics as N/A (None) when a dimension cannot be evaluated.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from app.agents.quality_scorer import DQS_WEIGHTS, compute_weighted_dqs

IMAGE_SCORING_FORMULA_NOTES = (
    "Data Quality Score (0–100) = 0.30 × Completeness + 0.25 × Uniqueness + "
    "0.25 × Validity + 0.20 × Consistency. "
    "Issues are deduplicated per unique record within each dimension; optional labels are not penalized "
    "when absent, and visually similar pairs explicitly approved under 'Keep Both' policy are excluded from penalties. "
    "Dimensions with zero evaluable items are reported as N/A."
)

IMAGE_METRIC_DEFINITIONS = {
    "completeness": {
        "label": "Completeness",
        "weight": DQS_WEIGHTS["completeness"],
        "definition": (
            "Percentage of expected image records with existing, accessible, and readable image files or fetched URLs and required metadata references."
        ),
    },
    "uniqueness": {
        "label": "Uniqueness",
        "weight": DQS_WEIGHTS["uniqueness"],
        "definition": (
            "Percentage of non-duplicate images/records accounting for SHA-256 exact copies (1.0) "
            "and pHash near-duplicates (0.6 unless Keep Both policy is applied)."
        ),
    },
    "validity": {
        "label": "Validity",
        "weight": DQS_WEIGHTS["validity"],
        "definition": (
            "Percentage of images/URLs meeting HTTP/HTTPS URL validity, content-type integrity, supported image format, "
            "readability, image quality rules (blur, resolution, exposure, noise), and configured label validity rules."
        ),
    },
    "consistency": {
        "label": "Consistency",
        "weight": DQS_WEIGHTS["consistency"],
        "definition": (
            "Percentage of images and metadata following dataset-level format, color mode, dimension, "
            "and label formatting/conflict standards."
        ),
    },
}

_COMPLETENESS_TYPES = {
    "missing_image_file",
    "null_image_reference",
    "broken_image_path",
    "broken_image_url",
    "inaccessible_image_url",
    "corrupted_image",
    "missing_annotation_image",
    "missing_multimodal_image",
    "missing_value",
    "missing_audio_file",
    "null_audio_reference",
    "broken_audio_path",
    "broken_audio_url",
    "inaccessible_audio_url",
    "corrupted_audio",
    "missing_multimodal_audio",
}

_VALIDITY_TYPES = {
    "invalid_image_url",
    "unsafe_image_url",
    "non_image_url_response",
    "unsupported_image_format",
    "incorrect_extension",
    "blurry_image",
    "low_resolution_image",
    "extremely_small_image",
    "overexposed_image",
    "underexposed_image",
    "low_contrast_image",
    "unusual_aspect_ratio",
    "noisy_image",
    "invalid_label",
    "missing_label",
    "empty_label",
    "invalid_value",
    "statistical_anomaly",
    "invalid_audio_url",
    "unsafe_audio_url",
    "non_audio_url_response",
    "invalid_audio_signature",
    "excessive_silence",
    "audio_clipping",
    "abnormal_low_volume",
    "abnormal_high_volume",
    "high_background_noise",
    "distortion_detected",
    "too_short_audio",
    "too_long_audio",
}

_CONSISTENCY_TYPES = {
    "inconsistent_image_format",
    "unusual_color_mode",
    "inconsistent_dimensions",
    "inconsistent_label_format",
    "image_label_conflict",
    "inconsistent_sample_rate",
    "inconsistent_channels",
    "inconsistent_audio_format",
    "extension_format_mismatch",
    "duration_outlier",
    "invalid_metadata_duration",
    "audio_label_conflict",
}

_DUP_PENALTY = {
    "exact_image_duplicate": 1.0,
    "exact_audio_duplicate": 1.0,
    "exact_duplicate": 1.0,
    "key_based_duplicate": 0.8,
    "composite_key_duplicate": 0.7,
    "near_image_duplicate": 0.6,
    "near_audio_duplicate": 0.6,
    "normalized_duplicate": 0.6,
    "semantic_duplicate": 0.25,
}


def _record_key(issue: Dict[str, Any]) -> Tuple[str, str]:
    rn = issue.get("row_number")
    if rn is not None:
        return ("row", str(rn))
    return ("id", str(issue.get("record_id") or "dataset"))


def compute_image_quality_scores(
    total_records: int,
    readable_images: int,
    issues: List[Dict[str, Any]],
    *,
    dataset_mode: str = "image",
    stage: str = "before_correction",
    dataset_version: str = "original",
    policy_kept_pairs: Optional[Iterable[Tuple[str, str]]] = None,
    evaluated_at: Optional[str] = None,
    export_id: Optional[int] = None,
    export_filename: Optional[str] = None,
    removed_count: int = 0,
    replaced_count: int = 0,
) -> Dict[str, Any]:
    """Compute canonical 0-100 DQS and 4 image/multimodal dimensions with explicit denominators and N/A support."""
    ts = evaluated_at or datetime.now(timezone.utc).isoformat()
    n_records = max(0, int(total_records or 0))
    n_readable = max(0, int(readable_images or 0))
    kept_pairs: Set[Tuple[str, str]] = set(policy_kept_pairs or ())

    if n_records == 0:
        return {
            "overall_score": None,
            "completeness_score": None,
            "uniqueness_score": None,
            "validity_score": None,
            "consistency_score": None,
            "is_na": True,
            "na_reason": "Dataset contains 0 expected records; quality metrics cannot be evaluated.",
            "total_records": 0,
            "readable_images": 0,
            "total_issues": len(issues),
            "removed_count": removed_count,
            "replaced_count": replaced_count,
            "stage": stage,
            "dataset_version": dataset_version,
            "export_id": export_id,
            "export_filename": export_filename,
            "evaluated_at": ts,
            "formula": "DQS = 0.30 * Completeness + 0.25 * Uniqueness + 0.25 * Validity + 0.20 * Consistency",
            "formula_notes": IMAGE_SCORING_FORMULA_NOTES,
            "metric_definitions": IMAGE_METRIC_DEFINITIONS,
            "denominators": {
                "completeness": 0,
                "uniqueness": 0,
                "validity": 0,
                "consistency": 0,
            },
            "breakdown": {
                "incomplete_records": 0,
                "duplicate_penalty_units": 0.0,
                "invalid_records": 0,
                "inconsistent_records": 0,
                "policy_kept_duplicates": 0,
            },
        }

    incomplete_keys: Set[Tuple[str, str]] = set()
    invalid_keys: Set[Tuple[str, str]] = set()
    inconsistent_keys: Set[Tuple[str, str]] = set()
    dup_penalty_by_key: Dict[Tuple[str, str], float] = {}
    policy_kept_count = 0

    for iss in issues:
        cat = str(iss.get("issue_category") or "")
        itype = str(iss.get("issue_type") or "")
        rkey = _record_key(iss)

        if itype in _COMPLETENESS_TYPES:
            incomplete_keys.add(rkey)
        elif itype in _VALIDITY_TYPES:
            invalid_keys.add(rkey)
        elif cat == "missing_image":
            incomplete_keys.add(rkey)
        elif cat in {"duplicate_image", "duplicate_audio"} or itype in _DUP_PENALTY:
            if itype in {"near_image_duplicate", "normalized_duplicate", "semantic_duplicate"} and kept_pairs:
                p_a = str(iss.get("image_path") or iss.get("observed_value") or "").strip()
                p_b = str(iss.get("matched_image_path") or (iss.get("details") or {}).get("matched_text") or "").strip()
                sig = tuple(sorted((p_a, p_b)))
                if sig in kept_pairs:
                    policy_kept_count += 1
                    continue
            w = _DUP_PENALTY.get(itype, 0.5)
            if w > dup_penalty_by_key.get(rkey, 0.0):
                dup_penalty_by_key[rkey] = w
        elif itype in _CONSISTENCY_TYPES:
            inconsistent_keys.add(rkey)
        elif cat == "image_quality":
            invalid_keys.add(rkey)
        elif cat in {"image_format", "image_label"}:
            inconsistent_keys.add(rkey)

    comp_denom = n_records
    val_denom = n_records
    # Uniqueness and Consistency over image attributes require at least 1 readable image unless multimodal metadata exists
    uniq_denom = n_readable if dataset_mode == "image" else n_records
    cons_denom = n_readable if dataset_mode == "image" else n_records

    comp_issues = min(comp_denom, len(incomplete_keys))
    completeness = round(max(0.0, min(100.0, 100.0 * (1.0 - (comp_issues / comp_denom)))), 1)

    val_issues = min(val_denom, len(invalid_keys))
    validity = round(max(0.0, min(100.0, 100.0 * (1.0 - (val_issues / val_denom)))), 1)

    if uniq_denom > 0:
        dup_sum = min(float(uniq_denom), sum(dup_penalty_by_key.values()))
        uniqueness: Optional[float] = round(max(0.0, min(100.0, 100.0 * (1.0 - (dup_sum / uniq_denom)))), 1)
    else:
        dup_sum = 0.0
        uniqueness = None

    if cons_denom > 0:
        cons_issues = min(cons_denom, len(inconsistent_keys))
        consistency: Optional[float] = round(max(0.0, min(100.0, 100.0 * (1.0 - (cons_issues / cons_denom)))), 1)
    else:
        cons_issues = 0
        consistency = None

    if uniqueness is None or consistency is None:
        overall: Optional[float] = None
        is_na = True
        na_reason = (
            "Zero readable images are available; Uniqueness and Consistency cannot be evaluated and are marked N/A."
        )
    else:
        overall = compute_weighted_dqs(completeness, uniqueness, validity, consistency)
        is_na = False
        na_reason = None

    return {
        "overall_score": overall,
        "completeness_score": completeness,
        "uniqueness_score": uniqueness,
        "validity_score": validity,
        "consistency_score": consistency,
        "is_na": is_na,
        "na_reason": na_reason,
        "total_records": n_records,
        "readable_images": n_readable,
        "total_issues": max(0, len(issues) - policy_kept_count),
        "removed_count": removed_count,
        "replaced_count": replaced_count,
        "stage": stage,
        "dataset_version": dataset_version,
        "export_id": export_id,
        "export_filename": export_filename,
        "evaluated_at": ts,
        "formula": "DQS = 0.30 * Completeness + 0.25 * Uniqueness + 0.25 * Validity + 0.20 * Consistency",
        "formula_notes": IMAGE_SCORING_FORMULA_NOTES,
        "metric_definitions": IMAGE_METRIC_DEFINITIONS,
        "denominators": {
            "completeness": comp_denom,
            "uniqueness": uniq_denom,
            "validity": val_denom,
            "consistency": cons_denom,
        },
        "breakdown": {
            "incomplete_records": comp_issues,
            "duplicate_penalty_units": round(dup_sum, 2),
            "invalid_records": val_issues,
            "inconsistent_records": cons_issues,
            "policy_kept_duplicates": policy_kept_count,
        },
    }


def build_image_quality_comparison(
    before_eval: Dict[str, Any],
    after_eval: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Build explicit Before vs After comparison deltas without fabricating improvements."""
    if not before_eval or not after_eval:
        return None

    dims = []
    for key, field_name in (
        ("completeness", "completeness_score"),
        ("uniqueness", "uniqueness_score"),
        ("validity", "validity_score"),
        ("consistency", "consistency_score"),
    ):
        raw_b = before_eval.get(field_name)
        raw_a = after_eval.get(field_name)
        b_val = None if raw_b is None else round(float(raw_b), 1)
        a_val = None if raw_a is None else round(float(raw_a), 1)
        delta = round(a_val - b_val, 1) if (b_val is not None and a_val is not None) else None
        dims.append(
            {
                "key": key,
                "label": IMAGE_METRIC_DEFINITIONS[key]["label"],
                "weight_pct": int(round(IMAGE_METRIC_DEFINITIONS[key]["weight"] * 100)),
                "before": b_val,
                "after": a_val,
                "delta": delta,
                "before_denominator": (before_eval.get("denominators") or {}).get(key),
                "after_denominator": (after_eval.get("denominators") or {}).get(key),
                "definition": IMAGE_METRIC_DEFINITIONS[key]["definition"],
            }
        )

    b_ov_raw = before_eval.get("overall_score")
    a_ov_raw = after_eval.get("overall_score")
    b_overall = None if b_ov_raw is None else round(float(b_ov_raw), 1)
    a_overall = None if a_ov_raw is None else round(float(a_ov_raw), 1)
    overall_delta = round(a_overall - b_overall, 1) if (b_overall is not None and a_overall is not None) else None
    if overall_delta is None:
        outcome = "na"
    elif overall_delta > 0:
        outcome = "improved"
    elif overall_delta < 0:
        outcome = "declined"
    else:
        outcome = "unchanged"

    issues_before = int(before_eval.get("total_issues", 0))
    issues_after = int(after_eval.get("total_issues", 0))
    return {
        "overall_before": b_overall,
        "overall_after": a_overall,
        "overall_delta": overall_delta,
        "outcome": outcome,
        "records_before": int(before_eval.get("total_records", 0)),
        "records_after": int(after_eval.get("total_records", 0)),
        "readable_before": int(before_eval.get("readable_images", 0)),
        "readable_after": int(after_eval.get("readable_images", 0)),
        "issues_before": issues_before,
        "issues_after": issues_after,
        "issues_resolved": issues_before - issues_after,
        "remaining_issues": issues_after,
        "removed_count": int(after_eval.get("removed_count", 0)),
        "replaced_count": int(after_eval.get("replaced_count", 0)),
        "dimensions": dims,
        "export_id": after_eval.get("export_id"),
        "export_filename": after_eval.get("export_filename"),
        "evaluated_at": after_eval.get("evaluated_at"),
    }
