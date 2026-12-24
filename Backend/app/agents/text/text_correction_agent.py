"""Agent 6: Text Correction Agent — generates explainable, human-reviewed correction proposals."""

from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Optional

import ftfy

from app.schemas.analysis import CorrectionEvidence
from app.services.text_preprocessing import PreprocessedTextRecord

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s+[^<>]{0,160})?\s*/?>")
_UNUSUAL_SYMBOL_RUN_RE = re.compile(r"[~`@#$%^&*_+=\[\]{}|\\<>¤§¦¬]{3,}")


def _to_sentence_case(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return text
    lowered = stripped.lower()
    chars = list(lowered)
    capitalize_next = True
    for i, ch in enumerate(chars):
        if capitalize_next and ch.isalpha():
            chars[i] = ch.upper()
            capitalize_next = False
        elif ch in ".!?":
            capitalize_next = True
    return "".join(chars)


def _deduplicate_sentences(text: str) -> str:
    parts = _SENTENCE_SPLIT_RE.split(text)
    seen: set[str] = set()
    kept: List[str] = []
    for part in parts:
        key = part.strip()
        if not key:
            continue
        if len(key) >= 20 and key in seen:
            continue
        seen.add(key)
        kept.append(key)
    return " ".join(kept) if kept else text


class TextCorrectionAgent:
    """Generates evidence-backed correction proposals for all 5 Text detection categories.

    Safety invariants:
    - Never modifies original dataset files.
    - Semantic duplicates and ambiguous issues ALWAYS have requires_manual_review=True
      and are never eligible for bulk approval or automatic deletion.
    """

    agent_name = "Text Correction Agent"

    def generate_suggestions(
        self,
        issues: List[Dict[str, Any]],
        records: List[PreprocessedTextRecord],
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        suggestions: List[Dict[str, Any]] = []
        by_category: Dict[str, int] = {}
        safe_bulk_count = 0
        manual_review_count = 0

        for idx, issue in enumerate(issues):
            proposal = self._build_suggestion_from_issue(issue=issue, issue_index=idx)
            if proposal is None:
                continue
            suggestions.append(proposal)
            cat = proposal["issue_category"]
            by_category[cat] = by_category.get(cat, 0) + 1
            if proposal["requires_manual_review"]:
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

    def _build_suggestion_from_issue(
        self,
        issue: Dict[str, Any],
        issue_index: int,
    ) -> Optional[Dict[str, Any]]:
        cat = str(issue.get("issue_category", ""))
        itype = str(issue.get("issue_type", ""))
        severity = str(issue.get("severity", "medium"))
        rec_id = str(issue.get("record_id", "row_0"))
        row_num = issue.get("row_number")
        field_name = issue.get("field_name")
        orig = issue.get("original_text")
        matched_id = issue.get("matched_record_id")
        matched_text = issue.get("matched_text")
        sim_score = issue.get("similarity_score")
        upstream_corr = issue.get("suggested_correction")
        details = dict(issue.get("details") or {})
        explanation = str(issue.get("explanation", ""))

        suggested_text: Optional[str] = upstream_corr
        recommended_action = "manual_review"
        confidence = 0.65
        requires_manual_review = True
        rule_applied = f"{cat}:{itype}"
        reasoning = explanation

        # 1. Missing Text
        if cat == "missing_text":
            if itype in ("empty_string", "empty_document"):
                suggested_text = None
                recommended_action = "delete_row"
                confidence = 0.90
                requires_manual_review = True
                reasoning = (
                    f"Empty text detected in '{field_name}'. Recommended action: Delete Entire Row "
                    "(or click Edit to supply valid text instead)."
                )
            elif itype == "whitespace_only":
                suggested_text = None
                recommended_action = "delete_row"
                confidence = 0.88
                requires_manual_review = True
                reasoning = (
                    f"Record contains only whitespace characters ({details.get('char_count', 0)} chars). "
                    "Recommended action: Delete Entire Row (or click Edit to supply valid text instead)."
                )
            elif itype == "null_placeholder":
                suggested_text = None
                recommended_action = "fill_missing_text"
                confidence = 0.78
                requires_manual_review = True
                reasoning = (
                    f"Null-like placeholder '{(orig or '').strip()}' detected. Choose Fill Missing Text "
                    "(with custom replacement) or Delete Row."
                )
            else:
                suggested_text = None
                recommended_action = "fill_missing_text"
                confidence = 0.65
                requires_manual_review = True
                reasoning = (
                    f"{explanation} Choose Fill Missing Text (enter custom text before approving), "
                    "Delete Row, or Reject."
                )

        # 2. Duplicate Text (Exact vs Normalized vs Semantic strictly separated)
        elif cat == "duplicate_text":
            dup_method = details.get("duplicate_method", "")
            if itype == "exact_duplicate" and dup_method == "intra_record_sentence":
                suggested_text = _deduplicate_sentences(orig or "")
                recommended_action = "deduplicate_repeated_sentence"
                confidence = 0.80
                requires_manual_review = True
                reasoning = (
                    "Removed duplicate identical sentence within the same record while preserving first occurrence."
                )
            elif itype == "exact_duplicate":
                suggested_text = None
                recommended_action = "keep_original_delete_copy"
                confidence = 0.96
                requires_manual_review = False
                reasoning = (
                    f"Exact character-for-character duplicate of record '{matched_id}' (row {details.get('anchor_row_number')}). "
                    "Default recommendation: Keep Original & Delete Copy (or choose Keep Both / Delete Both)."
                )
            elif itype == "normalized_duplicate":
                suggested_text = None
                recommended_action = "manual_review_duplicate"
                confidence = 0.78
                requires_manual_review = True
                reasoning = (
                    f"Matches anchor record '{matched_id}' (row {details.get('anchor_row_number')}) after temporary "
                    "whitespace/casing normalization. Manual review required: choose Keep Original & Delete Copy, "
                    "Keep Both, or Delete Both."
                )
            elif itype == "semantic_duplicate":
                suggested_text = None
                recommended_action = "manual_review_semantic_duplicate"
                confidence = round(min(float(sim_score or 0.82), 0.84), 3)
                requires_manual_review = True
                details.setdefault("safe_default_action", "keep_both")
                reasoning = (
                    f"Semantic similarity {float(sim_score or 0.0):.1%} with record '{matched_id}'. "
                    "Manual review required and never auto-deleted. Safe default: Keep Both "
                    "(or choose Keep Original & Delete Copy / Delete Both)."
                )

        # 3. Text Noise
        elif cat == "text_noise":
            if itype == "html_tags":
                if suggested_text is None and orig is not None:
                    cleaned = html.unescape(_HTML_TAG_RE.sub(" ", orig))
                    suggested_text = re.sub(r" {2,}", " ", cleaned).strip()
                recommended_action = "strip_html_and_entities"
                confidence = 0.93
                requires_manual_review = False
                reasoning = "Stripped embedded HTML tags and decoded HTML entities while preserving text content."
            elif itype == "corrupted_text":
                if suggested_text is None and orig is not None:
                    suggested_text = _CONTROL_CHAR_RE.sub("", ftfy.fix_encoding(orig))
                recommended_action = "repair_encoding_corruption"
                confidence = 0.90 if not details.get("replacement_char_detected") else 0.72
                requires_manual_review = bool(details.get("replacement_char_detected", False))
                reasoning = "Repaired mojibake encoding sequences via ftfy and stripped non-printable control characters."
            elif itype == "excessive_whitespace":
                if suggested_text is None and orig is not None:
                    suggested_text = re.sub(r"\s+", " ", orig).strip()
                recommended_action = "normalize_whitespace"
                confidence = 0.95
                requires_manual_review = False
                reasoning = "Collapsed repeated spaces/tabs/newlines and trimmed leading/trailing whitespace."
            elif itype == "repeated_characters":
                if suggested_text is None and orig is not None:
                    rep = re.sub(r"([A-Za-z])\1{2,}", r"\1\1", orig)
                    suggested_text = re.sub(r"([!@#$%^&*?~_=+\-])\1{2,}", r"\1", rep)
                recommended_action = "collapse_repeated_chars"
                confidence = 0.76
                requires_manual_review = True
                reasoning = "Collapsed stretched consecutive character repetitions while preserving sentence words."
            elif itype == "excessive_special_chars":
                cleaned = _UNUSUAL_SYMBOL_RUN_RE.sub(" ", orig or "")
                cleaned = re.sub(r"[^\w\s.,!?;:'\"()\-\/]{2,}", " ", cleaned)
                cleaned = re.sub(r"\s+", " ", cleaned).strip()
                suggested_text = cleaned if cleaned else orig
                recommended_action = "clean_special_chars"
                confidence = 0.68
                requires_manual_review = True
                reasoning = "Removed clusters of unusual non-punctuation symbol noise; verify intended formatting before applying."
            elif itype == "ocr_artifacts":
                cleaned_ocr = re.sub(r"[¤¦¬]", "", orig or "")
                cleaned_ocr = re.sub(r"\b([A-Za-z]{2,})\|([A-Za-z]{2,})\b", r"\1l\2", cleaned_ocr)
                suggested_text = cleaned_ocr if cleaned_ocr != orig else None
                recommended_action = "repair_ocr_artifacts"
                confidence = 0.64
                requires_manual_review = True
                reasoning = "Proposed cleanup for suspected OCR scanning glyphs; requires human verification against source text."

        # 4. Spelling & Grammar
        elif cat == "spelling_grammar":
            if itype == "repeated_word":
                recommended_action = "remove_repeated_word"
                confidence = 0.92
                requires_manual_review = False
                reasoning = "Removed accidental consecutive duplicated word while retaining one occurrence."
            elif itype == "spacing_error":
                recommended_action = "fix_punctuation_spacing"
                confidence = 0.91
                requires_manual_review = False
                reasoning = "Normalized missing space after punctuation and removed extraneous space before punctuation."
            elif itype == "spelling_error":
                recommended_action = "fix_spelling"
                confidence = 0.78
                requires_manual_review = True
                reasoning = (
                    f"{explanation} Requires review in case flagged tokens are proper nouns or domain jargon."
                )
            elif itype == "grammar_error":
                recommended_action = "fix_grammar"
                confidence = 0.76
                requires_manual_review = True
                reasoning = f"{explanation} Grammar edits require explicit review to preserve intended phrasing."

        # 5. Structure & Label Inconsistencies
        elif cat == "structure_label":
            if itype == "inconsistent_category":
                recommended_action = "normalize_label"
                confidence = 0.94
                requires_manual_review = False
                reasoning = (
                    f"Standardized label '{orig}' to canonical category '{suggested_text}'."
                )
            elif itype == "inconsistent_formatting":
                suggested_text = _to_sentence_case(orig or "")
                recommended_action = "normalize_case"
                confidence = 0.74
                requires_manual_review = True
                reasoning = "Converted all-uppercase shouting text into readable sentence case (review acronyms carefully)."
            elif itype in {"invalid_label", "missing_label"}:
                suggested_text = None
                recommended_action = "manual_review_label"
                confidence = 0.60
                requires_manual_review = True
                reasoning = f"{explanation} Supply a valid category label manually before applying."
            else:
                recommended_action = "manual_review_structure"
                confidence = 0.58
                requires_manual_review = True
                reasoning = f"{explanation} Structural or length anomaly requires manual review."

        # Build validated evidence payload reusing CorrectionEvidence contract
        ev = CorrectionEvidence(
            detection_method=str(issue.get("agent_name", "Text Detection Agent")),
            rule_applied=rule_applied,
            reference_values={
                "record_id": rec_id,
                "row_number": row_num,
                "field_name": field_name,
                **{k: v for k, v in details.items() if isinstance(v, (str, int, float, bool, list))},
            },
            calculation=(
                f"Cosine similarity {sim_score:.4f}"
                if sim_score is not None
                else None
            ),
            explanation=reasoning,
            confidence=confidence,
            confidence_rationale=(
                "High confidence deterministic repair; safe for bulk approval."
                if not requires_manual_review and confidence >= 0.85
                else "Ambiguous, semantic, or context-sensitive change; manual review required."
            ),
            requires_manual_review=requires_manual_review,
            explanation_source="Python Rules",
            duplicate_type=itype if cat == "duplicate_text" else None,
            similarity_score=sim_score,
            recommended_action=recommended_action,
        ).model_dump()

        return {
            "issue_index": issue_index,
            "agent_name": self.agent_name,
            "issue_category": cat,
            "issue_type": itype,
            "severity": severity,
            "record_id": rec_id,
            "row_number": row_num,
            "field_name": field_name,
            "original_text": orig,
            "suggested_text": suggested_text,
            "matched_record_id": matched_id,
            "matched_text": matched_text,
            "recommended_action": recommended_action,
            "reasoning": reasoning,
            "evidence": ev,
            "confidence": confidence,
            "requires_manual_review": requires_manual_review,
        }
