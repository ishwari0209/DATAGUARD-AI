"""Agent 3: Text Noise Detection Agent (Phase 1 read-only detection)."""

from __future__ import annotations

import html
import re
from typing import Any, Dict, List

import ftfy

from app.services.text_preprocessing import PreprocessedTextRecord

_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s+[^<>]{0,160})?\s*/?>")
_HTML_ENTITY_RE = re.compile(r"&(?:nbsp|amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);")
_REPEATED_CHAR_RE = re.compile(r"([A-Za-z])\1{3,}|([!@#$%^&*?~_=+\-])\2{3,}")
_EXCESSIVE_SPACES_RE = re.compile(r" {2,}|\t+")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_UNUSUAL_SYMBOL_RUN_RE = re.compile(r"[~`@#$%^&*_+=\[\]{}|\\<>¤§¦¬]{3,}")
_OCR_PIPE_OR_GLYPH_RE = re.compile(
    r"\b[A-Za-z]{2,}\|[A-Za-z]{2,}\b|\b[a-z]{2,}[015][a-z]{2,}\b|[¤¦¬]"
)
_SYMBOL_CHAR_RE = re.compile(r"[^\w\s.,!?;:'\"()\-\/]")


class TextNoiseAgent:
    """Detects HTML tags, encoding corruption/mojibake, OCR artifacts, repeated chars, and noise."""

    agent_name = "Text Noise Agent"
    issue_category = "text_noise"

    def detect(
        self,
        records: List[PreprocessedTextRecord],
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        issues: List[Dict[str, Any]] = []
        counts = {
            "corrupted_text": 0,
            "html_tags": 0,
            "ocr_artifacts": 0,
            "repeated_characters": 0,
            "excessive_special_chars": 0,
            "excessive_whitespace": 0,
        }

        for rec in records:
            if rec.is_missing_field or rec.original_text is None or rec.original_text.strip() == "":
                continue
            text = rec.original_text

            # 1. Corrupted text / mojibake (via ftfy encoding repair check without normalizing normal punctuation)
            fixed_encoding = ftfy.fix_encoding(text)
            has_replacement = "\ufffd" in text
            has_control = bool(_CONTROL_CHAR_RE.search(text))
            if fixed_encoding != text or has_replacement or has_control:
                counts["corrupted_text"] += 1
                suggested = _CONTROL_CHAR_RE.sub("", fixed_encoding)
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "corrupted_text",
                        "severity": "high",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "field_name": rec.field_name,
                        "original_text": text,
                        "matched_record_id": None,
                        "matched_text": None,
                        "similarity_score": None,
                        "suggested_correction": suggested if suggested != text else None,
                        "explanation": (
                            "Detected corrupted character encoding, mojibake, or stray control characters."
                        ),
                        "details": {
                            "mojibake_detected": fixed_encoding != text,
                            "replacement_char_detected": has_replacement,
                            "control_chars_detected": has_control,
                        },
                    }
                )

            # 2. Unwanted HTML tags / entities
            html_matches = _HTML_TAG_RE.findall(text)
            entity_matches = _HTML_ENTITY_RE.findall(text)
            if html_matches or entity_matches:
                counts["html_tags"] += 1
                cleaned_html = _HTML_TAG_RE.sub(" ", text)
                cleaned_html = html.unescape(cleaned_html)
                cleaned_html = re.sub(r" {2,}", " ", cleaned_html).strip()
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "html_tags",
                        "severity": "medium",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "field_name": rec.field_name,
                        "original_text": text,
                        "matched_record_id": None,
                        "matched_text": None,
                        "similarity_score": None,
                        "suggested_correction": cleaned_html,
                        "explanation": (
                            f"Detected {len(html_matches)} HTML tag(s) and {len(entity_matches)} HTML entity reference(s)."
                        ),
                        "details": {
                            "tags": html_matches[:5],
                            "entities": entity_matches[:5],
                        },
                    }
                )

            # 3. OCR artifacts
            ocr_matches = _OCR_PIPE_OR_GLYPH_RE.findall(text)
            if ocr_matches:
                counts["ocr_artifacts"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "ocr_artifacts",
                        "severity": "medium",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "field_name": rec.field_name,
                        "original_text": text,
                        "matched_record_id": None,
                        "matched_text": None,
                        "similarity_score": None,
                        "suggested_correction": None,
                        "explanation": (
                            f"Possible OCR scanning artifacts detected: {', '.join(ocr_matches[:4])}."
                        ),
                        "details": {"matches": ocr_matches[:10]},
                    }
                )

            # 4. Repeated characters (4+ consecutive identical letters or symbols)
            rep_matches = [m.group(0) for m in _REPEATED_CHAR_RE.finditer(text)]
            if rep_matches:
                counts["repeated_characters"] += 1
                suggested_rep = re.sub(r"([A-Za-z])\1{2,}", r"\1\1", text)
                suggested_rep = re.sub(r"([!@#$%^&*?~_=+\-])\1{2,}", r"\1", suggested_rep)
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "repeated_characters",
                        "severity": "low",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "field_name": rec.field_name,
                        "original_text": text,
                        "matched_record_id": None,
                        "matched_text": None,
                        "similarity_score": None,
                        "suggested_correction": suggested_rep if suggested_rep != text else None,
                        "explanation": (
                            f"Excessive consecutive character repetition detected: {', '.join(rep_matches[:4])}."
                        ),
                        "details": {"sequences": rep_matches[:10]},
                    }
                )

            # 5. Excessive special characters / unusual symbol patterns
            text_no_html = _HTML_TAG_RE.sub("", text)
            symbol_matches = _SYMBOL_CHAR_RE.findall(text_no_html)
            unusual_runs = _UNUSUAL_SYMBOL_RUN_RE.findall(text_no_html)
            non_ws_len = len(re.sub(r"\s+", "", text_no_html))
            symbol_ratio = (len(symbol_matches) / non_ws_len) if non_ws_len > 0 else 0.0

            if unusual_runs or (non_ws_len >= 8 and len(symbol_matches) >= 4 and symbol_ratio > 0.30):
                counts["excessive_special_chars"] += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "excessive_special_chars",
                        "severity": "medium",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "field_name": rec.field_name,
                        "original_text": text,
                        "matched_record_id": None,
                        "matched_text": None,
                        "similarity_score": None,
                        "suggested_correction": None,
                        "explanation": (
                            f"Unusual symbol pattern or high special-character ratio ({symbol_ratio:.1%}) detected."
                        ),
                        "details": {
                            "symbol_count": len(symbol_matches),
                            "symbol_ratio": round(symbol_ratio, 4),
                            "unusual_runs": unusual_runs[:5],
                        },
                    }
                )

            # 6. Excessive whitespace
            has_leading_trailing = text != text.strip()
            has_multi_space = bool(_EXCESSIVE_SPACES_RE.search(text))
            has_multi_newline = "\n\n\n" in text
            if has_leading_trailing or has_multi_space or has_multi_newline:
                counts["excessive_whitespace"] += 1
                suggested_ws = re.sub(r"\s+", " ", text).strip()
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "excessive_whitespace",
                        "severity": "low",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "field_name": rec.field_name,
                        "original_text": text,
                        "matched_record_id": None,
                        "matched_text": None,
                        "similarity_score": None,
                        "suggested_correction": suggested_ws,
                        "explanation": (
                            "Excessive internal, leading, or trailing whitespace detected."
                        ),
                        "details": {
                            "leading_or_trailing": has_leading_trailing,
                            "multiple_spaces_or_tabs": has_multi_space,
                            "excessive_newlines": has_multi_newline,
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
