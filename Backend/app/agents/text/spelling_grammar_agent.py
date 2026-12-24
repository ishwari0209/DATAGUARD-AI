"""Agent 4: Spelling & Grammar Detection Agent (Phase 1 read-only suggestions)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from spellchecker import SpellChecker

from app.services.text_preprocessing import PreprocessedTextRecord

_URL_EMAIL_RE = re.compile(r"https?://\S+|www\.\S+|\S+@\S+\.\S+", re.IGNORECASE)
_HTML_STRIP_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_WORD_RE = re.compile(r"\b[a-zA-Z]{3,}\b")
_REPEATED_WORD_RE = re.compile(r"\b([A-Za-z]{1,24})\s+\1\b", re.IGNORECASE)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,!?;:])")
_MISSING_SPACE_AFTER_PUNCT_RE = re.compile(r"([,;!?])([A-Za-z]{2,})|(?<![A-Z])(\.)([A-Z][a-z]{2,})")

# Targeted English grammar checks (high precision, no mutation)
_EN_A_VOWEL_RE = re.compile(
    r"\ba\s+(?!(?:user|users|unique|unit|units|university|uniform|useful|european|one|once|eulogy)\b)([aeiou][a-z]{2,})\b",
    re.IGNORECASE,
)
_EN_AN_CONSONANT_RE = re.compile(
    r"\ban\s+(?!(?:hour|hours|honest|honor|honour|heir|heirs|herb)\b)([bcdfgjklmnpqrstvwxyz][a-z]{2,})\b",
    re.IGNORECASE,
)
_EN_LOWER_I_RE = re.compile(r"(?<=\s)i(?=\s|['’]|$)")
_EN_MODAL_OF_RE = re.compile(r"\b(could|should|would|must|might)\s+of\b", re.IGNORECASE)
_EN_DOESNT_HAS_RE = re.compile(r"\b(doesn't|does not|don't|do not|didn't|did not)\s+has\b", re.IGNORECASE)

_LEGIT_DOUBLE_WORDS = {"had", "that", "can", "blah", "bye", "ha", "no"}


def _preserve_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    if original[0].isupper():
        return replacement.capitalize()
    return replacement


_SPELL_CHECKER_CACHE: Dict[str, SpellChecker] = {}


def _init_spell_checker(language: str) -> Tuple[Optional[SpellChecker], Optional[str]]:
    normalized_lang = (language or "en").split("-")[0].strip().lower()
    if normalized_lang in _SPELL_CHECKER_CACHE:
        return _SPELL_CHECKER_CACHE[normalized_lang], None
    try:
        # distance=1 avoids O(L^2) edits2 candidate explosions on long/domain tokens (3,000s+ -> <2s)
        checker = SpellChecker(language=normalized_lang, distance=1)
        _SPELL_CHECKER_CACHE[normalized_lang] = checker
        return checker, None
    except Exception as exc:
        return None, (
            f"Spelling dictionary for language '{language}' is not supported ({exc}). "
            "Skipped dictionary spellcheck and ran language-agnostic grammar/spacing checks."
        )


class SpellingGrammarAgent:
    """Detects spelling errors, repeated words, spacing defects, and grammar issues without mutating source text."""

    agent_name = "Spelling & Grammar Agent"
    issue_category = "spelling_grammar"

    def detect(
        self,
        records: List[PreprocessedTextRecord],
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        cfg = dict(config or {})
        language = str(cfg.get("language", "en") or "en").strip().lower()
        spell, lang_warning = _init_spell_checker(language)

        issues: List[Dict[str, Any]] = []
        counts = {
            "spelling_error": 0,
            "repeated_word": 0,
            "spacing_error": 0,
            "grammar_error": 0,
        }
        word_correction_cache: Dict[str, Optional[str]] = {}
        known_cache: Dict[str, bool] = {}

        is_english = language.startswith("en")

        for rec in records:
            if rec.is_missing_field or rec.original_text is None or rec.original_text.strip() == "":
                continue
            text = rec.original_text
            # Mask URLs/emails/HTML tags while preserving offsets via spaces so they are not flagged as typos
            scrubbed = _URL_EMAIL_RE.sub(lambda m: " " * len(m.group(0)), text)
            scrubbed = _HTML_STRIP_RE.sub(lambda m: " " * len(m.group(0)), scrubbed)

            # 1. Spelling checks (when language dictionary is supported)
            if spell is not None:
                tokens = [
                    m.group(0)
                    for m in _WORD_RE.finditer(scrubbed)
                    if not m.group(0).isupper()
                    and "_" not in m.group(0)
                    and 3 <= len(m.group(0)) <= 22
                ]
                misspelled: List[Tuple[str, str]] = []
                seen_tokens: set[str] = set()
                for token in tokens:
                    low = token.lower()
                    if low in seen_tokens:
                        continue
                    seen_tokens.add(low)

                    is_known = known_cache.get(low)
                    if is_known is None:
                        is_known = low in spell
                        known_cache[low] = is_known
                    if is_known:
                        continue

                    if low not in word_correction_cache:
                        try:
                            # Use single-edit lookup for long words to keep latency O(L)
                            corr = spell.correction(low) if len(low) <= 16 else None
                        except Exception:
                            corr = None
                        word_correction_cache[low] = corr if (corr and corr != low) else None

                    suggested_low = word_correction_cache[low]
                    if suggested_low:
                        misspelled.append((token, _preserve_case(token, suggested_low)))

                if misspelled:
                    counts["spelling_error"] += 1
                    suggested_text = text
                    for orig_word, corr_word in misspelled[:10]:
                        suggested_text = re.sub(
                            rf"\b{re.escape(orig_word)}\b",
                            corr_word,
                            suggested_text,
                            count=1,
                        )
                    pair_desc = ", ".join(f"'{w}' -> '{c}'" for w, c in misspelled[:5])
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "spelling_error",
                            "severity": "medium",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "field_name": rec.field_name,
                            "original_text": text,
                            "matched_record_id": None,
                            "matched_text": None,
                            "similarity_score": None,
                            "suggested_correction": suggested_text if suggested_text != text else None,
                            "explanation": f"Potential spelling mistake(s): {pair_desc}.",
                            "details": {
                                "language": language,
                                "misspellings": [
                                    {"word": w, "suggestion": c} for w, c in misspelled[:10]
                                ],
                            },
                        }
                    )

            # 2. Repeated consecutive words
            rep_matches = [
                m for m in _REPEATED_WORD_RE.finditer(scrubbed)
                if m.group(1).lower() not in _LEGIT_DOUBLE_WORDS
            ]
            if rep_matches:
                counts["repeated_word"] += 1
                suggested_rep = _REPEATED_WORD_RE.sub(
                    lambda m: m.group(0)
                    if m.group(1).lower() in _LEGIT_DOUBLE_WORDS
                    else m.group(1),
                    text,
                )
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "repeated_word",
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
                            f"Repeated consecutive word detected: '{rep_matches[0].group(0)}'."
                        ),
                        "details": {
                            "occurrences": [m.group(0) for m in rep_matches[:5]],
                        },
                    }
                )

            # 3. Incorrect spacing around punctuation
            space_before = _SPACE_BEFORE_PUNCT_RE.findall(scrubbed)
            missing_after = _MISSING_SPACE_AFTER_PUNCT_RE.findall(scrubbed)
            if space_before or missing_after:
                counts["spacing_error"] += 1
                suggested_space = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
                suggested_space = re.sub(r"([,;!?])([A-Za-z]{2,})", r"\1 \2", suggested_space)
                suggested_space = re.sub(
                    r"(?<![A-Z])(\.)([A-Z][a-z]{2,})", r"\1 \2", suggested_space
                )
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "spacing_error",
                        "severity": "low",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "field_name": rec.field_name,
                        "original_text": text,
                        "matched_record_id": None,
                        "matched_text": None,
                        "similarity_score": None,
                        "suggested_correction": suggested_space if suggested_space != text else None,
                        "explanation": "Incorrect punctuation spacing detected (extra space before punctuation or missing space after sentence separator).",
                        "details": {
                            "space_before_punctuation": len(space_before),
                            "missing_space_after_punctuation": len(missing_after),
                        },
                    }
                )

            # 4. Grammar rules (English)
            if is_english:
                grammar_hits: List[str] = []
                suggested_grammar = text

                if _EN_A_VOWEL_RE.search(scrubbed):
                    grammar_hits.append("article 'a' before vowel sound")
                    suggested_grammar = _EN_A_VOWEL_RE.sub(r"an \1", suggested_grammar)
                if _EN_AN_CONSONANT_RE.search(scrubbed):
                    grammar_hits.append("article 'an' before consonant sound")
                    suggested_grammar = _EN_AN_CONSONANT_RE.sub(r"a \1", suggested_grammar)
                if _EN_LOWER_I_RE.search(scrubbed):
                    grammar_hits.append("lowercase pronoun 'i'")
                    suggested_grammar = _EN_LOWER_I_RE.sub("I", suggested_grammar)
                if _EN_MODAL_OF_RE.search(scrubbed):
                    grammar_hits.append("'<modal> of' instead of '<modal> have'")
                    suggested_grammar = _EN_MODAL_OF_RE.sub(r"\1 have", suggested_grammar)
                if _EN_DOESNT_HAS_RE.search(scrubbed):
                    grammar_hits.append("auxiliary + 'has' instead of base verb 'have'")
                    suggested_grammar = _EN_DOESNT_HAS_RE.sub(r"\1 have", suggested_grammar)

                if grammar_hits:
                    counts["grammar_error"] += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "grammar_error",
                            "severity": "low",
                            "record_id": rec.record_id,
                            "row_number": rec.row_number,
                            "field_name": rec.field_name,
                            "original_text": text,
                            "matched_record_id": None,
                            "matched_text": None,
                            "similarity_score": None,
                            "suggested_correction": (
                                suggested_grammar if suggested_grammar != text else None
                            ),
                            "explanation": f"Grammatical rule violation: {', '.join(grammar_hits)}.",
                            "details": {"rules_triggered": grammar_hits, "language": language},
                        }
                    )

        return {
            "agent_name": self.agent_name,
            "status": "completed",
            "issues": issues,
            "summary": {
                "total_issues": len(issues),
                "language": language,
                "language_supported": spell is not None,
                "language_warning": lang_warning,
                "breakdown": counts,
            },
        }
