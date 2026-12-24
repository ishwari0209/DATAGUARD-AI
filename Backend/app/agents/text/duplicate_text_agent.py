"""Agent 2: Duplicate Text Detection Agent (Exact, Normalized, and Semantic)."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from app.services.text_preprocessing import PreprocessedTextRecord

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_PUNCT_STRIP_RE = re.compile(r"[^\w\s]")
_WHITESPACE_COLLAPSE_RE = re.compile(r"\s+")

_EMBEDDING_MODEL_CACHE: Dict[str, Any] = {}


def _load_sentence_transformer(model_name: str = "all-MiniLM-L6-v2") -> Any:
    """Lazy-load SentenceTransformer model if package & weights are available."""
    if model_name in _EMBEDDING_MODEL_CACHE:
        return _EMBEDDING_MODEL_CACHE[model_name]
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    _EMBEDDING_MODEL_CACHE[model_name] = model
    return model


def compute_semantic_embeddings(
    texts: List[str],
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
) -> np.ndarray:
    """Encode texts into L2-normalized dense embeddings via SentenceTransformer."""
    model = _load_sentence_transformer(model_name=model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    arr = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return arr / norms


def normalize_for_matching(text: str, config: Dict[str, Any]) -> str:
    """Create a temporary normalized copy for duplicate lookup without mutating source text."""
    result = text
    if config.get("normalize_strip_whitespace", True):
        result = result.strip()
    if config.get("normalize_collapse_whitespace", True):
        result = _WHITESPACE_COLLAPSE_RE.sub(" ", result)
    if config.get("normalize_ignore_case", True):
        result = result.lower()
    if config.get("normalize_strip_punctuation", False):
        result = _PUNCT_STRIP_RE.sub("", result)
        if config.get("normalize_collapse_whitespace", True):
            result = _WHITESPACE_COLLAPSE_RE.sub(" ", result).strip()
    return result


class DuplicateTextAgent:
    """Detects exact duplicates, normalized duplicates, and semantic duplicates independently."""

    agent_name = "Duplicate Text Agent"
    issue_category = "duplicate_text"

    def detect(
        self,
        records: List[PreprocessedTextRecord],
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        cfg = dict(config or {})
        issues: List[Dict[str, Any]] = []

        valid_records = [
            rec
            for rec in records
            if not rec.is_missing_field
            and rec.original_text is not None
            and rec.original_text.strip() != ""
        ]

        exact_pairs: set[Tuple[str, str]] = set()
        normalized_pairs: set[Tuple[str, str]] = set()

        # A. Exact Duplicate Detection (character-for-character)
        exact_groups: Dict[str, List[PreprocessedTextRecord]] = defaultdict(list)
        for rec in valid_records:
            assert rec.original_text is not None
            exact_groups[rec.original_text].append(rec)

        exact_count = 0
        for group in exact_groups.values():
            if len(group) < 2:
                continue
            anchor = group[0]
            for dup in group[1:]:
                pair_key = tuple(sorted((anchor.record_id, dup.record_id)))
                exact_pairs.add(pair_key)
                exact_count += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "exact_duplicate",
                        "severity": "high",
                        "record_id": dup.record_id,
                        "row_number": dup.row_number,
                        "field_name": dup.field_name,
                        "original_text": dup.original_text,
                        "matched_record_id": anchor.record_id,
                        "matched_text": anchor.original_text,
                        "similarity_score": 1.0,
                        "suggested_correction": None,
                        "explanation": (
                            f"Exact character-for-character duplicate of record '{anchor.record_id}' "
                            f"(row {anchor.row_number})."
                        ),
                        "details": {
                            "duplicate_method": "exact",
                            "anchor_record_id": anchor.record_id,
                            "anchor_row_number": anchor.row_number,
                            "group_size": len(group),
                            "requires_manual_review": False,
                        },
                    }
                )

        # Also detect repeated sentences inside a single document when >= 20 chars.
        repeated_sentence_count = 0
        for rec in valid_records:
            text = rec.original_text or ""
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if len(s.strip()) >= 20]
            seen_sentences: set[str] = set()
            repeated: List[str] = []
            for sent in sentences:
                if sent in seen_sentences and sent not in repeated:
                    repeated.append(sent)
                seen_sentences.add(sent)
            if repeated:
                repeated_sentence_count += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "exact_duplicate",
                        "severity": "medium",
                        "record_id": rec.record_id,
                        "row_number": rec.row_number,
                        "field_name": rec.field_name,
                        "original_text": rec.original_text,
                        "matched_record_id": rec.record_id,
                        "matched_text": repeated[0],
                        "similarity_score": 1.0,
                        "suggested_correction": None,
                        "explanation": (
                            f"Document contains {len(repeated)} repeated identical sentence(s) within the same record."
                        ),
                        "details": {
                            "duplicate_method": "intra_record_sentence",
                            "repeated_sentences": repeated[:5],
                            "requires_manual_review": True,
                        },
                    }
                )

        # B. Normalized Duplicate Detection (temporary normalized matching, original preserved)
        norm_groups: Dict[str, List[PreprocessedTextRecord]] = defaultdict(list)
        for rec in valid_records:
            norm_key = normalize_for_matching(rec.original_text or "", cfg)
            if norm_key:
                norm_groups[norm_key].append(rec)

        normalized_count = 0
        for norm_key, group in norm_groups.items():
            if len(group) < 2:
                continue
            anchor = group[0]
            for dup in group[1:]:
                pair_key = tuple(sorted((anchor.record_id, dup.record_id)))
                if pair_key in exact_pairs or dup.original_text == anchor.original_text:
                    continue
                normalized_pairs.add(pair_key)
                normalized_count += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "normalized_duplicate",
                        "severity": "medium",
                        "record_id": dup.record_id,
                        "row_number": dup.row_number,
                        "field_name": dup.field_name,
                        "original_text": dup.original_text,
                        "matched_record_id": anchor.record_id,
                        "matched_text": anchor.original_text,
                        "similarity_score": 1.0,
                        "suggested_correction": None,
                        "explanation": (
                            f"Normalized text matches record '{anchor.record_id}' (row {anchor.row_number}) "
                            "after temporary case/whitespace normalization; original text may differ in formatting."
                        ),
                        "details": {
                            "duplicate_method": "normalized",
                            "anchor_record_id": anchor.record_id,
                            "anchor_row_number": anchor.row_number,
                            "normalized_key": norm_key[:200],
                            "normalization_rules": {
                                "ignore_case": cfg.get("normalize_ignore_case", True),
                                "strip_whitespace": cfg.get("normalize_strip_whitespace", True),
                                "collapse_whitespace": cfg.get("normalize_collapse_whitespace", True),
                                "strip_punctuation": cfg.get("normalize_strip_punctuation", False),
                            },
                            "requires_manual_review": True,
                        },
                    }
                )

        # C. Semantic Duplicate Detection
        semantic_count = 0
        semantic_status = "disabled"
        semantic_error: Optional[str] = None
        enable_semantic = cfg.get("enable_semantic_duplicates", True)
        threshold = float(cfg.get("semantic_threshold", 0.82))

        if enable_semantic and len(valid_records) >= 2:
            # Deduplicate exact-text strings before embedding to avoid redundant vectorization on large datasets.
            unique_texts: List[str] = []
            text_to_first_record: Dict[str, PreprocessedTextRecord] = {}
            for rec in valid_records:
                txt = rec.original_text or ""
                if txt not in text_to_first_record:
                    text_to_first_record[txt] = rec
                    unique_texts.append(txt)

            if len(unique_texts) >= 2:
                semantic_issues, semantic_status, semantic_error = self._detect_semantic_pairs(
                    unique_texts=unique_texts,
                    text_to_record=text_to_first_record,
                    threshold=threshold,
                    exact_pairs=exact_pairs,
                    normalized_pairs=normalized_pairs,
                )
                issues.extend(semantic_issues)
                semantic_count = len(semantic_issues)
            else:
                semantic_status = "skipped_insufficient_unique_texts"

        return {
            "agent_name": self.agent_name,
            "status": "completed",
            "issues": issues,
            "summary": {
                "total_issues": len(issues),
                "exact_duplicates": exact_count,
                "repeated_sentences": repeated_sentence_count,
                "normalized_duplicates": normalized_count,
                "semantic_duplicates": semantic_count,
                "semantic_status": semantic_status,
                "semantic_error": semantic_error,
                "semantic_threshold": threshold,
            },
        }

    def _detect_semantic_pairs(
        self,
        unique_texts: List[str],
        text_to_record: Dict[str, PreprocessedTextRecord],
        threshold: float,
        exact_pairs: set[Tuple[str, str]],
        normalized_pairs: set[Tuple[str, str]],
    ) -> Tuple[List[Dict[str, Any]], str, Optional[str]]:
        semantic_method = "sentence_transformer"
        semantic_error: Optional[str] = None
        vectors: Any = None

        try:
            vectors = compute_semantic_embeddings(
                unique_texts, model_name="all-MiniLM-L6-v2", batch_size=64
            )
        except Exception as exc:
            semantic_error = (
                f"SentenceTransformer ('all-MiniLM-L6-v2') unavailable ({exc}); "
                "using TF-IDF cosine similarity fallback."
            )
            logger.warning(semantic_error)
            semantic_method = "tfidf_fallback"
            try:
                vectorizer = TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    max_features=10000,
                )
                vectors = vectorizer.fit_transform(unique_texts)
            except Exception as vec_exc:
                return (
                    [],
                    "fallback_failed",
                    f"{semantic_error} TF-IDF fallback also failed: {vec_exc}",
                )

        n_items = len(unique_texts)
        top_k = min(10, n_items)
        # Ensure L2-normalized rows so batched dot-product equals exact cosine similarity (much faster than brute NearestNeighbors loops)
        from sklearn.preprocessing import normalize as sk_normalize

        norm_vectors = sk_normalize(vectors, norm="l2", axis=1, copy=False)
        vectors_t = norm_vectors.T

        seen_pairs: set[Tuple[str, str]] = set()
        semantic_issues: List[Dict[str, Any]] = []
        batch_size = 512

        for start in range(0, n_items, batch_size):
            end = min(start + batch_size, n_items)
            sim_chunk = norm_vectors[start:end] @ vectors_t
            if hasattr(sim_chunk, "toarray"):
                sim_dense = sim_chunk.toarray()
            else:
                sim_dense = np.asarray(sim_chunk)

            for offset in range(end - start):
                idx_a = start + offset
                row_sims = sim_dense[offset]
                # Find indices above threshold cleanly without full O(N log N) sort when sparse hits exist
                candidate_idxs = np.flatnonzero(row_sims >= threshold)
                if candidate_idxs.size == 0:
                    continue
                if candidate_idxs.size > top_k:
                    top_order = np.argsort(-row_sims[candidate_idxs])[:top_k]
                    candidate_idxs = candidate_idxs[top_order]

                rec_a = text_to_record[unique_texts[idx_a]]
                for raw_idx_b in candidate_idxs:
                    idx_b = int(raw_idx_b)
                    if idx_b == idx_a:
                        continue
                    similarity = float(row_sims[idx_b])
                    if similarity < threshold:
                        continue

                    rec_b = text_to_record[unique_texts[idx_b]]
                    # Keep deterministic anchor/candidate ordering by row_number
                    first_rec, second_rec = (
                        (rec_a, rec_b)
                        if rec_a.row_number <= rec_b.row_number
                        else (rec_b, rec_a)
                    )
                    pair_key = (first_rec.record_id, second_rec.record_id)
                    sorted_key = tuple(sorted(pair_key))
                    if (
                        sorted_key in exact_pairs
                        or sorted_key in normalized_pairs
                        or pair_key in seen_pairs
                    ):
                        continue
                    seen_pairs.add(pair_key)

                    score_rounded = round(min(max(similarity, 0.0), 1.0), 4)
                    semantic_issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "semantic_duplicate",
                            "severity": "medium",
                            "record_id": second_rec.record_id,
                            "row_number": second_rec.row_number,
                            "field_name": second_rec.field_name,
                            "original_text": second_rec.original_text,
                            "matched_record_id": first_rec.record_id,
                            "matched_text": first_rec.original_text,
                            "similarity_score": score_rounded,
                            "suggested_correction": None,
                            "explanation": (
                                f"Semantically similar to record '{first_rec.record_id}' "
                                f"(similarity {score_rounded:.2%}). Flagged for manual review — "
                                "semantic similarity does not prove exact duplication."
                            ),
                            "details": {
                                "duplicate_method": "semantic",
                                "semantic_method": semantic_method,
                                "model": (
                                    "all-MiniLM-L6-v2"
                                    if semantic_method == "sentence_transformer"
                                    else "tfidf_ngram_cosine"
                                ),
                                "similarity_threshold": threshold,
                                "requires_manual_review": True,
                                "auto_delete": False,
                                "anchor_row_number": first_rec.row_number,
                            },
                        }
                    )

        return semantic_issues, semantic_method, semantic_error
