"""Agent 2: Audio Duplicate Detection Agent (Exact SHA-256, DSP Fingerprint Near-Duplicates & Conflicts)."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from app.services.audio_preprocessing import PreprocessedAudioRecord


def _fingerprint_hamming_distance(hex_a: str, hex_b: str) -> int:
    try:
        return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()
    except Exception:
        return 64


def _fingerprint_similarity(dist: int) -> float:
    return round(max(0.0, 1.0 - (dist / 64.0)), 4)


def _display_path(rec: PreprocessedAudioRecord) -> str:
    return rec.source_url or rec.relative_path or rec.filename


def _record_hash_entry(rec: PreprocessedAudioRecord) -> Dict[str, Any]:
    return {
        "record_id": rec.record_id,
        "row_number": rec.row_number,
        "audio_path": _display_path(rec),
        "sha256_hash": rec.sha256_hash,
        "audio_fingerprint": rec.audio_fingerprint,
        "duration_seconds": rec.duration_seconds,
        "label": rec.label,
    }


def _resolve_near_thresholds(cfg: Dict[str, Any]) -> Tuple[float, int]:
    """Resolve configurable near-duplicate DSP fingerprint threshold [0.50, 0.99] and max Hamming distance."""
    raw_max_dist = cfg.get("fingerprint_max_distance")
    has_threshold = cfg.get("near_duplicate_threshold") is not None

    if has_threshold:
        threshold = min(0.99, max(0.50, float(cfg["near_duplicate_threshold"])))
        max_hamming = int(math.floor((1.0 - threshold) * 64.0 + 1e-9))
        if raw_max_dist is not None:
            explicit_dist = max(0, min(32, int(raw_max_dist)))
            max_hamming = min(max_hamming, explicit_dist)
        return round(threshold, 4), max(0, min(32, max_hamming))

    if raw_max_dist is not None:
        max_hamming = max(0, min(32, int(raw_max_dist)))
        threshold = round(max(0.50, min(0.99, 1.0 - (max_hamming / 64.0))), 4)
        return threshold, max_hamming

    threshold = 0.90
    max_hamming = int(math.floor((1.0 - threshold) * 64.0 + 1e-9))  # 6 bits (~90.6% similarity)
    return threshold, max_hamming


class AudioDuplicateAgent:
    """Detects exact SHA-256 audio duplicates, DSP fingerprint near-duplicates, and identical-audio label conflicts."""

    agent_name = "Audio Duplicate Agent"
    issue_category = "duplicate_audio"

    def detect(
        self,
        records: List[PreprocessedAudioRecord],
        *,
        extracted_dir: Optional[Path] = None,
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        del extracted_dir  # Uses precomputed SHA-256 and 64-bit DSP spectral fingerprints (no semantic embeddings)
        cfg = dict(config or {})
        issues: List[Dict[str, Any]] = []

        readable = [r for r in records if r.audio_exists and r.is_readable and not r.is_corrupted and r.sha256_hash]
        exact_pairs: Set[Tuple[str, str]] = set()
        near_pairs: Set[Tuple[str, str]] = set()

        # 1. Exact Duplicates (SHA-256 byte-identical)
        sha_groups: Dict[str, List[PreprocessedAudioRecord]] = defaultdict(list)
        for rec in readable:
            assert rec.sha256_hash is not None
            sha_groups[rec.sha256_hash].append(rec)

        exact_count = 0
        conflict_count = 0
        exact_group_count = 0
        for sha, group in sha_groups.items():
            if len(group) < 2:
                continue
            exact_group_count += 1
            anchor = group[0]
            anchor_path = _display_path(anchor)
            group_id = f"exact-{sha[:12]}"
            group_paths = [_display_path(r) for r in group]
            group_hashes = [_record_hash_entry(r) for r in group]
            group_record_ids = [r.record_id for r in group]

            distinct_labels = {
                (rec.label or "").strip().lower(): rec.label.strip()
                for rec in group
                if rec.label is not None and rec.label.strip() != ""
            }
            has_label_conflict = len(distinct_labels) > 1

            for dup in group[1:]:
                pair_key = tuple(sorted((anchor.record_id, dup.record_id)))
                exact_pairs.add(pair_key)
                dup_path = _display_path(dup)

                if has_label_conflict and (dup.label or "").strip().lower() != (anchor.label or "").strip().lower():
                    conflict_count += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": "audio_metadata",
                            "issue_type": "audio_label_conflict",
                            "severity": "high",
                            "record_id": dup.record_id,
                            "row_number": dup.row_number,
                            "audio_path": dup_path,
                            "field_name": "label",
                            "observed_value": dup.label,
                            "matched_record_id": anchor.record_id,
                            "matched_audio_path": anchor_path,
                            "similarity_score": 1.0,
                            "suggested_action": "manual_review",
                            "explanation": (
                                f"Exact duplicate audio '{dup_path}' has conflicting label '{dup.label}' "
                                f"vs '{anchor.label}' on '{anchor_path}' (SHA-256 match). Requires manual review."
                            ),
                            "details": {
                                "group_id": group_id,
                                "duplicate_type": "exact_audio_duplicate",
                                "duplicate_method": "sha256",
                                "sha256_hash": sha,
                                "anchor_label": anchor.label,
                                "duplicate_label": dup.label,
                                "distinct_labels": list(distinct_labels.values()),
                                "audio_paths": group_paths,
                                "record_ids": group_record_ids,
                                "hashes": group_hashes,
                            },
                        }
                    )

                exact_count += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "exact_audio_duplicate",
                        "severity": "high",
                        "record_id": dup.record_id,
                        "row_number": dup.row_number,
                        "audio_path": dup_path,
                        "field_name": None,
                        "observed_value": sha,
                        "matched_record_id": anchor.record_id,
                        "matched_audio_path": anchor_path,
                        "similarity_score": 1.0,
                        "suggested_action": "keep_original_delete_copy",
                        "explanation": (
                            f"Exact duplicate audio detected via SHA-256: '{dup_path}' is byte-identical "
                            f"to '{anchor_path}' (record '{anchor.record_id}')."
                        ),
                        "details": {
                            "group_id": group_id,
                            "duplicate_type": "exact_audio_duplicate",
                            "duplicate_method": "sha256",
                            "similarity_score": 1.0,
                            "sha256_hash": sha,
                            "group_size": len(group),
                            "anchor_record_id": anchor.record_id,
                            "anchor_row_number": anchor.row_number,
                            "audio_paths": group_paths,
                            "record_ids": group_record_ids,
                            "hashes": group_hashes,
                        },
                    }
                )

        # 2. Near-Duplicates via 64-bit DSP Spectral Fingerprint (bounded window, no semantic embeddings)
        near_threshold, max_hamming = _resolve_near_thresholds(cfg)
        fp_recs = [r for r in readable if r.audio_fingerprint]
        near_count = 0
        near_group_count = 0

        if len(fp_recs) >= 2:
            # Cap pairwise scan cleanly for very large datasets
            max_compare = min(len(fp_recs), 2000)
            subset = fp_recs[:max_compare]
            parent = {i: i for i in range(len(subset))}

            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def _union(a: int, b: int) -> None:
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)

            best_match: Dict[int, Tuple[int, int, float]] = {}
            for i in range(len(subset)):
                rec_a = subset[i]
                assert rec_a.audio_fingerprint is not None
                dur_a = float(rec_a.duration_seconds or 0.0)
                for j in range(i + 1, len(subset)):
                    rec_b = subset[j]
                    if rec_a.sha256_hash == rec_b.sha256_hash:
                        continue
                    pair_key = tuple(sorted((rec_a.record_id, rec_b.record_id)))
                    if pair_key in exact_pairs:
                        continue
                    assert rec_b.audio_fingerprint is not None
                    # Duration compatibility check: gain/re-encoding keeps nearly identical duration
                    dur_b = float(rec_b.duration_seconds or 0.0)
                    if dur_a > 0 and dur_b > 0:
                        dur_ratio = max(dur_a, dur_b) / max(0.05, min(dur_a, dur_b))
                        if dur_ratio > 1.35 and abs(dur_a - dur_b) > 1.5:
                            continue

                    dist = _fingerprint_hamming_distance(rec_a.audio_fingerprint, rec_b.audio_fingerprint)
                    if dist <= max_hamming:
                        sim = _fingerprint_similarity(dist)
                        if sim >= near_threshold:
                            _union(i, j)
                            prev_b = best_match.get(j)
                            if prev_b is None or sim > prev_b[2]:
                                best_match[j] = (i, dist, sim)

            near_groups: Dict[int, List[int]] = defaultdict(list)
            for idx in range(len(subset)):
                near_groups[_find(idx)].append(idx)

            for root_idx, member_idxs in near_groups.items():
                if len(member_idxs) < 2:
                    continue
                near_group_count += 1
                member_idxs.sort()
                anchor = subset[member_idxs[0]]
                anchor_path = _display_path(anchor)
                group_id = f"near-dsp-{anchor.record_id}"
                group_recs = [subset[k] for k in member_idxs]
                group_paths = [_display_path(r) for r in group_recs]
                group_hashes = [_record_hash_entry(r) for r in group_recs]
                group_record_ids = [r.record_id for r in group_recs]

                for k in member_idxs[1:]:
                    dup = subset[k]
                    pair_key = tuple(sorted((anchor.record_id, dup.record_id)))
                    if pair_key in near_pairs:
                        continue
                    near_pairs.add(pair_key)
                    match_info = best_match.get(k)
                    if match_info is not None:
                        ref_rec = subset[match_info[0]]
                        dist = match_info[1]
                        sim = match_info[2]
                    else:
                        dist = _fingerprint_hamming_distance(
                            anchor.audio_fingerprint or "", dup.audio_fingerprint or ""
                        )
                        sim = _fingerprint_similarity(dist)
                        ref_rec = anchor

                    ref_path = _display_path(ref_rec)
                    dup_path = _display_path(dup)
                    near_count += 1
                    issues.append(
                        {
                            "agent_name": self.agent_name,
                            "issue_category": self.issue_category,
                            "issue_type": "near_audio_duplicate",
                            "severity": "medium",
                            "record_id": dup.record_id,
                            "row_number": dup.row_number,
                            "audio_path": dup_path,
                            "field_name": None,
                            "observed_value": dup.audio_fingerprint,
                            "matched_record_id": ref_rec.record_id,
                            "matched_audio_path": ref_path,
                            "similarity_score": sim,
                            "suggested_action": "manual_review",
                            "explanation": (
                                f"Near-duplicate audio detected via DSP spectral fingerprint: '{dup_path}' "
                                f"is {sim:.1%} similar to '{ref_path}' (Hamming distance {dist}/64 bits). "
                                "Manual review recommended before deleting."
                            ),
                            "details": {
                                "group_id": group_id,
                                "duplicate_type": "near_audio_duplicate",
                                "duplicate_method": "dsp_fingerprint",
                                "similarity_score": sim,
                                "hamming_distance": dist,
                                "threshold": near_threshold,
                                "max_hamming": max_hamming,
                                "group_size": len(group_recs),
                                "anchor_record_id": ref_rec.record_id,
                                "anchor_row_number": ref_rec.row_number,
                                "audio_paths": group_paths,
                                "record_ids": group_record_ids,
                                "hashes": group_hashes,
                            },
                        }
                    )

        return {
            "agent_name": self.agent_name,
            "status": "completed",
            "issues": issues,
            "summary": {
                "total_readable_checked": len(readable),
                "total_issues": len(issues),
                "exact_duplicate_groups": exact_group_count,
                "exact_duplicates": exact_count,
                "near_duplicate_groups": near_group_count,
                "near_duplicates": near_count,
                "audio_label_conflicts": conflict_count,
                "near_duplicate_threshold": near_threshold,
                "fingerprint_max_distance": max_hamming,
            },
        }
