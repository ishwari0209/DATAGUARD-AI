"""Agent 2: Duplicate Image Detection Agent (Exact SHA-256, Near pHash, & Image-Label Conflicts)."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from app.services.image_preprocessing import PreprocessedImageRecord


def _phash_hamming_distance(hex_a: str, hex_b: str) -> int:
    try:
        return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()
    except Exception:
        return 64


def _phash_similarity(dist: int) -> float:
    return round(max(0.0, 1.0 - (dist / 64.0)), 4)


def _display_path(rec: PreprocessedImageRecord) -> str:
    return rec.source_url or rec.relative_path or rec.filename


def _record_hash_entry(rec: PreprocessedImageRecord) -> Dict[str, Any]:
    return {
        "record_id": rec.record_id,
        "row_number": rec.row_number,
        "image_path": _display_path(rec),
        "sha256_hash": rec.sha256_hash,
        "phash": rec.phash,
        "label": rec.label,
    }


def _resolve_near_thresholds(cfg: Dict[str, Any]) -> Tuple[float, int]:
    """Resolve configurable near-duplicate similarity threshold [0.50, 0.99] and max Hamming distance."""
    raw_max_dist = cfg.get("phash_max_distance")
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
    max_hamming = int(math.floor((1.0 - threshold) * 64.0 + 1e-9))  # 6 bits (~90.6% min similarity)
    return threshold, max_hamming


class DuplicateImageAgent:
    """Detects exact SHA-256 duplicates, configurable-threshold pHash near-duplicates, and image-label conflicts."""

    agent_name = "Duplicate Image Agent"
    issue_category = "duplicate_image"

    def detect(
        self,
        records: List[PreprocessedImageRecord],
        *,
        extracted_dir: Optional[Path] = None,
        config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        del extracted_dir  # Not needed without CLIP/external file embedding passes
        cfg = dict(config or {})
        issues: List[Dict[str, Any]] = []

        readable = [r for r in records if r.image_exists and r.is_readable and r.sha256_hash]
        exact_pairs: Set[Tuple[str, str]] = set()
        near_pairs: Set[Tuple[str, str]] = set()

        # 1. Exact Duplicate Images (SHA-256 byte-identical, regardless of filename)
        sha_groups: Dict[str, List[PreprocessedImageRecord]] = defaultdict(list)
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

            # Check if identical image content carries conflicting non-empty labels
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
                            "issue_category": "image_label",
                            "issue_type": "image_label_conflict",
                            "severity": "high",
                            "record_id": dup.record_id,
                            "row_number": dup.row_number,
                            "image_path": dup_path,
                            "field_name": "label",
                            "observed_value": dup.label,
                            "matched_record_id": anchor.record_id,
                            "matched_image_path": anchor_path,
                            "similarity_score": 1.0,
                            "suggested_action": "manual_review",
                            "explanation": (
                                f"Identical image content (SHA-256 {sha[:12]}...) appears in '{dup.record_id}' "
                                f"(label '{dup.label}') and '{anchor.record_id}' (label '{anchor.label}'). "
                                "Manual review required — do not automatically discard either label."
                            ),
                            "details": {
                                "group_id": f"conflict-{sha[:12]}",
                                "duplicate_type": "image_label_conflict",
                                "duplicate_method": "sha256",
                                "sha256_hash": sha,
                                "similarity_score": 1.0,
                                "image_paths": group_paths,
                                "hashes": group_hashes,
                                "group_record_ids": group_record_ids,
                                "anchor_record_id": anchor.record_id,
                                "anchor_image_path": anchor_path,
                                "anchor_row_number": anchor.row_number,
                                "anchor_label": anchor.label,
                                "duplicate_label": dup.label,
                                "conflicting_labels": sorted(set(distinct_labels.values())),
                                "requires_manual_review": True,
                                "auto_delete": False,
                            },
                        }
                    )
                    continue

                exact_count += 1
                same_name = dup.filename == anchor.filename
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": self.issue_category,
                        "issue_type": "exact_image_duplicate",
                        "severity": "high",
                        "record_id": dup.record_id,
                        "row_number": dup.row_number,
                        "image_path": dup_path,
                        "field_name": None,
                        "observed_value": dup_path,
                        "matched_record_id": anchor.record_id,
                        "matched_image_path": anchor_path,
                        "similarity_score": 1.0,
                        "suggested_action": "keep_original_delete_copy",
                        "explanation": (
                            f"Exact byte-identical duplicate (SHA-256 {sha[:12]}...) of '{anchor_path}' "
                            f"(record '{anchor.record_id}'{'' if same_name else ', different filename'})."
                        ),
                        "details": {
                            "group_id": group_id,
                            "duplicate_type": "exact_duplicate",
                            "duplicate_method": "sha256",
                            "sha256_hash": sha,
                            "similarity_score": 1.0,
                            "image_paths": group_paths,
                            "hashes": group_hashes,
                            "group_record_ids": group_record_ids,
                            "anchor_record_id": anchor.record_id,
                            "anchor_image_path": anchor_path,
                            "anchor_row_number": anchor.row_number,
                            "group_size": len(group),
                            "different_filename": not same_name,
                            "requires_manual_review": False,
                            "auto_delete": False,
                        },
                    }
                )

        # 2. Near Duplicate Images (Perceptual Hashing - pHash similarity >= near_duplicate_threshold)
        near_threshold, max_hamming = _resolve_near_thresholds(cfg)
        phash_candidates = [r for r in readable if r.phash]
        unique_sha_reps: List[PreprocessedImageRecord] = [grp[0] for grp in sha_groups.values() if grp[0].phash]

        adj: Dict[int, Set[int]] = defaultdict(set)
        matched_edges: List[Tuple[int, int, int, float]] = []

        for i in range(len(unique_sha_reps)):
            rec_a = unique_sha_reps[i]
            for j in range(i + 1, len(unique_sha_reps)):
                rec_b = unique_sha_reps[j]
                dist = _phash_hamming_distance(rec_a.phash or "", rec_b.phash or "")
                sim = _phash_similarity(dist)
                if dist <= max_hamming and sim >= near_threshold:
                    pair_key = tuple(sorted((rec_a.record_id, rec_b.record_id)))
                    if pair_key in exact_pairs or pair_key in near_pairs:
                        continue
                    near_pairs.add(pair_key)
                    adj[i].add(j)
                    adj[j].add(i)
                    matched_edges.append((i, j, dist, sim))

        # Connected-component clustering so each near-duplicate pair carries complete group evidence
        comp_id_by_idx: Dict[int, int] = {}
        comp_members: Dict[int, List[PreprocessedImageRecord]] = {}
        visited: Set[int] = set()
        cluster_seq = 0
        for idx in sorted(adj.keys()):
            if idx in visited:
                continue
            cluster_seq += 1
            stack = [idx]
            member_idxs: List[int] = []
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                member_idxs.append(cur)
                for nxt in adj[cur]:
                    if nxt not in visited:
                        stack.append(nxt)
            member_idxs.sort()
            for m in member_idxs:
                comp_id_by_idx[m] = cluster_seq
            comp_members[cluster_seq] = [unique_sha_reps[m] for m in member_idxs]

        near_count = 0
        for i, j, dist, sim in matched_edges:
            rec_a = unique_sha_reps[i]
            rec_b = unique_sha_reps[j]
            cid = comp_id_by_idx[i]
            cluster_recs = comp_members[cid]
            anchor_path = _display_path(rec_a)
            dup_path = _display_path(rec_b)
            group_paths = [_display_path(r) for r in cluster_recs]
            group_hashes = [_record_hash_entry(r) for r in cluster_recs]
            group_record_ids = [r.record_id for r in cluster_recs]
            group_id = f"near-{cid}-{(rec_a.phash or '')[:8]}"

            lbl_a = (rec_a.label or "").strip()
            lbl_b = (rec_b.label or "").strip()
            if lbl_a and lbl_b and lbl_a.lower() != lbl_b.lower():
                conflict_count += 1
                issues.append(
                    {
                        "agent_name": self.agent_name,
                        "issue_category": "image_label",
                        "issue_type": "image_label_conflict",
                        "severity": "medium",
                        "record_id": rec_b.record_id,
                        "row_number": rec_b.row_number,
                        "image_path": dup_path,
                        "field_name": "label",
                        "observed_value": rec_b.label,
                        "matched_record_id": rec_a.record_id,
                        "matched_image_path": anchor_path,
                        "similarity_score": sim,
                        "suggested_action": "manual_review",
                        "explanation": (
                            f"Near-identical images ('{rec_b.filename}' vs '{rec_a.filename}', pHash similarity {sim:.1%}) "
                            f"have conflicting labels ('{lbl_b}' vs '{lbl_a}'). Manual review required."
                        ),
                        "details": {
                            "group_id": f"conflict-{group_id}",
                            "duplicate_type": "image_label_conflict",
                            "duplicate_method": "phash",
                            "similarity_score": sim,
                            "near_duplicate_threshold": near_threshold,
                            "hamming_distance": dist,
                            "max_hamming_threshold": max_hamming,
                            "anchor_phash": rec_a.phash,
                            "duplicate_phash": rec_b.phash,
                            "image_paths": group_paths,
                            "hashes": group_hashes,
                            "group_record_ids": group_record_ids,
                            "anchor_record_id": rec_a.record_id,
                            "anchor_image_path": anchor_path,
                            "anchor_row_number": rec_a.row_number,
                            "anchor_label": lbl_a,
                            "duplicate_label": lbl_b,
                            "conflicting_labels": sorted({lbl_a, lbl_b}),
                            "requires_manual_review": True,
                            "auto_delete": False,
                        },
                    }
                )
                continue

            near_count += 1
            issues.append(
                {
                    "agent_name": self.agent_name,
                    "issue_category": self.issue_category,
                    "issue_type": "near_image_duplicate",
                    "severity": "medium",
                    "record_id": rec_b.record_id,
                    "row_number": rec_b.row_number,
                    "image_path": dup_path,
                    "field_name": None,
                    "observed_value": dup_path,
                    "matched_record_id": rec_a.record_id,
                    "matched_image_path": anchor_path,
                    "similarity_score": sim,
                    "suggested_action": "manual_review",
                    "explanation": (
                        f"Near-duplicate image detected via perceptual hashing (pHash Hamming distance={dist}/64, "
                        f"similarity={sim:.1%} >= threshold {near_threshold:.0%}) matching '{anchor_path}'. "
                        "Manual review required — near duplicates are never auto-deleted."
                    ),
                    "details": {
                        "group_id": group_id,
                        "duplicate_type": "near_duplicate",
                        "duplicate_method": "phash",
                        "similarity_score": sim,
                        "near_duplicate_threshold": near_threshold,
                        "hamming_distance": dist,
                        "max_hamming_threshold": max_hamming,
                        "anchor_phash": rec_a.phash,
                        "duplicate_phash": rec_b.phash,
                        "image_paths": group_paths,
                        "hashes": group_hashes,
                        "group_record_ids": group_record_ids,
                        "group_size": len(cluster_recs),
                        "anchor_record_id": rec_a.record_id,
                        "anchor_image_path": anchor_path,
                        "anchor_row_number": rec_a.row_number,
                        "requires_manual_review": True,
                        "auto_delete": False,
                    },
                }
            )

        return {
            "agent_name": self.agent_name,
            "status": "completed",
            "issues": issues,
            "summary": {
                "total_issues": len(issues),
                "exact_duplicates": exact_count,
                "exact_duplicate_groups": exact_group_count,
                "near_duplicates": near_count,
                "near_duplicate_groups": len(comp_members),
                "near_duplicate_threshold": near_threshold,
                "phash_max_distance": max_hamming,
                "image_label_conflicts": conflict_count,
                "phash_examined": len(phash_candidates),
            },
        }
