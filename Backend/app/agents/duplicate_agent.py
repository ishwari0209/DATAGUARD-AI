"""
Intelligent Multi-Layer Duplicate Detection & Safe Merge Engine.

Implements 4 deterministic duplicate detection layers:
  1. Exact duplicate detection (100% identical rows via Pandas)
  2. Key-based duplicate detection (Customer ID, Email, Phone, Order ID, Employee ID, etc.)
  3. Near-duplicate detection (RapidFuzz fuzzy matching with text normalization & multi-field corroboration)
  4. Composite-key duplicate detection (combinations like Name + Email, Name + Dept + Phone)

Never auto-deletes conflicting records, never merges based solely on similar names,
and preserves original records alongside structured evidence.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd
from rapidfuzz import fuzz

from app.agents.column_classifier import classify_all_columns, is_missing_mask

KEY_COLUMN_PATTERN = re.compile(
    r"(^|_)(record_id|row_id|utterance_id|clip_id|audio_id|sample_id|doc_id|document_id|item_id|asset_id|file_id|uuid|guid|email|e_mail|mail|phone|mobile|tel|telephone|ssn|code|sku|account|username|user_id|customer_id|order_id|emp_id|employee_id|id)($|_)",
    re.IGNORECASE,
)

# Grouping / classification fields that legitimately repeat across many distinct records
# and must NEVER be treated as unique primary keys by default.
NON_UNIQUE_GROUPING_COLUMNS: Set[str] = {
    "speaker",
    "speaker_id",
    "speaker_name",
    "speaker_code",
    "spk",
    "spk_id",
    "narrator",
    "narrator_id",
    "voice",
    "voice_id",
    "actor",
    "actor_id",
    "category",
    "category_id",
    "cat_id",
    "subcategory",
    "subcategory_id",
    "group",
    "group_id",
    "cluster",
    "cluster_id",
    "cohort",
    "cohort_id",
    "class",
    "class_id",
    "label",
    "label_id",
    "tag",
    "tag_id",
    "department",
    "dept",
    "department_id",
    "dept_id",
    "division",
    "division_id",
    "team",
    "team_id",
    "session",
    "session_id",
    "batch",
    "batch_id",
    "split",
    "split_id",
    "folder",
    "folder_id",
    "album",
    "album_id",
    "artist",
    "artist_id",
    "author",
    "author_id",
    "channel",
    "channel_id",
    "topic",
    "topic_id",
    "subject",
    "subject_id",
    "type",
    "type_id",
    "status",
    "status_id",
    "region",
    "region_id",
    "country",
    "country_id",
    "language",
    "language_id",
    "locale",
    "locale_id",
    "domain",
    "domain_id",
    "project",
    "project_id",
    "org",
    "org_id",
    "organization",
    "organization_id",
    "tenant",
    "tenant_id",
    "campaign",
    "campaign_id",
    "postal",
    "postal_code",
    "zip",
    "zipcode",
    "zip_code",
    "pincode",
    "pin_code",
    "ticket",
    "ticket_no",
    "ticket_number",
    "booking_ref",
    "booking_id",
    "pnr",
    "cabin",
    "cabin_no",
    "seat",
    "seat_no",
    "flight",
    "flight_no",
    "route",
    "route_code",
    "warehouse",
    "bin",
    "lot",
}

_NON_UNIQUE_GROUPING_BASE_TOKENS: Set[str] = {
    "speaker",
    "spk",
    "narrator",
    "voice",
    "actor",
    "category",
    "subcategory",
    "group",
    "cluster",
    "cohort",
    "department",
    "dept",
    "division",
    "team",
    "session",
    "batch",
    "split",
    "folder",
    "album",
    "artist",
    "author",
    "topic",
    "subject",
    "campaign",
    "tenant",
    "postal",
    "zip",
    "zipcode",
    "pincode",
    "ticket",
    "booking",
    "pnr",
    "cabin",
    "seat",
    "warehouse",
    "bin",
    "lot",
    "route",
    "flight",
    "project",
    "region",
    "language",
    "locale",
    "tag",
    "label",
    "class",
}

_RELIABLE_RECORD_ID_COLUMNS: Set[str] = {
    "id",
    "record_id",
    "row_id",
    "utterance_id",
    "clip_id",
    "audio_id",
    "sample_id",
    "recording_id",
    "track_id",
    "doc_id",
    "document_id",
    "item_id",
    "asset_id",
    "file_id",
    "uuid",
    "guid",
    "customer_id",
    "order_id",
    "emp_id",
    "employee_id",
    "user_id",
    "account_id",
    "sku",
}

_DISTINCT_ITEM_PATH_COLUMNS: Set[str] = {
    "audio_path",
    "audio_file",
    "audio_url",
    "file_path",
    "filepath",
    "relative_path",
    "path",
    "image_path",
    "image_file",
    "image_url",
    "media_path",
    "filename",
    "file_name",
}

ACTION_LABELS: Dict[str, str] = {
    "keep_one_remove_duplicates": "Keep one record & remove redundant copies",
    "merge_records": "Merge complementary non-conflicting fields",
    "keep_all": "Keep all records",
    "mark_not_duplicate": "Mark as not duplicate",
    "dismiss_issue": "Mark as False Positive / Dismiss Issue",
    "manual_review": "Review manually",
}


def _normalize_col_key(col_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(col_name).strip().lower()).strip("_")


def _is_non_unique_grouping_column(
    col_name: str,
    extra_grouping_cols: Optional[Set[str]] = None,
) -> bool:
    """Return True if column represents a many-to-one grouping/category key rather than a unique record ID."""
    norm = _normalize_col_key(col_name)
    if extra_grouping_cols and (str(col_name) in extra_grouping_cols or norm in {_normalize_col_key(c) for c in extra_grouping_cols}):
        return True
    if norm in _RELIABLE_RECORD_ID_COLUMNS:
        return False
    if norm in NON_UNIQUE_GROUPING_COLUMNS:
        return True
    tokens = set(_tokenize_col(col_name))
    if tokens & _NON_UNIQUE_GROUPING_BASE_TOKENS and not (tokens & {"record", "row", "utterance", "clip", "audio", "sample", "file", "asset", "customer", "order", "employee", "emp", "user", "account"}):
        return True
    return False


def _is_reliable_record_identifier(
    col_name: str,
    col_class: Optional[Dict[str, Any]] = None,
) -> bool:
    norm = _normalize_col_key(col_name)
    if norm in _RELIABLE_RECORD_ID_COLUMNS or norm.endswith("_record_id"):
        return True
    if col_class and col_class.get("semantic_type") == "Identifier (ID)":
        subtype = col_class.get("identifier_subtype")
        if subtype == "postal_code":
            return False
        if (
            col_class.get("uniqueness_ratio", 0.0) >= 0.99
            and col_class.get("valid_count", 0) >= 2
            and not _is_non_unique_grouping_column(col_name)
        ):
            return True
    return False


def _is_distinct_path_or_id_column(
    col_name: str,
    col_class: Optional[Dict[str, Any]] = None,
) -> bool:
    norm = _normalize_col_key(col_name)
    return _is_reliable_record_identifier(col_name, col_class) or norm in _DISTINCT_ITEM_PATH_COLUMNS

_NAME_COL_TOKENS = {
    "name",
    "full_name",
    "customer_name",
    "employee_name",
    "emp_name",
    "client_name",
    "user_name",
    "product_name",
    "company",
    "vendor",
    "person",
}
_LOCATION_COL_TOKENS = {"address", "addr", "street", "city", "town", "state", "country", "location", "zip", "postal"}


def _tokenize_col(col_name: str) -> List[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(col_name))
    return [t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t]


def _is_empty_val(val: Any) -> bool:
    if pd.isna(val):
        return True
    s = str(val).strip()
    return s == "" or s.lower() in {"nan", "none", "null", "nat"}


def _clean_display_val(val: Any) -> Any:
    if _is_empty_val(val):
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if float(val).is_integer():
            return int(val)
        return round(float(val), 4)
    return str(val).strip()


def _normalize_text(val: Any) -> str:
    if _is_empty_val(val):
        return ""
    return re.sub(r"\s+", " ", str(val).strip()).lower()


def _normalize_email(val: Any) -> str:
    if _is_empty_val(val):
        return ""
    # Strip surrounding and accidental internal whitespace inside email tokens
    return re.sub(r"\s+", "", str(val).strip()).lower()


def _normalize_phone(val: Any) -> str:
    if _is_empty_val(val):
        return ""
    digits = re.sub(r"\D", "", str(val))
    if len(digits) > 10:
        return digits[-10:]
    return digits


def _normalize_id(val: Any) -> str:
    if _is_empty_val(val):
        return ""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if float(val).is_integer():
            return str(int(val))
    s = str(val).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    return re.sub(r"\s+", "", s).lower()


def _normalize_for_column(val: Any, col_class: Optional[Dict[str, Any]]) -> str:
    if _is_empty_val(val):
        return ""
    sem = (col_class or {}).get("semantic_type", "Categorical")
    subtype = (col_class or {}).get("contact_subtype")
    if sem == "Identifier (ID)":
        return _normalize_id(val)
    if sem == "Email / Phone":
        if subtype == "phone":
            return _normalize_phone(val)
        return _normalize_email(val)
    if sem == "Numerical":
        return _normalize_id(val)
    return _normalize_text(val)


def _text_similarity(raw_a: Any, raw_b: Any, col_class: Optional[Dict[str, Any]] = None) -> float:
    """
    Compute normalized RapidFuzz similarity score in [0.0, 1.0].
    Handles whitespace, casing, split-word typos ('Mumb ai' vs 'Mumbai'),
    and initial abbreviations ('Rahul Sharma' vs 'Rahul S.').
    """
    sem = (col_class or {}).get("semantic_type", "")
    subtype = (col_class or {}).get("contact_subtype")

    if sem == "Email / Phone" and subtype == "phone":
        pa, pb = _normalize_phone(raw_a), _normalize_phone(raw_b)
        if not pa or not pb:
            return 0.0
        return 1.0 if pa == pb else round(fuzz.ratio(pa, pb) / 100.0, 4)

    if sem == "Email / Phone" and subtype == "email":
        ea, eb = _normalize_email(raw_a), _normalize_email(raw_b)
        if not ea or not eb:
            return 0.0
        return 1.0 if ea == eb else round(fuzz.ratio(ea, eb) / 100.0, 4)

    na = _normalize_text(raw_a)
    nb = _normalize_text(raw_b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0

    # Check whitespace-compacted form for split-word typos like "Mumb ai" vs "Mumbai"
    ca = re.sub(r"\s+", "", na)
    cb = re.sub(r"\s+", "", nb)
    if ca == cb:
        return 0.99

    scores = [
        fuzz.token_sort_ratio(na, nb) / 100.0,
        fuzz.ratio(na, nb) / 100.0,
    ]
    if min(len(ca), len(cb)) >= 4 and (min(len(ca), len(cb)) / max(1, max(len(ca), len(cb)))) >= 0.72:
        scores.append(fuzz.ratio(ca, cb) / 100.0)

    # Check surname initial match: "rahul sharma" vs "rahul s." (tokens: ["rahul", "sharma"] vs ["rahul", "s"])
    ta = [re.sub(r"[^a-z0-9]", "", t) for t in na.split() if re.sub(r"[^a-z0-9]", "", t)]
    tb = [re.sub(r"[^a-z0-9]", "", t) for t in nb.split() if re.sub(r"[^a-z0-9]", "", t)]
    if len(ta) >= 2 and len(tb) >= 2 and ta[0] == tb[0] and len(ta[0]) >= 3:
        last_a, last_b = ta[-1], tb[-1]
        if (len(last_a) == 1 and last_b.startswith(last_a)) or (
            len(last_b) == 1 and last_a.startswith(last_b)
        ):
            scores.append(0.90)

    return round(min(1.0, max(scores)), 4)


def _select_candidate_key_columns(
    df: pd.DataFrame,
    col_classifications: Dict[str, Dict[str, Any]],
    explicit_columns: Optional[List[str]] = None,
    grouping_columns: Optional[Set[str]] = None,
) -> List[str]:
    """Identify potential key columns from user selection or semantic classification + name patterns,
    excluding non-unique grouping columns (e.g. speaker_id, category, group_id) by default."""
    if explicit_columns:
        valid = [str(c) for c in explicit_columns if c in df.columns]
        if valid:
            return valid

    reliable_candidates: List[str] = []
    other_candidates: List[str] = []
    total = max(1, len(df))
    for col in df.columns:
        col_str = str(col)
        if _is_non_unique_grouping_column(col_str, grouping_columns):
            continue
        cls = col_classifications.get(col_str, {})
        sem = cls.get("semantic_type", "")
        if cls.get("identifier_subtype") == "postal_code":
            continue
        is_key_sem = sem in ("Identifier (ID)", "Email / Phone")
        is_key_name = bool(KEY_COLUMN_PATTERN.search(col_str))
        if is_key_sem or is_key_name:
            non_null = [v for v in df[col].tolist() if not _is_empty_val(v)]
            if len(non_null) >= 2:
                if _is_reliable_record_identifier(col_str, cls):
                    reliable_candidates.append(col_str)
                else:
                    other_candidates.append(col_str)
    candidates = reliable_candidates + other_candidates
    if candidates:
        return candidates

    # Fallback: high-uniqueness text columns with duplicates on larger datasets (never grouping/path fields)
    if total >= 5:
        for col in df.columns:
            col_str = str(col)
            if _is_non_unique_grouping_column(col_str, grouping_columns):
                continue
            series = df[col]
            if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
                vals = [_normalize_text(v) for v in series.tolist() if not _is_empty_val(v)]
                if len(vals) >= 5:
                    unique_ratio = len(set(vals)) / len(vals)
                    if 0.75 <= unique_ratio < 1.0:
                        return [col_str]
    return []


def _select_primary_row(df: pd.DataFrame, row_numbers: List[int]) -> int:
    """Pick the canonical surviving row with highest non-null completeness (tie-break earliest row)."""
    best_row = min(row_numbers)
    best_filled = -1
    for r in sorted(row_numbers):
        row = df.iloc[r - 1]
        filled = sum(1 for v in row.tolist() if not _is_empty_val(v))
        if filled > best_filled:
            best_filled = filled
            best_row = r
    return best_row


def _inspect_group_conflicts_and_merge(
    df: pd.DataFrame,
    row_numbers: List[int],
    primary_row: int,
    col_classifications: Dict[str, Dict[str, Any]],
    skip_conflict_cols: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Analyze matching/conflicting columns across a group and build a safe merge preview."""
    cols = [str(c) for c in df.columns]
    skip_cols = skip_conflict_cols or set()
    conflicting_cols: List[str] = []
    conflict_details: Dict[str, Dict[str, Any]] = {}
    merged_preview: Dict[str, Any] = {}

    for col in cols:
        cls = col_classifications.get(col)
        per_row_raw: Dict[str, Any] = {}
        norm_to_displays: Dict[str, List[Any]] = {}

        for r in sorted(row_numbers):
            raw_v = df.iloc[r - 1][col]
            disp = _clean_display_val(raw_v)
            per_row_raw[str(r)] = disp
            norm = _normalize_for_column(raw_v, cls)
            if norm != "" and disp is not None:
                norm_to_displays.setdefault(norm, []).append(disp)

        if len(norm_to_displays) == 0:
            merged_preview[col] = None
        elif len(norm_to_displays) == 1:
            # Prefer primary row's formatting if non-empty, else first non-empty
            p_disp = per_row_raw.get(str(primary_row))
            merged_preview[col] = p_disp if p_disp is not None else next(iter(norm_to_displays.values()))[0]
        else:
            if col not in skip_cols:
                conflicting_cols.append(col)
            conflict_details[col] = per_row_raw
            p_disp = per_row_raw.get(str(primary_row))
            merged_preview[col] = p_disp if p_disp is not None else next(iter(norm_to_displays.values()))[0]

    # Build record comparison rows
    total_cols = max(1, len(cols))
    records: List[Dict[str, Any]] = []
    for r in sorted(row_numbers)[:25]:
        row = df.iloc[r - 1]
        data = {col: _clean_display_val(row[col]) for col in cols}
        filled = sum(1 for v in data.values() if v is not None)
        records.append(
            {
                "row_number": r,
                "is_primary": r == primary_row,
                "completeness": round((filled / total_cols) * 100.0, 1),
                "data": data,
            }
        )

    return {
        "conflicting_columns": conflicting_cols,
        "conflict_details": conflict_details,
        "merged_preview": merged_preview,
        "can_safe_merge": len(conflicting_cols) == 0,
        "records": records,
    }


def _build_available_actions(
    can_safe_merge: bool,
    is_exact: bool,
    allow_delete: bool = True,
) -> List[Dict[str, str]]:
    actions: List[Dict[str, str]] = []
    if allow_delete:
        actions.append({"key": "keep_one_remove_duplicates", "label": ACTION_LABELS["keep_one_remove_duplicates"]})
    if not is_exact and can_safe_merge:
        actions.append({"key": "merge_records", "label": ACTION_LABELS["merge_records"]})
    elif not is_exact and allow_delete:
        # Expose merge option label with explicit conflict notice for UI clarity (backend blocks unsafe auto-merge)
        actions.append({"key": "merge_records", "label": "Merge complementary fields (blocked if conflicts exist)"})
    actions.extend(
        [
            {"key": "keep_all", "label": ACTION_LABELS["keep_all"]},
            {"key": "mark_not_duplicate", "label": ACTION_LABELS["mark_not_duplicate"]},
            {"key": "dismiss_issue", "label": ACTION_LABELS["dismiss_issue"]},
            {"key": "manual_review", "label": ACTION_LABELS["manual_review"]},
        ]
    )
    return actions


def _auto_composite_candidates(
    df: pd.DataFrame,
    col_classifications: Dict[str, Dict[str, Any]],
) -> List[List[str]]:
    """Suggest multi-column composite keys (e.g. Name + Email, Name + Dept + Phone, Product + Category + SKU)."""
    cols = [str(c) for c in df.columns]
    name_cols = [c for c in cols if set(_tokenize_col(c)) & _NAME_COL_TOKENS]
    email_cols = [
        c for c in cols
        if col_classifications.get(c, {}).get("semantic_type") == "Email / Phone"
        and col_classifications.get(c, {}).get("contact_subtype") == "email"
    ]
    phone_cols = [
        c for c in cols
        if col_classifications.get(c, {}).get("semantic_type") == "Email / Phone"
        and col_classifications.get(c, {}).get("contact_subtype") == "phone"
    ]
    sku_cols = [c for c in cols if {"sku", "code", "upc"} & set(_tokenize_col(c))]
    cat_cols = [
        c for c in cols
        if col_classifications.get(c, {}).get("semantic_type") == "Categorical"
        and c not in name_cols
    ]

    combos: List[List[str]] = []
    if name_cols and email_cols:
        combos.append([name_cols[0], email_cols[0]])
    if name_cols and cat_cols and phone_cols:
        combos.append([name_cols[0], cat_cols[0], phone_cols[0]])
    elif name_cols and phone_cols:
        combos.append([name_cols[0], phone_cols[0]])
    elif name_cols and sku_cols and cat_cols:
        combos.append([name_cols[0], cat_cols[0], sku_cols[0]])
    elif name_cols and cat_cols:
        combos.append([name_cols[0], cat_cols[0]])

    # Deduplicate column lists preserving order
    unique_combos: List[List[str]] = []
    seen: Set[Tuple[str, ...]] = set()
    for combo in combos:
        t = tuple(combo)
        if len(combo) >= 2 and t not in seen:
            seen.add(t)
            unique_combos.append(combo)
    return unique_combos


def run_duplicate_agent(
    df: pd.DataFrame,
    duplicate_columns: Optional[List[str]] = None,
    composite_columns: Optional[List[str]] = None,
    similarity_threshold: float = 0.85,
    grouping_columns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Intelligent 4-Layer Duplicate Detection Agent:
    1. Exact full-row duplicates
    2. Key-based duplicates (with ID/email/phone normalization & conflict analysis;
       non-unique grouping columns like speaker_id/category/group_id excluded by default)
    3. Composite-key duplicates (multi-column combinations)
    4. Near-duplicates via RapidFuzz multi-field matching (configurable threshold)
    """
    work_df = df.reset_index(drop=True)
    total_rows = max(1, int(len(work_df)))
    cols = [str(c) for c in work_df.columns]
    col_classifications = classify_all_columns(work_df)
    threshold = max(0.50, min(0.99, float(similarity_threshold)))
    extra_grouping_set: Set[str] = {str(c) for c in (grouping_columns or []) if c}

    findings: List[Dict[str, Any]] = []
    duplicate_groups: List[Dict[str, Any]] = []
    exact_row_sets: Set[frozenset] = set()
    seen_group_row_sets: Set[frozenset] = set()
    seen_row_pairs: Set[Tuple[int, int]] = set()

    def _register_pairs(r_nums: List[int]) -> None:
        for i in range(len(r_nums)):
            for j in range(i + 1, len(r_nums)):
                a, b = r_nums[i], r_nums[j]
                seen_row_pairs.add((min(a, b), max(a, b)))

    # =========================================================================
    # LAYER 1: EXACT FULL-ROW DUPLICATES
    # =========================================================================
    exact_dup_rows_only: List[int] = []
    exact_group_count = 0
    if len(work_df) > 0:
        exact_all_mask = work_df.duplicated(keep=False)
        exact_dup_keep_first = work_df.duplicated(keep="first")
        exact_dup_rows_only = [int(i) + 1 for i in exact_dup_keep_first[exact_dup_keep_first].index.tolist()]

        if exact_dup_rows_only:
            key_tuples: Dict[Tuple[str, ...], List[int]] = {}
            for idx in exact_all_mask[exact_all_mask].index.tolist():
                r_num = int(idx) + 1
                row_key = tuple("" if pd.isna(v) else repr(v) for v in work_df.iloc[idx].tolist())
                key_tuples.setdefault(row_key, []).append(r_num)

            for row_nums in key_tuples.values():
                if len(row_nums) < 2:
                    continue
                exact_group_count += 1
                row_nums_sorted = sorted(row_nums)
                exact_row_sets.add(frozenset(row_nums_sorted))
                seen_group_row_sets.add(frozenset(row_nums_sorted))
                _register_pairs(row_nums_sorted)

                primary_row = row_nums_sorted[0]
                redundant = row_nums_sorted[1:]
                analysis = _inspect_group_conflicts_and_merge(
                    work_df, row_nums_sorted, primary_row, col_classifications
                )
                gid = f"EXACT-{exact_group_count:03d}"
                matching_vals = {
                    c: _clean_display_val(work_df.iloc[primary_row - 1][c]) for c in cols[:6]
                }
                duplicate_groups.append(
                    {
                        "group_id": gid,
                        "duplicate_type": "exact_duplicate",
                        "row_numbers": row_nums_sorted,
                        "primary_row": primary_row,
                        "redundant_rows": redundant,
                        "matching_columns": cols,
                        "matching_values": matching_vals,
                        "similarity_score": 1.0,
                        "conflicting_columns": [],
                        "conflict_details": {},
                        "detection_method": "Exact Full-Row Equality Comparison (Pandas)",
                        "reason": (
                            f"Rows {', '.join(str(r) for r in row_nums_sorted)} are 100% identical across all "
                            f"{len(cols)} column(s). Keeping Row {primary_row} and removing {len(redundant)} redundant "
                            f"copy(ies) loses zero data."
                        ),
                        "recommended_action": "keep_one_remove_duplicates",
                        "available_actions": _build_available_actions(can_safe_merge=True, is_exact=True),
                        "confidence": 1.0,
                        "requires_manual_review": False,
                        "records": analysis["records"],
                        "merged_preview": analysis["merged_preview"],
                        "can_safe_merge": True,
                    }
                )

            exact_count = len(exact_dup_rows_only)
            exact_pct = round((exact_count / total_rows) * 100.0, 2)
            severity = "Critical" if exact_pct >= 15.0 else "High" if exact_pct >= 5.0 else "Medium"
            sample_preview = ", ".join(str(r) for r in exact_dup_rows_only[:12])
            findings.append(
                {
                    "agent_name": "duplicate",
                    "issue_type": "exact_duplicate",
                    "severity": severity,
                    "column_name": None,
                    "row_number": exact_dup_rows_only[0] if exact_count == 1 else None,
                    "affected_count": exact_count,
                    "affected_percentage": exact_pct,
                    "observed_value": f"Rows: {sample_preview}{'...' if exact_count > 12 else ''}",
                    "score_or_metric": exact_pct,
                    "title": f"{exact_count} exact duplicate {'row' if exact_count == 1 else 'rows'} detected ({exact_group_count} group{'s' if exact_group_count != 1 else ''})",
                    "description": (
                        f"Found {exact_count} completely identical duplicate row(s) across {exact_group_count} group(s) "
                        f"at row(s): {sample_preview}."
                    ),
                    "recommendation": "Keep one canonical record per exact duplicate group and remove redundant copies.",
                    "details": {
                        "duplicate_type": "exact_duplicate",
                        "row_numbers": exact_dup_rows_only[:200],
                        "group_ids": [g["group_id"] for g in duplicate_groups if g["duplicate_type"] == "exact_duplicate"],
                        "all_columns": True,
                    },
                }
            )
    else:
        exact_dup_rows_only = []

    exact_count = len(exact_dup_rows_only)
    exact_pct = round((exact_count / total_rows) * 100.0, 2)
    affected_row_indices: Set[int] = set(exact_dup_rows_only)

    # =========================================================================
    # LAYER 2: KEY-BASED DUPLICATE DETECTION (ID, Email, Phone, etc.)
    # =========================================================================
    candidate_key_cols = _select_candidate_key_columns(
        work_df,
        col_classifications,
        duplicate_columns,
        grouping_columns=extra_grouping_set,
    )
    distinct_guard_cols = [
        c for c in cols
        if _is_distinct_path_or_id_column(c, col_classifications.get(c))
    ]
    explicit_key_set: Set[str] = {str(c) for c in (duplicate_columns or []) if c}
    key_dup_extra_rows: List[int] = []
    partial_groups: List[Dict[str, Any]] = []
    key_group_count = 0

    for key_col in candidate_key_cols:
        cls = col_classifications.get(key_col, {})
        is_grouping_key = _is_non_unique_grouping_column(key_col, extra_grouping_set)
        is_explicit_key = key_col in explicit_key_set
        is_primary_key_name = _normalize_col_key(key_col) in _RELIABLE_RECORD_ID_COLUMNS or _normalize_col_key(key_col).endswith("_record_id")
        norm_to_rows: Dict[str, List[int]] = {}
        for idx in range(len(work_df)):
            raw_v = work_df.iloc[idx][key_col]
            norm = _normalize_for_column(raw_v, cls)
            if norm:
                norm_to_rows.setdefault(norm, []).append(idx + 1)

        col_extra_rows: List[int] = []
        col_all_involved: List[int] = []
        col_gids: List[str] = []
        col_has_conflict_only = False

        for norm_key, r_nums in norm_to_rows.items():
            if len(r_nums) < 2:
                continue
            row_set = frozenset(r_nums)
            if row_set in seen_group_row_sets:
                continue
            # Also exclude rows that are strictly duplicates of exact_dup_rows with no non-exact partner
            non_exact = [r for r in r_nums if r not in set(exact_dup_rows_only)]
            if len(non_exact) < 1 and len(r_nums) <= 2:
                continue

            seen_group_row_sets.add(row_set)
            _register_pairs(r_nums)
            key_group_count += 1
            gid = f"KEY-{key_group_count:03d}"
            col_gids.append(gid)

            primary_row = _select_primary_row(work_df, r_nums)
            redundant = [r for r in r_nums if r != primary_row]
            col_extra_rows.extend([r for r in redundant if r not in set(exact_dup_rows_only)])
            col_all_involved.extend(r_nums)

            analysis = _inspect_group_conflicts_and_merge(
                work_df, r_nums, primary_row, col_classifications, skip_conflict_cols={key_col}
            )
            conflicting = analysis["conflicting_columns"]
            # Check if rows carry differing reliable record identifiers / file paths
            distinct_guard_hits: List[str] = []
            for dcol in distinct_guard_cols:
                if dcol == key_col:
                    continue
                dcls = col_classifications.get(dcol)
                dvals = {
                    _normalize_for_column(work_df.iloc[rn - 1][dcol], dcls)
                    for rn in r_nums
                }
                dvals.discard("")
                if len(dvals) >= 2:
                    distinct_guard_hits.append(dcol)

            # Check if complementary non-conflicting info exists across rows
            has_complementary_fill = any(
                any(rec["data"].get(c) is None for rec in analysis["records"])
                and analysis["merged_preview"].get(c) is not None
                for c in cols
            )

            is_potential_conflict = bool(
                (is_grouping_key or distinct_guard_hits)
                and (conflicting or distinct_guard_hits or has_complementary_fill)
            )
            # Dataset-context guard: when a secondary non-primary identifier repeats across rows that carry
            # distinct primary record IDs AND conflicting non-key entity attributes (no complementary fill),
            # do not report shared secondary references (e.g. booking/batch/group codes) as duplicate records
            # unless the column was explicitly chosen as a duplicate key.
            if (
                not is_explicit_key
                and not is_primary_key_name
                and distinct_guard_hits
                and conflicting
                and not has_complementary_fill
            ):
                continue
            if is_potential_conflict:
                col_has_conflict_only = True
                grp_dtype = "potential_key_conflict"
                rec_action = "manual_review"
                allow_delete = False
                conflict_note = (
                    f"conflicting non-empty values in column(s): {', '.join(conflicting)}"
                    if conflicting
                    else f"distinct record identifier(s)/path(s) in: {', '.join(distinct_guard_hits)}"
                )
                reason = (
                    f"Rows {', '.join(str(r) for r in r_nums)} share repeated {'grouping ' if is_grouping_key else ''}key "
                    f"'{key_col}' = '{_clean_display_val(work_df.iloc[primary_row - 1][key_col])}', "
                    f"but have {conflict_note}. Classified as a potential key conflict requiring manual review, "
                    f"not an automatic duplicate."
                )
            elif conflicting:
                grp_dtype = "key_based_duplicate"
                rec_action = "manual_review"
                allow_delete = False if is_grouping_key else True
                reason = (
                    f"Rows {', '.join(str(r) for r in r_nums)} share repeated key '{key_col}' = "
                    f"'{_clean_display_val(work_df.iloc[primary_row - 1][key_col])}', "
                    f"but have conflicting non-empty values in column(s): {', '.join(conflicting)}. "
                    f"Manual review is required before deleting or merging conflicting records."
                )
            elif has_complementary_fill:
                grp_dtype = "potential_key_conflict" if is_grouping_key else "key_based_duplicate"
                rec_action = "manual_review" if is_grouping_key else "merge_records"
                allow_delete = not is_grouping_key
                reason = (
                    f"Rows {', '.join(str(r) for r in r_nums)} share normalized key '{key_col}' = "
                    f"'{_clean_display_val(work_df.iloc[primary_row - 1][key_col])}' with zero conflicting fields "
                    + (
                        "and non-unique grouping key status (manual review recommended)."
                        if is_grouping_key
                        else f"and complementary non-empty attributes that can be safely merged into Row {primary_row}."
                    )
                )
            else:
                grp_dtype = "potential_key_conflict" if is_grouping_key else "key_based_duplicate"
                rec_action = "manual_review" if is_grouping_key else "keep_one_remove_duplicates"
                allow_delete = not is_grouping_key
                reason = (
                    f"Rows {', '.join(str(r) for r in r_nums)} match after normalizing key '{key_col}' "
                    f"('{_clean_display_val(work_df.iloc[primary_row - 1][key_col])}')"
                    + (
                        ", which is a non-unique grouping field requiring verification before removal."
                        if is_grouping_key
                        else " with no conflicting values."
                    )
                )

            sem_label = cls.get("semantic_type", "Key")
            subtype = cls.get("contact_subtype")
            det_method = (
                "Potential Key Conflict Check (Grouping / Distinct Record Guard)"
                if grp_dtype == "potential_key_conflict"
                else "Key-Based Phone Normalization Match"
                if subtype == "phone"
                else "Key-Based Email Normalization Match"
                if subtype == "email"
                else f"Key-Based Semantic Match ({sem_label})"
            )

            duplicate_groups.append(
                {
                    "group_id": gid,
                    "duplicate_type": grp_dtype,
                    "row_numbers": sorted(r_nums),
                    "primary_row": primary_row,
                    "redundant_rows": redundant,
                    "matching_columns": [key_col],
                    "matching_values": {key_col: _clean_display_val(work_df.iloc[primary_row - 1][key_col])},
                    "similarity_score": 1.0,
                    "conflicting_columns": conflicting,
                    "distinct_identifier_columns": distinct_guard_hits,
                    "conflict_details": analysis["conflict_details"],
                    "detection_method": det_method,
                    "reason": reason,
                    "recommended_action": rec_action,
                    "available_actions": _build_available_actions(
                        analysis["can_safe_merge"] and not is_potential_conflict,
                        is_exact=False,
                        allow_delete=allow_delete,
                    ),
                    "confidence": 0.65 if is_potential_conflict else (0.88 if not conflicting else 0.72),
                    "requires_manual_review": True,
                    "records": analysis["records"],
                    "merged_preview": analysis["merged_preview"],
                    "can_safe_merge": analysis["can_safe_merge"] and not is_potential_conflict,
                }
            )

        if col_gids:
            col_unique_extra = sorted(set(col_extra_rows))
            key_dup_extra_rows.extend(col_unique_extra)
            affected_row_indices.update(col_unique_extra)
            pct = round((len(col_unique_extra) / total_rows) * 100.0, 2)
            partial_groups.append(
                {
                    "columns": [key_col],
                    "duplicate_count": len(col_unique_extra),
                    "row_numbers": col_unique_extra[:100],
                    "all_involved_rows": sorted(set(col_all_involved))[:100],
                }
            )
            finding_issue_type = "potential_key_conflict" if col_has_conflict_only else "partial_duplicate"
            findings.append(
                {
                    "agent_name": "duplicate",
                    "issue_type": finding_issue_type,
                    "severity": "Low" if col_has_conflict_only else ("High" if pct >= 5.0 else "Medium"),
                    "column_name": key_col,
                    "row_number": col_unique_extra[0] if len(col_unique_extra) == 1 else None,
                    "affected_count": max(1, len(col_unique_extra)),
                    "affected_percentage": pct,
                    "observed_value": f"Key '{key_col}' collisions across {len(col_gids)} group(s)",
                    "score_or_metric": pct,
                    "title": (
                        f"Potential key conflict on '{key_col}' ({len(col_gids)} group{'s' if len(col_gids) != 1 else ''})"
                        if col_has_conflict_only
                        else f"Key duplicates in '{key_col}' ({len(col_gids)} group{'s' if len(col_gids) != 1 else ''})"
                    ),
                    "description": (
                        f"Detected {len(col_gids)} key collision group(s) sharing '{key_col}' across distinct/conflicting records "
                        f"at rows {sorted(set(col_all_involved))[:10]}. Manual review required."
                        if col_has_conflict_only
                        else f"Detected {len(col_gids)} key-based duplicate group(s) sharing normalized '{key_col}' "
                        f"across rows {sorted(set(col_all_involved))[:10]}."
                    ),
                    "recommendation": "Inspect repeated key groups carefully; never delete records with distinct identifiers or conflicting attributes automatically.",
                    "details": {
                        "duplicate_type": "potential_key_conflict" if col_has_conflict_only else "key_based_duplicate",
                        "columns": [key_col],
                        "group_ids": col_gids,
                        "row_numbers": col_unique_extra[:200],
                        "involved_rows": sorted(set(col_all_involved))[:200],
                    },
                }
            )

    # =========================================================================
    # LAYER 3: COMPOSITE-KEY DUPLICATE DETECTION
    # =========================================================================
    has_explicit_composite = bool(
        composite_columns and len([c for c in composite_columns if c in work_df.columns]) >= 2
    )
    composite_candidates = (
        [[c for c in composite_columns if c in work_df.columns]]
        if has_explicit_composite
        else _auto_composite_candidates(work_df, col_classifications)
    )
    composite_group_count = 0
    composite_dup_rows: List[int] = []

    for comp_cols in composite_candidates:
        comp_map: Dict[Tuple[str, ...], List[int]] = {}
        for idx in range(len(work_df)):
            parts = []
            valid_all = True
            for c in comp_cols:
                norm = _normalize_for_column(work_df.iloc[idx][c], col_classifications.get(c))
                if not norm:
                    valid_all = False
                    break
                parts.append(norm)
            if valid_all:
                comp_map.setdefault(tuple(parts), []).append(idx + 1)

        comp_label = " + ".join(comp_cols)
        comp_gids: List[str] = []
        comp_involved: List[int] = []
        comp_extra: List[int] = []

        for key_tuple, r_nums in comp_map.items():
            if len(r_nums) < 2:
                continue
            row_set = frozenset(r_nums)
            if has_explicit_composite:
                if row_set in exact_row_sets:
                    continue
            elif row_set in seen_group_row_sets:
                continue
            seen_group_row_sets.add(row_set)
            _register_pairs(r_nums)
            composite_group_count += 1
            gid = f"COMP-{composite_group_count:03d}"
            comp_gids.append(gid)
            comp_involved.extend(r_nums)

            primary_row = _select_primary_row(work_df, r_nums)
            redundant = [r for r in r_nums if r != primary_row]
            comp_extra.extend(redundant)

            analysis = _inspect_group_conflicts_and_merge(
                work_df, r_nums, primary_row, col_classifications, skip_conflict_cols=set(comp_cols)
            )
            conflicting = analysis["conflicting_columns"]
            rec_action = "manual_review" if conflicting else "merge_records"
            matching_vals = {
                c: _clean_display_val(work_df.iloc[primary_row - 1][c]) for c in comp_cols
            }
            reason = (
                f"Records {', '.join(str(r) for r in r_nums)} match across composite key [{comp_label}] "
                + (
                    f"but contain conflicting values in: {', '.join(conflicting)}. Manual review required."
                    if conflicting
                    else f"with no conflicting fields across remaining columns."
                )
            )

            duplicate_groups.append(
                {
                    "group_id": gid,
                    "duplicate_type": "composite_key_duplicate",
                    "row_numbers": sorted(r_nums),
                    "primary_row": primary_row,
                    "redundant_rows": redundant,
                    "matching_columns": comp_cols,
                    "matching_values": matching_vals,
                    "similarity_score": 1.0,
                    "conflicting_columns": conflicting,
                    "conflict_details": analysis["conflict_details"],
                    "detection_method": f"Composite-Key Normalized Match ({comp_label})",
                    "reason": reason,
                    "recommended_action": rec_action,
                    "available_actions": _build_available_actions(analysis["can_safe_merge"], is_exact=False),
                    "confidence": 0.90 if not conflicting else 0.75,
                    "requires_manual_review": True,
                    "records": analysis["records"],
                    "merged_preview": analysis["merged_preview"],
                    "can_safe_merge": analysis["can_safe_merge"],
                }
            )

        if comp_gids:
            uniq_extra = sorted(set(comp_extra))
            composite_dup_rows.extend(uniq_extra)
            affected_row_indices.update(uniq_extra)
            pct = round((len(uniq_extra) / total_rows) * 100.0, 2)
            findings.append(
                {
                    "agent_name": "duplicate",
                    "issue_type": "composite_key_duplicate",
                    "severity": "Medium",
                    "column_name": comp_label,
                    "row_number": uniq_extra[0] if len(uniq_extra) == 1 else None,
                    "affected_count": len(uniq_extra),
                    "affected_percentage": pct,
                    "observed_value": f"Composite key [{comp_label}]",
                    "score_or_metric": pct,
                    "title": f"Composite-key duplicates on [{comp_label}] ({len(comp_gids)} group{'s' if len(comp_gids) != 1 else ''})",
                    "description": (
                        f"Found {len(comp_gids)} composite-key duplicate group(s) matching across [{comp_label}] "
                        f"at rows {sorted(set(comp_involved))[:10]}."
                    ),
                    "recommendation": "Review grouped records and merge non-conflicting fields or resolve conflicts manually.",
                    "details": {
                        "duplicate_type": "composite_key_duplicate",
                        "columns": comp_cols,
                        "group_ids": comp_gids,
                        "row_numbers": uniq_extra[:200],
                    },
                }
            )

    # =========================================================================
    # LAYER 4: NEAR-DUPLICATE DETECTION (RAPIDFUZZ MULTI-FIELD MATCHING)
    # =========================================================================
    near_group_count = 0
    near_dup_rows: List[int] = []
    near_gids: List[str] = []

    if 2 <= len(work_df) <= 450:
        id_cols = [c for c in cols if col_classifications.get(c, {}).get("semantic_type") == "Identifier (ID)"]
        date_cols = [c for c in cols if col_classifications.get(c, {}).get("semantic_type") == "Date / DateTime"]
        email_cols = [
            c for c in cols
            if col_classifications.get(c, {}).get("semantic_type") == "Email / Phone"
            and col_classifications.get(c, {}).get("contact_subtype") == "email"
        ]
        phone_cols = [
            c for c in cols
            if col_classifications.get(c, {}).get("semantic_type") == "Email / Phone"
            and col_classifications.get(c, {}).get("contact_subtype") == "phone"
        ]
        name_cols = [c for c in cols if set(_tokenize_col(c)) & _NAME_COL_TOKENS and c not in id_cols + email_cols + phone_cols]
        loc_cols = [c for c in cols if set(_tokenize_col(c)) & _LOCATION_COL_TOKENS and c not in id_cols + email_cols + phone_cols]
        other_text_cols = [
            c for c in cols
            if c not in id_cols + date_cols + email_cols + phone_cols + name_cols + loc_cols
            and not _is_non_unique_grouping_column(c, extra_grouping_set)
            and col_classifications.get(c, {}).get("semantic_type") in ("Categorical", "Free-text")
        ]

        entity_text_cols = name_cols + email_cols + phone_cols + loc_cols
        # Allow other high-uniqueness text columns or small-schema text columns (e.g. city typos table)
        for c in other_text_cols:
            if col_classifications.get(c, {}).get("uniqueness_ratio", 0.0) >= 0.45 or len(entity_text_cols) == 0:
                entity_text_cols.append(c)

        # Avoid scanning generic low-cardinality category-only tables where dates/numbers define separate events
        has_entity_context = bool(name_cols or email_cols or phone_cols or loc_cols)
        compare_cols = entity_text_cols if has_entity_context else [
            c for c in entity_text_cols if len(work_df) <= 50 and not date_cols
        ]
        distinct_path_cols = [c for c in cols if c not in id_cols and _is_distinct_path_or_id_column(c)]

        if compare_cols:
            adj: Dict[int, Set[int]] = {}
            pair_evidence: Dict[Tuple[int, int], Dict[str, Any]] = {}
            n = len(work_df)

            for i in range(n):
                for j in range(i + 1, n):
                    r1, r2 = i + 1, j + 1
                    if (r1, r2) in seen_row_pairs:
                        continue

                    row_a = work_df.iloc[i]
                    row_b = work_df.iloc[j]

                    # Hard guard 1: differing non-empty IDs or distinct file paths -> never merge/group as near-duplicate
                    id_conflict = False
                    for ic in id_cols + distinct_path_cols:
                        na = _normalize_for_column(row_a[ic], col_classifications.get(ic))
                        nb = _normalize_for_column(row_b[ic], col_classifications.get(ic))
                        if na and nb and na != nb:
                            id_conflict = True
                            break
                    if id_conflict:
                        continue

                    # Hard guard 2: differing non-empty emails or phones -> distinct people!
                    contact_conflict = False
                    for cc in email_cols + phone_cols:
                        va, vb = row_a[cc], row_b[cc]
                        if not _is_empty_val(va) and not _is_empty_val(vb):
                            if _text_similarity(va, vb, col_classifications.get(cc)) < threshold:
                                contact_conflict = True
                                break
                    if contact_conflict:
                        continue

                    # Score every compared field
                    field_sims: Dict[str, float] = {}
                    fuzzy_hits: List[str] = []
                    strong_hits: List[str] = []
                    non_name_strong_or_match: List[str] = []
                    name_only_hit = False
                    disagreed_fields: List[str] = []

                    for c in compare_cols:
                        va, vb = row_a[c], row_b[c]
                        if _is_empty_val(va) or _is_empty_val(vb):
                            continue
                        sim = _text_similarity(va, vb, col_classifications.get(c))
                        field_sims[c] = sim
                        raw_diff = str(va).strip() != str(vb).strip()
                        if sim >= threshold:
                            strong_hits.append(c)
                            if raw_diff or sim < 1.0:
                                fuzzy_hits.append(c)
                            if c not in name_cols:
                                non_name_strong_or_match.append(c)
                        else:
                            disagreed_fields.append(c)

                    if not strong_hits or not fuzzy_hits:
                        continue

                    # Multi-field corroboration rules:
                    # 1. Never match solely on similar names when other entity fields differ or lack corroboration!
                    only_name_matched = set(strong_hits).issubset(set(name_cols))
                    if only_name_matched:
                        other_populated = [
                            c for c in (email_cols + phone_cols + loc_cols + other_text_cols + date_cols)
                            if not _is_empty_val(row_a[c]) and not _is_empty_val(row_b[c])
                        ]
                        # If other fields exist (e.g. email/phone/city/address) and NONE matched -> distinct people!
                        if other_populated:
                            continue

                    # 2. If non-name location/text fields conflict strongly while only 1 weak match exists, skip
                    if disagreed_fields and len(strong_hits) < 2 and not any(c in email_cols + phone_cols for c in strong_hits):
                        continue

                    avg_sim = round(sum(field_sims[c] for c in strong_hits) / len(strong_hits), 4)
                    adj.setdefault(r1, set()).add(r2)
                    adj.setdefault(r2, set()).add(r1)
                    pair_evidence[(r1, r2)] = {
                        "field_sims": field_sims,
                        "strong_hits": strong_hits,
                        "fuzzy_hits": fuzzy_hits,
                        "similarity_score": avg_sim,
                    }

            # Connected components for multi-record fuzzy clusters
            visited: Set[int] = set()
            for start_r in sorted(adj.keys()):
                if start_r in visited:
                    continue
                comp: Set[int] = set()
                stack = [start_r]
                while stack:
                    cur = stack.pop()
                    if cur in visited:
                        continue
                    visited.add(cur)
                    comp.add(cur)
                    stack.extend(adj.get(cur, set()) - visited)

                if len(comp) < 2:
                    continue
                r_nums = sorted(comp)
                row_set = frozenset(r_nums)
                if row_set in seen_group_row_sets:
                    continue
                seen_group_row_sets.add(row_set)
                near_group_count += 1
                gid = f"NEAR-{near_group_count:03d}"
                near_gids.append(gid)

                primary_row = _select_primary_row(work_df, r_nums)
                redundant = [r for r in r_nums if r != primary_row]
                near_dup_rows.extend(redundant)
                affected_row_indices.update(redundant)

                # Aggregate pair evidence across component
                matched_cols_set: List[str] = []
                sim_scores: List[float] = []
                for idx_a in range(len(r_nums)):
                    for idx_b in range(idx_a + 1, len(r_nums)):
                        pe = pair_evidence.get((r_nums[idx_a], r_nums[idx_b]))
                        if pe:
                            sim_scores.append(pe["similarity_score"])
                            for c in pe["strong_hits"]:
                                if c not in matched_cols_set:
                                    matched_cols_set.append(c)

                group_sim = round(min(1.0, sum(sim_scores) / max(1, len(sim_scores))), 4)
                analysis = _inspect_group_conflicts_and_merge(
                    work_df, r_nums, primary_row, col_classifications
                )
                conflicting = analysis["conflicting_columns"]
                matching_vals = {
                    c: _clean_display_val(work_df.iloc[primary_row - 1][c]) for c in matched_cols_set
                }
                reason = (
                    f"Records {', '.join(str(r) for r in r_nums)} show {round(group_sim * 100, 1)}% "
                    f"RapidFuzz similarity across [{', '.join(matched_cols_set)}] after case/whitespace "
                    f"and text normalization."
                    + (
                        f" Conflicting values exist in [{', '.join(conflicting)}]; requires human verification."
                        if conflicting
                        else " Human approval is required before merging or removing fuzzy matches."
                    )
                )

                duplicate_groups.append(
                    {
                        "group_id": gid,
                        "duplicate_type": "near_duplicate",
                        "row_numbers": r_nums,
                        "primary_row": primary_row,
                        "redundant_rows": redundant,
                        "matching_columns": matched_cols_set,
                        "matching_values": matching_vals,
                        "similarity_score": group_sim,
                        "conflicting_columns": conflicting,
                        "conflict_details": analysis["conflict_details"],
                        "detection_method": f"RapidFuzz Multi-Field Fuzzy Matching (threshold={int(threshold * 100)}%)",
                        "reason": reason,
                        "recommended_action": "manual_review",
                        "available_actions": _build_available_actions(analysis["can_safe_merge"], is_exact=False),
                        "confidence": round(min(0.92, group_sim * 0.90), 2),
                        "requires_manual_review": True,
                        "records": analysis["records"],
                        "merged_preview": analysis["merged_preview"],
                        "can_safe_merge": analysis["can_safe_merge"],
                    }
                )

        if near_gids:
            uniq_near = sorted(set(near_dup_rows))
            pct = round((len(uniq_near) / total_rows) * 100.0, 2)
            findings.append(
                {
                    "agent_name": "duplicate",
                    "issue_type": "near_duplicate",
                    "severity": "Medium",
                    "column_name": ", ".join(compare_cols[:3]),
                    "row_number": uniq_near[0] if len(uniq_near) == 1 else None,
                    "affected_count": len(uniq_near),
                    "affected_percentage": pct,
                    "observed_value": f"{len(near_gids)} fuzzy match group(s) via RapidFuzz",
                    "score_or_metric": pct,
                    "title": f"{len(near_gids)} near-duplicate {'group' if len(near_gids) == 1 else 'groups'} detected (fuzzy match)",
                    "description": (
                        f"RapidFuzz detected {len(near_gids)} probable near-duplicate group(s) after normalization "
                        f"across multi-field attributes (threshold {int(threshold * 100)}%)."
                    ),
                    "recommendation": "Review fuzzy match comparisons manually before merging or removing any records.",
                    "details": {
                        "duplicate_type": "near_duplicate",
                        "group_ids": near_gids,
                        "similarity_threshold": threshold,
                        "row_numbers": uniq_near[:200],
                    },
                }
            )

    partial_unique_count = len(set(key_dup_extra_rows))
    partial_pct = round((partial_unique_count / total_rows) * 100.0, 2)
    near_unique_count = len(set(near_dup_rows))
    composite_unique_count = len(set(composite_dup_rows))

    return {
        "exact_duplicate_count": exact_count,
        "exact_duplicate_percentage": exact_pct,
        "exact_duplicate_rows": exact_dup_rows_only[:200],
        "partial_duplicate_count": partial_unique_count,
        "partial_duplicate_percentage": partial_pct,
        "partial_duplicate_groups": partial_groups,
        "key_duplicate_count": key_group_count,
        "near_duplicate_count": near_group_count,
        "composite_duplicate_count": composite_group_count,
        "total_duplicate_groups": len(duplicate_groups),
        "checked_key_columns": candidate_key_cols,
        "auto_detected_key_columns": candidate_key_cols,
        "checked_composite_columns": composite_candidates,
        "similarity_threshold": threshold,
        "duplicate_groups": duplicate_groups,
        "affected_rows": sorted(affected_row_indices),
        "affected_row_count": len(affected_row_indices),
        "findings": findings,
        "summary": (
            f"Detected {len(duplicate_groups)} duplicate group(s): "
            f"{exact_group_count} exact, {key_group_count} key-based, "
            f"{near_group_count} near-duplicate, and {composite_group_count} composite-key."
            if duplicate_groups
            else "No exact, key-based, near, or composite-key duplicates detected."
        ),
    }
