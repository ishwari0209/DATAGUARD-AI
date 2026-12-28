"""
Semantic Column Classification & Data-Type-Aware Missing Value Strategy Engine.

Deterministically classifies every dataset column into a semantic type:
  - Numerical
  - Categorical
  - Date / DateTime
  - Identifier (ID)
  - Email / Phone
  - Boolean
  - Free-text

Selects the most appropriate missing-value remediation strategy per column based on
semantic type, missingness rate, distribution skewness, IQR outliers, grouping
relationships, chronological ordering, and deterministic source recovery.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

SEMANTIC_TYPES = (
    "Numerical",
    "Categorical",
    "Date / DateTime",
    "Identifier (ID)",
    "Email / Phone",
    "Boolean",
    "Free-text",
)

METHOD_LABELS: Dict[str, str] = {
    "mean": "Mean imputation",
    "median": "Median imputation",
    "group_mean": "Group-wise mean imputation",
    "group_median": "Group-wise median imputation",
    "mode": "Mode imputation",
    "group_mode": "Group-wise mode imputation",
    "unknown": "Explicit category ('Unknown')",
    "not_provided": "Explicit placeholder ('Not Provided')",
    "ffill": "Forward fill (chronological)",
    "bfill": "Backward fill (chronological)",
    "source_recovery": "Source-relationship recovery",
    "preserve_missing": "Preserve missing (flag for manual review)",
}

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_PHONE_FORMATTED_RE = re.compile(r"^(?:\+?\d[\d\s\-().]{6,18}\d)$")
_PHONE_DIGITS_RE = re.compile(r"\d")
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_ALPHANUM_ID_RE = re.compile(r"^[A-Za-z]{1,6}[-_#]?\d{1,12}$")
_LEADING_ZERO_CODE_RE = re.compile(r"^0\d{2,15}$")
_PURE_INT_DIGITS_RE = re.compile(r"^\d{1,18}$")
_SCI_NUM_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?[eE][+-]?\d+$")
_UNIT_NUMBER_RE = re.compile(
    r"^[+-]?\d+(?:[.,]\d+)?\s*(?:kg|kgs|g|mg|lb|lbs|oz|cm|mm|m|km|ft|in|yr|yrs|hr|hrs|min|sec|ms|px|mb|gb|tb|usd|eur|inr|gbp)$",
    re.IGNORECASE,
)
_CURRENCY_NUM_RE = re.compile(r"^[$€£₹]\s*[-+]?\d[\d,]*(?:\.\d+)?$")
_DATE_SHAPE_RE = re.compile(
    r"^(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
    r"[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4})"
    r"(?:[T\s]\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
)

_POSTAL_COL_TOKENS = {"zip", "zipcode", "postal", "pincode"}
_POSTAL_COL_HINT_RE = re.compile(
    r"(^|_)(zip|zipcode|zip_code|postal|postal_code|pincode|pin_code)($|_)",
    re.IGNORECASE,
)

_STRONG_ID_TOKENS = {
    "id",
    "uid",
    "uuid",
    "guid",
    "sku",
    "upc",
    "ean",
    "asin",
    "isbn",
    "issn",
    "ssn",
    "vin",
    "iban",
    "bic",
    "mrn",
    "npi",
    "ein",
    "tin",
    "pnr",
    "ticket",
    "serial",
    "passport",
    "license",
    "licence",
    "tracking",
    "invoice",
    "voucher",
    "coupon",
    "badge",
    "folio",
    "policy",
    "claim",
    "postal",
    "postal_code",
    "zip",
    "zipcode",
    "pincode",
    "pin_code",
    "account",
    "acct",
    "txn",
    "transaction",
    "reference",
    "identifier",
    "routing",
    "cabin",
    "account_no",
    "order_no",
    "invoice_no",
}
_GENERIC_REF_TOKENS = {
    "code",
    "key",
    "ref",
    "no",
    "num",
    "number",
    "token",
    "index",
    "seq",
    "batch",
    "lot",
    "bin",
    "seat",
    "gate",
    "flight",
}
_ID_TOKENS = _STRONG_ID_TOKENS | {"code", "key", "ref"}
_PROSE_CODE_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "into",
    "this",
    "that",
    "is",
    "are",
    "was",
    "were",
    "not",
    "none",
    "null",
    "nan",
    "unknown",
    "missing",
    "invalid",
    "error",
    "bad",
    "n/a",
    "na",
    "year",
    "years",
    "month",
    "months",
    "day",
    "days",
    "hour",
    "hours",
    "item",
    "items",
    "unit",
    "units",
    "per",
}
_EMAIL_TOKENS = {"email", "e_mail", "mail", "email_address"}
_PHONE_TOKENS = {"phone", "mobile", "tel", "telephone", "cell", "contact", "fax", "phone_number"}
_DATE_TOKENS = {
    "date",
    "datetime",
    "time",
    "timestamp",
    "ts",
    "dob",
    "created",
    "updated",
    "joined",
    "signup",
    "registered",
    "birth",
    "ordered",
    "shipped",
    "dt",
}
_BOOL_PREFIXES = ("is_", "has_", "can_", "should_", "allow_", "enable_", "flag_")
_BOOL_TOKENS = {"active", "verified", "enabled", "disabled", "approved", "subscribed", "deleted", "valid", "flag"}
_FREETEXT_TOKENS = {
    "note",
    "notes",
    "comment",
    "comments",
    "description",
    "desc",
    "feedback",
    "review",
    "reviews",
    "remark",
    "remarks",
    "bio",
    "summary",
    "message",
    "reason",
    "text",
    "details",
    "address",
}
_OPTIONAL_FREETEXT_TOKENS = {
    "note",
    "notes",
    "comment",
    "comments",
    "description",
    "feedback",
    "review",
    "reviews",
    "remark",
    "remarks",
    "bio",
    "reason",
}
_NUMERIC_MEASURE_TOKENS = {
    "age",
    "amount",
    "price",
    "cost",
    "total",
    "salary",
    "income",
    "revenue",
    "profit",
    "score",
    "rate",
    "ratio",
    "weight",
    "height",
    "width",
    "length",
    "depth",
    "quantity",
    "qty",
    "count",
    "balance",
    "duration",
    "tax",
    "discount",
    "spend",
    "fare",
    "fee",
    "miles",
    "distance",
    "temp",
    "temperature",
    "pct",
    "percent",
    "percentage",
    "margin",
    "bmi",
    "latitude",
    "longitude",
    "lat",
    "lon",
    "lng",
    "volume",
    "area",
    "speed",
    "population",
    "units",
    "items",
    "orders",
    "points",
    "stars",
    "rating",
    "rank",
    "year",
    "years",
    "siblings",
    "parents",
    "children",
}
_BOOL_STR_VALUES = {"true", "false", "yes", "no", "y", "n", "t", "f"}
_BOOL_ALL_TOKENS = _BOOL_STR_VALUES | {"0", "1", "0.0", "1.0"}


def _tokenize_name(col_name: str) -> List[str]:
    """Split snake_case, kebab-case, space-separated, and camelCase identifiers into lowercase tokens."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(col_name))
    parts = re.split(r"[^A-Za-z0-9]+", spaced.lower())
    return [p for p in parts if p]


def is_missing_mask(series: pd.Series) -> pd.Series:
    """Return boolean mask where values are null, NaN, NaT, or empty/whitespace strings."""
    na_mask = series.isna()
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        str_empty = series.fillna("").astype(str).str.strip().eq("")
        str_null_literal = series.fillna("").astype(str).str.strip().str.lower().isin({"nan", "none", "null", "nat"})
        return na_mask | str_empty | str_null_literal
    return na_mask


def _non_missing_strings(series: pd.Series, mask: Optional[pd.Series] = None) -> List[str]:
    if mask is None:
        mask = is_missing_mask(series)
    valid = series[~mask]
    return [str(v).strip() for v in valid.tolist()]


def _parse_numeric_series(series: pd.Series, mask: Optional[pd.Series] = None) -> Tuple[pd.Series, int]:
    """Attempt numeric parsing across numeric or mixed-type object columns."""
    if mask is None:
        mask = is_missing_mask(series)
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        nums = pd.to_numeric(series[~mask], errors="coerce")
        nums = nums[np.isfinite(nums)]
        return nums, int(mask.sum())

    valid = series[~mask]
    if valid.empty:
        return pd.Series(dtype="float64"), 0
    cleaned = (
        valid.astype(str)
        .str.strip()
        .str.replace(",", "", regex=False)
    )
    nums = pd.to_numeric(cleaned, errors="coerce")
    valid_nums = nums[nums.notna() & np.isfinite(nums)]
    non_numeric_count = int(len(valid) - len(valid_nums))
    return valid_nums, non_numeric_count


def is_structured_identifier_value(val: str) -> bool:
    """
    Domain-independent recognizer for structured alphanumeric / punctuation-delimited
    identifiers, tickets, product codes, tracking numbers, and postal codes.
    Excludes calendar dates, emails, phone numbers, scientific floats, and prose.
    """
    s = str(val or "").strip()
    if not s or len(s) < 2 or len(s) > 42:
        return False
    if any(ch in s for ch in ("?", "!", ";", ",")):
        return False
    if _EMAIL_RE.match(s) or _DATE_SHAPE_RE.match(s) or _SCI_NUM_RE.match(s) or _CURRENCY_NUM_RE.match(s):
        return False
    if _UNIT_NUMBER_RE.match(s):
        return False

    has_letter = bool(re.search(r"[A-Za-z]", s))
    has_digit = bool(re.search(r"\d", s))
    if not (has_letter and has_digit):
        return False

    # Purely numeric formatting with surrounding phone punctuation without letters already fails has_letter.
    tokens = s.split()
    if len(tokens) > 4:
        return False
    if len(tokens) == 1:
        return bool(re.fullmatch(r"[A-Za-z0-9._/\-#:]+", s))

    # Multi-token compact code (e.g. "PC 17599", "A/5 21171", "STON/O 2. 3101282", "SW1A 1AA", "B96 B98")
    for tok in tokens:
        if len(tok) > 16 or not re.fullmatch(r"[A-Za-z0-9._/\-#:]+", tok):
            return False
        if tok.lower() in _PROSE_CODE_STOPWORDS:
            return False
        if tok.isalpha() and tok.islower() and len(tok) > 3:
            # Lowercase multi-letter words inside multi-token phrases indicate text rather than codes
            return False
    return True


def _is_integer_valued_series(series: pd.Series) -> bool:
    if series.empty:
        return False
    arr = series.dropna().to_numpy(dtype=float)
    if arr.size == 0:
        return False
    return bool(np.all(np.isfinite(arr) & (arr == np.floor(arr))))


def _format_num(val: float) -> str:
    if pd.isna(val) or not np.isfinite(val):
        return "0"
    rounded = round(float(val), 4)
    if float(rounded).is_integer():
        return str(int(rounded))
    return str(round(float(val), 2))


def classify_column(df: pd.DataFrame, col_name: str) -> Dict[str, Any]:
    """
    Classify a column into one of the 7 semantic types using multiple domain-independent
    signals: column name tokens, Pandas dtype, value format/patterns, numeric parseability,
    cardinality/uniqueness, leading-zero preservation, and text characteristics.
    Returns backward-compatible metadata plus confidence, ambiguity, and signal diagnostics.
    """
    series = df[col_name]
    mask = is_missing_mask(series)
    total_rows = int(len(series))
    missing_count = int(mask.sum())
    valid_count = max(0, total_rows - missing_count)
    tokens = _tokenize_name(col_name)
    token_set = set(tokens)
    col_lower = str(col_name).strip().lower()

    str_vals = _non_missing_strings(series, mask)
    nunique = len(set(str_vals)) if str_vals else 0
    uniqueness_ratio = round(nunique / max(1, valid_count), 4) if valid_count > 0 else 0.0

    is_native_numeric = bool(pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series))
    is_object_or_str = bool(pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series))
    has_measure_name = bool(token_set & _NUMERIC_MEASURE_TOKENS)
    has_postal_name = bool(_POSTAL_COL_HINT_RE.search(col_lower) or (token_set & _POSTAL_COL_TOKENS))
    has_strong_id_name = bool(
        col_lower == "id"
        or col_lower.endswith("_id")
        or (col_lower.endswith("id") and len(tokens) >= 1 and tokens[-1] == "id")
        or (token_set & _STRONG_ID_TOKENS)
    )
    has_generic_ref_name = bool(token_set & _GENERIC_REF_TOKENS)
    has_id_name = has_strong_id_name or has_generic_ref_name

    def _result(
        sem_type: str,
        reason: str,
        *,
        is_mixed_type: bool = False,
        confidence: float = 0.90,
        is_ambiguous: bool = False,
        ambiguity_reason: Optional[str] = None,
        candidate_types: Optional[List[str]] = None,
        signals: Optional[Dict[str, Any]] = None,
        contact_subtype: Optional[str] = None,
        identifier_subtype: Optional[str] = None,
        non_numeric_count: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "column": col_name,
            "semantic_type": sem_type,
            "pandas_dtype": str(series.dtype),
            "valid_count": valid_count,
            "nunique": nunique,
            "uniqueness_ratio": uniqueness_ratio,
            "is_mixed_type": is_mixed_type,
            "confidence": round(float(confidence), 2),
            "is_ambiguous": bool(is_ambiguous),
            "ambiguity_reason": ambiguity_reason,
            "candidate_types": candidate_types or [sem_type],
            "classification_signals": signals or {},
            "classification_reason": reason,
        }
        if contact_subtype is not None:
            payload["contact_subtype"] = contact_subtype
        if identifier_subtype is not None:
            payload["identifier_subtype"] = identifier_subtype
        if non_numeric_count is not None:
            payload["non_numeric_count"] = non_numeric_count
        return payload

    # 1. Handle 100% missing columns deterministically from dtype & column name
    if valid_count == 0:
        if pd.api.types.is_datetime64_any_dtype(series) or bool(token_set & _DATE_TOKENS):
            return _result(
                "Date / DateTime",
                "Column dtype/name indicates temporal data (100% missing).",
                confidence=0.82,
            )
        if token_set & (_EMAIL_TOKENS | _PHONE_TOKENS):
            return _result(
                "Email / Phone",
                "Column name indicates contact information (100% missing).",
                confidence=0.82,
            )
        if has_postal_name or has_strong_id_name or (has_generic_ref_name and not has_measure_name):
            return _result(
                "Identifier (ID)",
                "Column name indicates record/reference identifier (100% missing).",
                confidence=0.80 if has_strong_id_name else 0.65,
                is_ambiguous=not has_strong_id_name,
                identifier_subtype="postal_code" if has_postal_name else None,
            )
        if (
            pd.api.types.is_bool_dtype(series)
            or col_lower.startswith(_BOOL_PREFIXES)
            or bool(token_set & _BOOL_TOKENS)
        ):
            return _result(
                "Boolean",
                "Column dtype/name indicates boolean flag (100% missing).",
                confidence=0.82,
            )
        if token_set & _FREETEXT_TOKENS:
            return _result(
                "Free-text",
                "Column name indicates descriptive free-text field (100% missing).",
                confidence=0.80,
            )
        if is_native_numeric or has_measure_name:
            return _result(
                "Numerical",
                "Column dtype/name indicates numerical measurement (100% missing).",
                confidence=0.82,
            )
        return _result(
            "Categorical",
            "Column has 100% missing values; defaulted to Categorical pending non-null data.",
            confidence=0.50,
            is_ambiguous=True,
            ambiguity_reason="100% missing values with generic column name; semantic type cannot be verified from data.",
            candidate_types=["Categorical", "Free-text", "Numerical"],
        )

    # 2. Email / Phone detection (exclude date-formatted and letter+digit code strings from phone pattern matching)
    email_hits = sum(1 for v in str_vals if _EMAIL_RE.match(v))
    phone_hits = 0
    for v in str_vals:
        if _DATE_SHAPE_RE.match(v):
            continue
        if re.search(r"[A-Za-z]", v):
            continue
        digits = _PHONE_DIGITS_RE.findall(v)
        has_phone_sep = any(ch in v for ch in ("+", "-", "(", ")"))
        if _PHONE_FORMATTED_RE.match(v) and 7 <= len(digits) <= 15 and (has_phone_sep or bool(token_set & _PHONE_TOKENS)):
            phone_hits += 1
        elif bool(token_set & _PHONE_TOKENS) and 7 <= len(digits) <= 15 and not _EMAIL_RE.match(v):
            phone_hits += 1

    email_ratio = email_hits / valid_count
    phone_ratio = phone_hits / valid_count
    if email_ratio >= 0.6 or (bool(token_set & _EMAIL_TOKENS) and email_ratio >= 0.3):
        return _result(
            "Email / Phone",
            f"{email_hits}/{valid_count} valid value(s) match email format.",
            contact_subtype="email",
            is_mixed_type=email_hits < valid_count,
            confidence=min(0.99, 0.72 + 0.27 * email_ratio),
            signals={"email_ratio": round(email_ratio, 3)},
        )
    if phone_ratio >= 0.6 or (bool(token_set & _PHONE_TOKENS) and phone_ratio >= 0.3):
        return _result(
            "Email / Phone",
            f"{phone_hits}/{valid_count} valid value(s) match phone number patterns.",
            contact_subtype="phone",
            is_mixed_type=phone_hits < valid_count,
            confidence=min(0.98, 0.70 + 0.28 * phone_ratio),
            signals={"phone_ratio": round(phone_ratio, 3)},
        )

    # 3. Date / DateTime detection
    if pd.api.types.is_datetime64_any_dtype(series):
        return _result(
            "Date / DateTime",
            "Pandas datetime64 dtype detected.",
            confidence=0.99,
            signals={"pandas_datetime": True},
        )

    date_pattern_hits = sum(1 for v in str_vals if _DATE_SHAPE_RE.match(v))
    if (
        (date_pattern_hits / valid_count >= 0.6)
        or (bool(token_set & _DATE_TOKENS) and date_pattern_hits > 0)
    ) and not has_strong_id_name:
        parsed_dates = pd.to_datetime(pd.Series(str_vals), errors="coerce", format="mixed", utc=True)
        parsed_ratio = float(parsed_dates.notna().sum()) / valid_count
        if parsed_ratio >= 0.55:
            return _result(
                "Date / DateTime",
                f"{int(parsed_dates.notna().sum())}/{valid_count} values parse as dates/timestamps.",
                is_mixed_type=int(parsed_dates.notna().sum()) < valid_count,
                confidence=min(0.98, 0.65 + 0.33 * parsed_ratio),
                signals={"date_pattern_ratio": round(date_pattern_hits / valid_count, 3), "date_parse_ratio": round(parsed_ratio, 3)},
            )

    # 4. Boolean detection
    lower_set = {v.lower() for v in str_vals}
    has_bool_name = col_lower.startswith(_BOOL_PREFIXES) or bool(token_set & _BOOL_TOKENS)
    if (
        pd.api.types.is_bool_dtype(series)
        or (lower_set.issubset(_BOOL_STR_VALUES) and len(lower_set) <= 2)
        or (has_bool_name and lower_set.issubset(_BOOL_ALL_TOKENS) and len(lower_set) <= 2)
    ):
        return _result(
            "Boolean",
            f"Binary boolean domain detected ({sorted(lower_set)}).",
            confidence=0.96,
            signals={"boolean_domain": sorted(lower_set)},
        )

    # 5. Multi-signal pattern & numeric parseability analysis
    uuid_hits = sum(1 for v in str_vals if _UUID_RE.match(v))
    alnum_code_hits = sum(1 for v in str_vals if is_structured_identifier_value(v))
    leading_zero_hits = sum(1 for v in str_vals if _LEADING_ZERO_CODE_RE.match(v))
    parsed_nums, non_numeric_cnt = _parse_numeric_series(series, mask)
    numeric_ratio = len(parsed_nums) / max(1, valid_count)
    is_integer_like = (
        len(parsed_nums) == valid_count
        and valid_count > 0
        and bool(((parsed_nums % 1) == 0).all())
    )
    has_decimal_fraction = len(parsed_nums) > 0 and bool(((parsed_nums % 1) != 0).any())

    non_num_code_hits = 0
    if is_object_or_str and non_numeric_cnt > 0:
        for v in str_vals:
            v_clean = v.replace(",", "")
            if pd.isna(pd.to_numeric(v_clean, errors="coerce")) and is_structured_identifier_value(v):
                non_num_code_hits += 1
    code_among_non_num_ratio = non_num_code_hits / max(1, non_numeric_cnt)

    uuid_ratio = uuid_hits / valid_count
    alnum_code_ratio = alnum_code_hits / valid_count
    leading_zero_ratio = leading_zero_hits / valid_count

    base_signals = {
        "numeric_parse_ratio": round(numeric_ratio, 3),
        "uuid_ratio": round(uuid_ratio, 3),
        "alphanumeric_code_ratio": round(alnum_code_ratio, 3),
        "leading_zero_ratio": round(leading_zero_ratio, 3),
        "code_among_non_numeric_ratio": round(code_among_non_num_ratio, 3),
        "uniqueness_ratio": uniqueness_ratio,
        "has_id_name": has_id_name,
        "has_measure_name": has_measure_name,
    }

    # 5a. Postal / ZIP Code columns (must not be treated as numeric measures even when numeric digits)
    avg_char_len = sum(len(v) for v in str_vals) / max(1, len(str_vals))
    avg_word_count = sum(len(v.split()) for v in str_vals) / max(1, len(str_vals))
    if has_postal_name and avg_char_len <= 16 and not has_decimal_fraction:
        return _result(
            "Identifier (ID)",
            f"Postal/ZIP code field '{col_name}' classified as Identifier (preserving leading zeros and alphanumeric formats).",
            identifier_subtype="postal_code",
            confidence=0.93,
            signals=base_signals,
        )

    # 5b. UUID & High-Proportion Structured Alphanumeric Identifiers
    if uuid_ratio >= 0.6:
        return _result(
            "Identifier (ID)",
            f"{uuid_hits}/{valid_count} value(s) match UUID identifier syntax.",
            identifier_subtype="uuid",
            confidence=0.98,
            signals=base_signals,
        )

    if alnum_code_ratio >= 0.50:
        if uniqueness_ratio >= 0.40 or has_strong_id_name or valid_count <= 4:
            ambig = uniqueness_ratio < 0.45 and not has_strong_id_name
            return _result(
                "Identifier (ID)",
                f"{alnum_code_hits}/{valid_count} value(s) match structured alphanumeric identifier patterns.",
                identifier_subtype="alphanumeric_code",
                confidence=0.90 if not ambig else 0.72,
                is_ambiguous=ambig,
                ambiguity_reason=(
                    "Structured alphanumeric codes repeat moderately across rows without an explicit primary ID name."
                    if ambig
                    else None
                ),
                candidate_types=["Identifier (ID)", "Categorical"] if ambig else ["Identifier (ID)"],
                signals=base_signals,
            )
        return _result(
            "Categorical",
            f"Discrete repeated alphanumeric category/bin codes ({nunique} unique across {valid_count} rows).",
            confidence=0.82,
            candidate_types=["Categorical", "Identifier (ID)"],
            signals=base_signals,
        )

    # 5c. Leading-Zero Code Protection (never coerce strings like "00421", "02138" into floats/ints)
    if is_object_or_str and (leading_zero_ratio >= 0.15 or (leading_zero_hits >= 2 and not has_decimal_fraction)):
        return _result(
            "Identifier (ID)",
            (
                f"Detected {leading_zero_hits} leading-zero code(s) in '{col_name}'; "
                "classified as Identifier (ID) to preserve leading zeros and prevent numeric validation errors."
            ),
            identifier_subtype="leading_zero_code",
            confidence=0.91 if not has_measure_name else 0.68,
            is_ambiguous=has_measure_name,
            ambiguity_reason=(
                f"Column '{col_name}' mixes a numeric-measure name with leading-zero codes."
                if has_measure_name
                else None
            ),
            candidate_types=["Identifier (ID)", "Categorical"] if has_measure_name else ["Identifier (ID)"],
            signals=base_signals,
        )

    # 5d. Mixed Digit-Strings + Structured Alphanumeric Codes (critical prevention against unsafe Numerical classification!)
    if (
        is_object_or_str
        and not has_measure_name
        and (
            (alnum_code_hits >= 1 and code_among_non_num_ratio >= 0.50 and not has_decimal_fraction)
            or (alnum_code_ratio >= 0.15 and not has_decimal_fraction)
        )
    ):
        is_id_likely = uniqueness_ratio >= 0.35 or has_id_name or valid_count <= 5
        ambig = not has_strong_id_name and uniqueness_ratio < 0.50
        chosen_type = "Identifier (ID)" if is_id_likely else "Categorical"
        return _result(
            chosen_type,
            (
                f"Column '{col_name}' mixes numeric tokens with structured alphanumeric codes "
                f"({alnum_code_hits}/{valid_count}); treated as {chosen_type} rather than Numerical to avoid false numeric errors."
            ),
            identifier_subtype="alphanumeric_code" if is_id_likely else None,
            confidence=0.84 if not ambig else 0.64,
            is_ambiguous=ambig,
            ambiguity_reason=(
                f"Generic/mixed code column '{col_name}' contains both digit strings and alphanumeric codes with moderate repetition."
                if ambig
                else None
            ),
            candidate_types=["Identifier (ID)", "Categorical"] if is_id_likely else ["Categorical", "Identifier (ID)"],
            signals=base_signals,
        )

    # 5e. Explicit Identifier Column Name (strong tokens or generic ref tokens with unique/integer codes)
    if (has_strong_id_name and not has_measure_name) and (
        is_integer_like or alnum_code_hits > 0 or uniqueness_ratio >= 0.35 or is_object_or_str
    ):
        ambig = not is_integer_like and alnum_code_hits == 0 and uniqueness_ratio < 0.45
        return _result(
            "Identifier (ID)",
            (
                f"Column name '{col_name}' indicates an identifier with "
                f"{round(uniqueness_ratio * 100, 1)}% unique values (not treated as numerical measurement)."
            ),
            identifier_subtype="numeric_id" if is_integer_like else None,
            is_mixed_type=False if alnum_code_hits > 0 else (non_numeric_cnt > 0 and not is_integer_like),
            confidence=0.92 if not ambig else 0.66,
            is_ambiguous=ambig,
            ambiguity_reason=("Identifier-named column has non-integer mixed text with low uniqueness." if ambig else None),
            signals=base_signals,
        )

    if has_generic_ref_name and not has_measure_name and not has_decimal_fraction and (
        uniqueness_ratio >= 0.65 or alnum_code_hits > 0 or leading_zero_hits > 0
    ):
        return _result(
            "Identifier (ID)",
            f"Reference/code column '{col_name}' with {round(uniqueness_ratio * 100, 1)}% unique code values.",
            identifier_subtype="alphanumeric_code" if alnum_code_hits > 0 else "numeric_id",
            confidence=0.82 if uniqueness_ratio >= 0.75 else 0.68,
            is_ambiguous=uniqueness_ratio < 0.75,
            ambiguity_reason=(
                f"Generic reference column '{col_name}' could represent an identifier or discrete code."
                if uniqueness_ratio < 0.75
                else None
            ),
            candidate_types=["Identifier (ID)", "Categorical"],
            signals=base_signals,
        )

    # 6. Numerical detection (native numeric OR object column with genuine numeric parseability & non-code values)
    min_obj_numeric_ratio = 0.60 if has_measure_name else 0.70
    if is_native_numeric or (numeric_ratio >= min_obj_numeric_ratio and len(parsed_nums) >= 2):
        # Heuristic check for unnamed sequential integer IDs (>=10 rows, 100% unique monotonic step +1)
        if (
            is_integer_like
            and valid_count >= 10
            and uniqueness_ratio == 1.0
            and not has_measure_name
            and bool((parsed_nums.diff().dropna() == 1).all())
            and col_lower in {"index", "row_num", "rownum", "seq", "serial", "pk"}
        ):
            return _result(
                "Identifier (ID)",
                "Strictly sequential unique integer key detected.",
                identifier_subtype="sequential_key",
                confidence=0.94,
                signals=base_signals,
            )

        is_mixed = non_numeric_cnt > 0 or pd.api.types.is_object_dtype(series)
        ambig_num = bool(is_object_or_str and not has_measure_name and non_numeric_cnt > 0 and numeric_ratio < 0.85)
        conf_num = (
            0.96
            if (is_native_numeric and non_numeric_cnt == 0)
            else (0.64 if ambig_num else round(0.74 + 0.22 * numeric_ratio, 2))
        )
        reason = (
            f"Mixed-type column with {len(parsed_nums)}/{valid_count} valid numerical values "
            f"({non_numeric_cnt} non-numeric entries ignored in numeric statistics)."
            if non_numeric_cnt > 0
            else f"Numerical measurement column ({len(parsed_nums)} finite values, dtype={series.dtype})."
        )
        return _result(
            "Numerical",
            reason,
            is_mixed_type=is_mixed,
            non_numeric_count=non_numeric_cnt,
            confidence=conf_num,
            is_ambiguous=ambig_num,
            ambiguity_reason=(
                f"Object column '{col_name}' mixes numeric strings ({len(parsed_nums)}/{valid_count}) with non-numeric text under a generic name."
                if ambig_num
                else None
            ),
            candidate_types=["Numerical", "Categorical"] if ambig_num else ["Numerical"],
            signals=base_signals,
        )

    # Guard for borderline partially-numeric generic columns (e.g. 40%-69% numbers under ambiguous column name):
    # Never force unsafe Numerical classification!
    if is_object_or_str and 0.40 <= numeric_ratio < min_obj_numeric_ratio and not has_measure_name:
        return _result(
            "Categorical",
            (
                f"Ambiguous mixed column '{col_name}': only {len(parsed_nums)}/{valid_count} ({round(numeric_ratio * 100, 1)}%) "
                "values are numeric. Left as Categorical with manual review rather than forcing Numerical validation."
            ),
            is_mixed_type=len(parsed_nums) > 0,
            confidence=0.52,
            is_ambiguous=True,
            ambiguity_reason=(
                f"Borderline numeric parseability ({round(numeric_ratio * 100, 1)}%) without numerical measure hints; "
                "manual confirmation needed before treating as Numerical."
            ),
            candidate_types=["Categorical", "Numerical", "Identifier (ID)"],
            signals=base_signals,
        )

    # 7. Free-text vs Categorical
    has_freetext_name = bool(token_set & _FREETEXT_TOKENS)
    if (
        avg_char_len >= 35
        or avg_word_count >= 4.5
        or (has_freetext_name and (avg_char_len >= 12 or uniqueness_ratio >= 0.5))
        or (valid_count >= 5 and uniqueness_ratio >= 0.85 and avg_char_len >= 18)
    ):
        return _result(
            "Free-text",
            (
                f"Text field with average length {round(avg_char_len, 1)} chars "
                f"({round(avg_word_count, 1)} words) and {round(uniqueness_ratio * 100, 1)}% unique entries."
            ),
            is_mixed_type=non_numeric_cnt > 0 and len(parsed_nums) > 0,
            confidence=0.88,
            signals={**base_signals, "avg_char_len": round(avg_char_len, 1), "avg_word_count": round(avg_word_count, 1)},
        )

    return _result(
        "Categorical",
        f"Discrete category column with {nunique} unique value(s) across {valid_count} valid rows.",
        is_mixed_type=len(parsed_nums) > 0 and len(parsed_nums) < valid_count,
        confidence=0.84 if nunique <= max(12, int(0.5 * valid_count)) else 0.72,
        signals={**base_signals, "avg_char_len": round(avg_char_len, 1), "avg_word_count": round(avg_word_count, 1)},
    )


def classify_all_columns(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Classify every column in the dataframe and return mapping col_name -> metadata."""
    return {str(col): classify_column(df, str(col)) for col in df.columns}


def _compute_numeric_distribution_stats(nums: pd.Series) -> Dict[str, Any]:
    """Compute distribution center, spread, skewness, and IQR outlier metrics."""
    if nums.empty:
        return {"valid_count": 0}
    mean_v = float(nums.mean())
    median_v = float(nums.median())
    std_v = float(nums.std(ddof=1)) if len(nums) > 1 else 0.0
    q1 = float(nums.quantile(0.25))
    q3 = float(nums.quantile(0.75))
    iqr = float(q3 - q1)
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    outliers = nums[(nums < lower_fence) | (nums > upper_fence)]
    skew = float(nums.skew()) if len(nums) >= 3 and std_v > 0 else 0.0
    if pd.isna(skew) or not np.isfinite(skew):
        skew = 0.0
    return {
        "valid_count": int(len(nums)),
        "mean": round(mean_v, 4),
        "median": round(median_v, 4),
        "std": round(std_v, 4),
        "min": round(float(nums.min()), 4),
        "max": round(float(nums.max()), 4),
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "skewness": round(skew, 4),
        "outlier_count": int(len(outliers)),
        "outlier_values": [round(float(v), 4) for v in outliers.tolist()[:8]],
    }


def _find_best_numeric_group_column(
    df: pd.DataFrame,
    target_col: str,
    missing_mask: pd.Series,
    col_classifications: Dict[str, Dict[str, Any]],
    parsed_target_nums: pd.Series,
    excluded_indices: Optional[Set[int]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Identify a meaningful categorical/boolean grouping column that reduces
    within-group numeric variance by >= 25% and covers missing rows.
    """
    valid_mask = pd.Series(False, index=df.index)
    valid_mask.loc[parsed_target_nums.index] = True
    if excluded_indices:
        valid_mask = valid_mask & ~df.index.isin(excluded_indices)
    valid_indices = valid_mask[valid_mask].index
    if len(valid_indices) < 4:
        return None

    total_var = float(parsed_target_nums.loc[valid_indices].var(ddof=0))
    if total_var <= 1e-12:
        return None

    missing_indices = missing_mask[missing_mask].index
    best_candidate: Optional[Dict[str, Any]] = None
    best_score = 0.0

    for other_col, cls_info in col_classifications.items():
        if other_col == target_col:
            continue
        if cls_info["semantic_type"] not in ("Categorical", "Boolean"):
            continue

        group_series = df[other_col]
        group_missing = is_missing_mask(group_series)
        usable_valid = valid_indices[~group_missing.loc[valid_indices]]
        if len(usable_valid) < 4:
            continue

        group_labels_valid = group_series.loc[usable_valid].astype(str).str.strip()
        nunique_groups = group_labels_valid.nunique()
        if nunique_groups < 2 or nunique_groups > min(12, max(2, len(usable_valid) // 2)):
            continue

        grouped = (
            pd.DataFrame(
                {
                    "grp": group_labels_valid.values,
                    "val": parsed_target_nums.loc[usable_valid].astype(float).values,
                }
            )
            .groupby("grp")["val"]
        )

        # Require at least 2 observations in >= 2 groups
        group_sizes = grouped.size()
        if int((group_sizes >= 2).sum()) < 2:
            continue

        weighted_within_var = 0.0
        total_grouped_n = int(len(usable_valid))
        group_medians: Dict[str, float] = {}
        group_means: Dict[str, float] = {}
        for grp_key, grp_vals in grouped:
            n_g = len(grp_vals)
            var_g = float(grp_vals.var(ddof=0)) if n_g > 1 else 0.0
            weighted_within_var += (n_g / total_grouped_n) * var_g
            group_medians[str(grp_key)] = round(float(grp_vals.median()), 4)
            group_means[str(grp_key)] = round(float(grp_vals.mean()), 4)

        variance_reduction = max(0.0, 1.0 - (weighted_within_var / total_var))
        if variance_reduction < 0.25:
            continue

        # Check coverage of missing rows
        covered = 0
        for m_idx in missing_indices:
            if not group_missing.loc[m_idx]:
                lbl = str(group_series.loc[m_idx]).strip()
                if lbl in group_medians:
                    covered += 1
        if len(missing_indices) > 0 and covered == 0:
            continue

        if variance_reduction > best_score:
            best_score = variance_reduction
            best_candidate = {
                "group_column": other_col,
                "variance_reduction_pct": round(variance_reduction * 100.0, 1),
                "group_medians": group_medians,
                "group_means": group_means,
                "group_sizes": {str(k): int(v) for k, v in group_sizes.items()},
                "covered_missing_rows": covered,
            }

    return best_candidate


def _find_best_categorical_group_column(
    df: pd.DataFrame,
    target_col: str,
    missing_mask: pd.Series,
    col_classifications: Dict[str, Dict[str, Any]],
    global_mode_share: float,
    excluded_indices: Optional[Set[int]] = None,
) -> Optional[Dict[str, Any]]:
    """Find a grouping column whose conditional mode purity significantly beats global mode."""
    target_missing = is_missing_mask(df[target_col])
    valid_mask = ~target_missing
    if excluded_indices:
        valid_mask = valid_mask & ~df.index.isin(excluded_indices)
    valid_indices = valid_mask[valid_mask].index
    if len(valid_indices) < 4:
        return None

    missing_indices = missing_mask[missing_mask].index
    best_candidate: Optional[Dict[str, Any]] = None
    best_purity = 0.0

    for other_col, cls_info in col_classifications.items():
        if other_col == target_col:
            continue
        if cls_info["semantic_type"] not in ("Categorical", "Boolean"):
            continue
        group_series = df[other_col]
        group_missing = is_missing_mask(group_series)
        usable_valid = valid_indices[~group_missing.loc[valid_indices]]
        if len(usable_valid) < 4:
            continue

        tmp = pd.DataFrame(
            {
                "grp": group_series.loc[usable_valid].astype(str).str.strip().values,
                "val": df[target_col].loc[usable_valid].astype(str).str.strip().values,
            }
        )
        nunique_groups = tmp["grp"].nunique()
        if nunique_groups < 2 or nunique_groups > min(12, max(2, len(usable_valid) // 2)):
            continue

        group_modes: Dict[str, str] = {}
        correct_in_groups = 0
        eligible_groups = 0
        for grp_key, sub in tmp.groupby("grp"):
            vc = sub["val"].value_counts()
            top_val = str(vc.index[0])
            top_cnt = int(vc.iloc[0])
            group_modes[str(grp_key)] = top_val
            correct_in_groups += top_cnt
            if len(sub) >= 2:
                eligible_groups += 1

        if eligible_groups < 2:
            continue

        cond_purity = correct_in_groups / max(1, len(tmp))
        if cond_purity < max(0.65, global_mode_share + 0.15):
            continue

        covered = 0
        for m_idx in missing_indices:
            if not group_missing.loc[m_idx]:
                lbl = str(group_series.loc[m_idx]).strip()
                if lbl in group_modes:
                    covered += 1
        if len(missing_indices) > 0 and covered == 0:
            continue

        if cond_purity > best_purity:
            best_purity = cond_purity
            best_candidate = {
                "group_column": other_col,
                "conditional_purity_pct": round(cond_purity * 100.0, 1),
                "group_modes": group_modes,
                "covered_missing_rows": covered,
            }

    return best_candidate


def _check_chronological_order(df: pd.DataFrame, col_name: str, missing_mask: pd.Series) -> Dict[str, Any]:
    """Check whether non-missing dates follow monotonic chronological order."""
    valid_series = df[col_name][~missing_mask]
    parsed = pd.to_datetime(valid_series, errors="coerce", format="mixed").dropna()
    if len(parsed) < 3:
        return {"is_chronological": False, "parsed_count": int(len(parsed)), "reason": "Fewer than 3 valid dates."}

    is_monotonic = bool(parsed.is_monotonic_increasing)
    diffs = parsed.diff().dropna()
    non_decreasing_ratio = float((diffs >= pd.Timedelta(0)).sum()) / max(1, len(diffs))

    # Max consecutive missing gap
    max_gap = 0
    curr_gap = 0
    for flag in missing_mask.tolist():
        if flag:
            curr_gap += 1
            max_gap = max(max_gap, curr_gap)
        else:
            curr_gap = 0

    return {
        "is_chronological": is_monotonic and max_gap <= 3,
        "non_decreasing_ratio": round(non_decreasing_ratio, 4),
        "max_consecutive_missing": max_gap,
        "parsed_count": int(len(parsed)),
        "min_date": parsed.min().strftime("%Y-%m-%d"),
        "max_date": parsed.max().strftime("%Y-%m-%d"),
    }


def _find_source_recovery_mapping(
    df: pd.DataFrame,
    target_col: str,
    missing_mask: pd.Series,
    col_classifications: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Attempt deterministic 1-to-1 source-relationship lookup from other entity columns
    (e.g., matching customer_id / account_id / email / name) without guessing or inventing data.
    """
    valid_mask = ~missing_mask
    if int(valid_mask.sum()) == 0:
        return None

    missing_indices = missing_mask[missing_mask].index
    # Restrict deterministic source recovery to true entity keys (Identifier (ID),
    # Email / Phone, or explicit entity-name columns with high uniqueness), never
    # broad grouping categories such as city/region/department.
    _ENTITY_NAME_TOKENS = {"name", "customer_name", "full_name", "username", "account", "client"}
    priority_order = {"Identifier (ID)": 0, "Email / Phone": 1}
    candidate_keys: List[Tuple[int, str]] = []
    for c, cls in col_classifications.items():
        if c == target_col:
            continue
        sem = cls["semantic_type"]
        if sem in priority_order:
            candidate_keys.append((priority_order[sem], c))
        elif sem in ("Categorical", "Free-text"):
            c_tokens = set(_tokenize_name(c))
            if (c_tokens & _ENTITY_NAME_TOKENS) and float(cls.get("uniqueness_ratio", 0.0)) >= 0.5:
                candidate_keys.append((2, c))
    candidate_keys.sort(key=lambda item: item[0])

    for _, key_col in candidate_keys:
        key_missing = is_missing_mask(df[key_col])
        usable_valid = valid_mask & (~key_missing)
        if int(usable_valid.sum()) == 0:
            continue

        key_vals_valid = df.loc[usable_valid, key_col].astype(str).str.strip()
        target_vals_valid = df.loc[usable_valid, target_col].astype(str).str.strip()

        # Verify deterministic 1-to-1 (or unique non-conflicting target per key)
        key_to_targets: Dict[str, Set[str]] = {}
        for k_v, t_v in zip(key_vals_valid.tolist(), target_vals_valid.tolist()):
            key_to_targets.setdefault(k_v, set()).add(t_v)

        consistent_map = {k: next(iter(vs)) for k, vs in key_to_targets.items() if len(vs) == 1}
        if not consistent_map:
            continue

        row_recoveries: Dict[int, str] = {}
        for m_idx in missing_indices:
            if not key_missing.loc[m_idx]:
                k_val = str(df.loc[m_idx, key_col]).strip()
                if k_val in consistent_map:
                    row_recoveries[int(m_idx) + 1] = consistent_map[k_val]

        if row_recoveries:
            return {
                "source_key_column": key_col,
                "recoverable_rows": row_recoveries,
                "recoverable_count": len(row_recoveries),
            }

    return None


def _compute_row_fill_proposals(
    df: pd.DataFrame,
    col_name: str,
    missing_mask: pd.Series,
    direction: str,
) -> Dict[int, Optional[str]]:
    """Compute forward-fill or backward-fill ISO date proposals per 1-based row number."""
    series = df[col_name].copy()
    clean_series = series.where(~missing_mask, np.nan)
    filled = clean_series.ffill() if direction == "ffill" else clean_series.bfill()
    proposals: Dict[int, Optional[str]] = {}
    for pos, is_miss in enumerate(missing_mask.tolist()):
        if is_miss:
            val = filled.iloc[pos]
            if pd.isna(val):
                proposals[pos + 1] = None
            else:
                parsed = pd.to_datetime(str(val), errors="coerce", format="mixed")
                proposals[pos + 1] = parsed.strftime("%Y-%m-%d") if pd.notna(parsed) else str(val).strip()
    return proposals


def compute_strategy_outcome(
    df: pd.DataFrame,
    col_name: str,
    col_class: Dict[str, Any],
    col_classifications: Dict[str, Dict[str, Any]],
    method_key: Optional[str] = None,
    excluded_indices: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """
    Deterministically select (when method_key is None) OR evaluate (when method_key is given)
    a missing-value strategy for `col_name`.

    Returns:
      - semantic_type
      - method_key, strategy (human label), action_type ('impute_value' or 'preserve_missing')
      - proposed_value (display summary string)
      - per_row_proposals: Dict[int, Dict[str, Any]] mapping 1-based row_number -> {proposed_value, action_type, group_label?}
      - available_methods: List[{key, label}]
      - reason, supporting_stats, confidence, requires_manual_review, calculation, rule_applied
    """
    work_df = df.reset_index(drop=True)
    series = work_df[col_name]
    mask = is_missing_mask(series)
    total_rows = int(len(work_df))
    missing_count = int(mask.sum())
    missing_pct = round((missing_count / max(1, total_rows)) * 100.0, 2)
    row_numbers = [int(i) + 1 for i, flag in enumerate(mask.tolist()) if flag]
    semantic_type = col_class["semantic_type"]

    # Build usable valid indices (excluding any previously imputed rows to prevent cascade)
    valid_mask = ~mask
    if excluded_indices:
        filtered_valid = valid_mask & ~work_df.index.isin(excluded_indices)
        if int(filtered_valid.sum()) > 0:
            valid_mask = filtered_valid

    valid_count = int((~mask).sum())

    # 100% missing columns: NEVER invent replacement values
    if valid_count == 0:
        avail = [{"key": "preserve_missing", "label": METHOD_LABELS["preserve_missing"]}]
        if semantic_type in ("Categorical", "Free-text") and method_key in ("unknown", "not_provided"):
            # Allow explicit placeholder ONLY if user actively picks it, default stays preserve_missing
            selected_key = method_key
        else:
            selected_key = "preserve_missing"

        if selected_key == "unknown":
            prop = "Unknown"
            act = "impute_value"
            reason = f"All values in '{col_name}' are missing (100%). User selected explicit category 'Unknown'."
        elif selected_key == "not_provided":
            prop = "Not Provided"
            act = "impute_value"
            reason = f"All values in '{col_name}' are missing (100%). User selected explicit placeholder 'Not Provided'."
        else:
            prop = "[Preserve Missing]"
            act = "preserve_missing"
            reason = (
                f"100% of values in '{col_name}' ({missing_count}/{total_rows}) are missing. "
                f"No valid observations exist to compute a replacement without inventing data; "
                f"preserving missing values and flagging for source recovery."
            )
        if semantic_type in ("Categorical", "Free-text"):
            avail.extend(
                [
                    {"key": "unknown", "label": METHOD_LABELS["unknown"]},
                    {"key": "not_provided", "label": METHOD_LABELS["not_provided"]},
                ]
            )
        return {
            "column": col_name,
            "semantic_type": semantic_type,
            "method_key": selected_key,
            "strategy": METHOD_LABELS[selected_key],
            "action_type": act,
            "proposed_value": prop,
            "per_row_proposals": {
                r: {"proposed_value": prop, "action_type": act} for r in row_numbers
            },
            "available_methods": avail,
            "reason": reason,
            "rule_applied": f"{semantic_type} 100%-Missing Protection",
            "calculation": f"valid_count = 0 / {total_rows} (100.0% missing) -> no statistical estimation possible",
            "supporting_stats": {
                "semantic_type": semantic_type,
                "total_rows": total_rows,
                "valid_count": 0,
                "missing_count": missing_count,
                "missing_percentage": 100.0,
            },
            "confidence": 0.95 if act == "preserve_missing" else 0.70,
            "confidence_rationale": "Preserving 100%-missing columns prevents fabricated statistics.",
            "requires_manual_review": True,
        }

    # --- SEMANTIC TYPE: NUMERICAL ---
    if semantic_type == "Numerical":
        parsed_nums, non_numeric_cnt = _parse_numeric_series(series, mask)
        # Filter out excluded indices if they leave valid values
        if excluded_indices:
            rem_nums = parsed_nums[~parsed_nums.index.isin(excluded_indices)]
            if not rem_nums.empty:
                parsed_nums = rem_nums
        stats = _compute_numeric_distribution_stats(parsed_nums)
        is_int_col = bool(
            pd.api.types.is_integer_dtype(series) or _is_integer_valued_series(parsed_nums)
        )
        group_info = _find_best_numeric_group_column(
            work_df, col_name, mask, col_classifications, parsed_nums, excluded_indices
        )

        # Available numerical options (find any categorical col for manual group switching too)
        any_group_col = group_info["group_column"] if group_info else None
        if not any_group_col:
            for c_other, c_info in col_classifications.items():
                if c_other != col_name and c_info["semantic_type"] in ("Categorical", "Boolean"):
                    any_group_col = c_other
                    break

        avail = [
            {"key": "median", "label": METHOD_LABELS["median"]},
            {"key": "mean", "label": METHOD_LABELS["mean"]},
        ]
        if any_group_col:
            avail.extend(
                [
                    {"key": "group_median", "label": f"Group-wise median (by {any_group_col})"},
                    {"key": "group_mean", "label": f"Group-wise mean (by {any_group_col})"},
                ]
            )
        avail.append({"key": "preserve_missing", "label": METHOD_LABELS["preserve_missing"]})

        if method_key is None:
            if (
                stats.get("valid_count", 0) < 3
                or missing_pct >= 80.0
                or bool(col_class.get("is_ambiguous"))
            ):
                selected_key = "preserve_missing"
            elif group_info is not None:
                is_skewed_or_outlier = (
                    abs(stats.get("skewness", 0.0)) >= 0.75 or stats.get("outlier_count", 0) > 0
                )
                selected_key = "group_median" if is_skewed_or_outlier else "group_mean"
            else:
                is_skewed_or_outlier = (
                    abs(stats.get("skewness", 0.0)) >= 0.75 or stats.get("outlier_count", 0) > 0
                )
                selected_key = "median" if is_skewed_or_outlier else "mean"
        else:
            selected_key = method_key if method_key in {m["key"] for m in avail} else "median"

        supporting = {
            "semantic_type": semantic_type,
            "strategy_kind": "statistical_estimation" if selected_key != "preserve_missing" else "preserve_missing",
            "expected_dtype": "integer" if is_int_col else "float",
            "is_integer_column": is_int_col,
            "valid_count": stats.get("valid_count", 0),
            "valid_values_count": stats.get("valid_count", 0),
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
            "mean": stats.get("mean"),
            "median": stats.get("median"),
            "calculated_mean": stats.get("mean"),
            "calculated_median": stats.get("median"),
            "std": stats.get("std"),
            "iqr": stats.get("iqr"),
            "skewness": stats.get("skewness"),
            "outlier_count": stats.get("outlier_count"),
            "is_mixed_type": bool(col_class.get("is_mixed_type", False)),
            "non_numeric_values_ignored": non_numeric_cnt,
            "classification_confidence": col_class.get("confidence", 0.90),
            "is_ambiguous": bool(col_class.get("is_ambiguous", False)),
            "ambiguity_reason": col_class.get("ambiguity_reason"),
            "candidate_types": col_class.get("candidate_types", [semantic_type]),
        }

        if selected_key == "preserve_missing":
            is_ambig_num = bool(col_class.get("is_ambiguous"))
            return {
                "column": col_name,
                "semantic_type": semantic_type,
                "method_key": "preserve_missing",
                "strategy": METHOD_LABELS["preserve_missing"],
                "action_type": "preserve_missing",
                "proposed_value": "[Preserve Missing]",
                "per_row_proposals": {
                    r: {"proposed_value": "[Preserve Missing]", "action_type": "preserve_missing"}
                    for r in row_numbers
                },
                "available_methods": avail,
                "reason": (
                    (
                        f"Column '{col_name}' has ambiguous numeric classification ({col_class.get('ambiguity_reason') or 'low confidence'}). "
                        f"Preserving missing values for manual confirmation prevents unsafe numeric estimation."
                    )
                    if is_ambig_num
                    else (
                        f"Numerical column '{col_name}' has insufficient reliable evidence for imputation "
                        f"(valid_count={stats.get('valid_count', 0)}, missing={missing_pct}%). "
                        f"Preserving missing values avoids introducing artificial bias."
                    )
                ),
                "rule_applied": (
                    "Ambiguous Column Manual Confirmation Guard"
                    if is_ambig_num
                    else "Numerical Low-Evidence Protection (valid_count < 3 or missing >= 80%)"
                ),
                "calculation": f"valid_count={stats.get('valid_count', 0)}, missing_pct={missing_pct}%",
                "supporting_stats": supporting,
                "confidence": 0.90,
                "confidence_rationale": "Preserving missing values is safer than estimating from sparse data.",
                "requires_manual_review": True,
            }

        if selected_key in ("group_median", "group_mean") and any_group_col:
            # Build group mapping using group_info if available, else compute on demand for user-selected group col
            grp_col = any_group_col
            use_median = selected_key == "group_median"
            grp_series = work_df[grp_col]
            grp_missing = is_missing_mask(grp_series)
            valid_idx = parsed_nums.index.intersection(grp_missing[~grp_missing].index)

            grp_agg_map: Dict[str, str] = {}
            if len(valid_idx) > 0:
                df_grp = pd.DataFrame(
                    {
                        "grp": grp_series.loc[valid_idx].astype(str).str.strip().values,
                        "val": parsed_nums.loc[valid_idx].astype(float).values,
                    }
                )
                for g_k, g_sub in df_grp.groupby("grp")["val"]:
                    agg_val = float(g_sub.median()) if use_median else float(g_sub.mean())
                    grp_agg_map[str(g_k)] = _format_num(agg_val)

            fallback_val = _format_num(stats["median"] if use_median else stats["mean"])
            per_row: Dict[int, Dict[str, Any]] = {}
            distinct_vals: Set[str] = set()
            for r in row_numbers:
                idx = r - 1
                g_lbl = str(grp_series.iloc[idx]).strip() if not grp_missing.iloc[idx] else None
                if g_lbl and g_lbl in grp_agg_map:
                    val_str = grp_agg_map[g_lbl]
                    per_row[r] = {"proposed_value": val_str, "action_type": "impute_value", "group_label": f"{grp_col}={g_lbl}"}
                else:
                    val_str = fallback_val
                    per_row[r] = {"proposed_value": val_str, "action_type": "impute_value", "group_label": f"global fallback"}
                distinct_vals.add(val_str)

            supporting["group_column"] = grp_col
            supporting["group_estimates"] = grp_agg_map
            if group_info:
                supporting["variance_reduction_pct"] = group_info["variance_reduction_pct"]

            summary_prop = (
                next(iter(distinct_vals))
                if len(distinct_vals) == 1
                else f"Group-wise ({grp_col}): " + ", ".join(f"{k}={v}" for k, v in list(grp_agg_map.items())[:3])
            )
            agg_word = "median" if use_median else "mean"
            reason = (
                f"Grouping numerical column '{col_name}' by '{grp_col}' reduces within-group variance"
                + (f" by {group_info['variance_reduction_pct']}%" if group_info else "")
                + f". Group-wise {agg_word} preserves subgroup differences ({', '.join(f'{k}->{v}' for k, v in list(grp_agg_map.items())[:4])})"
                + (
                    f"; {agg_word} chosen due to skewness={stats['skewness']} / {stats['outlier_count']} outlier(s)."
                    if use_median
                    else "."
                )
            )
            return {
                "column": col_name,
                "semantic_type": semantic_type,
                "method_key": selected_key,
                "strategy": f"Group-wise {agg_word} (by {grp_col})",
                "action_type": "impute_value",
                "proposed_value": summary_prop,
                "per_row_proposals": per_row,
                "available_methods": avail,
                "reason": reason,
                "rule_applied": f"Group-wise {agg_word.title()} Imputation by '{grp_col}'",
                "calculation": f"Per-{grp_col} {agg_word}s: {grp_agg_map} (global fallback={fallback_val})",
                "supporting_stats": supporting,
                "confidence": 0.88 if group_info else 0.78,
                "confidence_rationale": f"Conditional group {agg_word} accounts for subgroup distribution shifts across '{grp_col}'.",
                "requires_manual_review": True,
            }

        if selected_key == "mean":
            mean_str = _format_num(stats["mean"])
            reason = (
                f"Numerical column '{col_name}' shows a reasonably symmetric distribution "
                f"(skewness={stats['skewness']}, IQR outliers={stats['outlier_count']}, n={stats['valid_count']}). "
                f"Arithmetic mean ({mean_str}) accurately represents the distribution center."
            )
            if is_int_col and "." in mean_str:
                reason += f" Note: '{col_name}' contains whole integers while statistical mean is fractional ({mean_str}); manual confirmation prevents type/precision mismatch."
            if col_class.get("is_mixed_type") and non_numeric_cnt > 0:
                reason += f" Note: {non_numeric_cnt} non-numeric entries in this mixed-type column were excluded from calculation."
            return {
                "column": col_name,
                "semantic_type": semantic_type,
                "method_key": "mean",
                "strategy": METHOD_LABELS["mean"],
                "action_type": "impute_value",
                "proposed_value": mean_str,
                "per_row_proposals": {
                    r: {"proposed_value": mean_str, "action_type": "impute_value"} for r in row_numbers
                },
                "available_methods": avail,
                "reason": reason,
                "rule_applied": "Numeric Mean Imputation Policy",
                "calculation": f"Mean of {stats['valid_count']} valid '{col_name}' values = {mean_str} (median = {stats['median']}, std = {stats['std']}, skewness = {stats['skewness']})",
                "supporting_stats": supporting,
                "confidence": 0.86 if stats["valid_count"] >= 5 else 0.74,
                "confidence_rationale": "Low skewness and zero IQR outliers make the mean unbiased and stable.",
                "requires_manual_review": True,
            }

        # Default numerical fallback: median
        median_str = _format_num(stats["median"])
        skew_reason = (
            f"skewness={stats['skewness']} and {stats['outlier_count']} IQR outlier(s)"
            if stats["outlier_count"] > 0 or abs(stats["skewness"]) >= 0.75
            else f"robust central estimate across {stats['valid_count']} values"
        )
        reason = (
            f"Median ({median_str}) was selected for numerical column '{col_name}' because "
            f"{skew_reason} make the arithmetic mean ({_format_num(stats['mean'])}) sensitive to extreme values."
        )
        if col_class.get("is_mixed_type") and non_numeric_cnt > 0:
            reason += f" Excluded {non_numeric_cnt} non-numeric value(s) from this mixed-type column."
        return {
            "column": col_name,
            "semantic_type": semantic_type,
            "method_key": "median",
            "strategy": METHOD_LABELS["median"],
            "action_type": "impute_value",
            "proposed_value": median_str,
            "per_row_proposals": {
                r: {"proposed_value": median_str, "action_type": "impute_value"} for r in row_numbers
            },
            "available_methods": avail,
            "reason": reason,
            "rule_applied": "Numeric Median Imputation Policy",
            "calculation": f"Median of {stats['valid_count']} valid '{col_name}' values = {median_str} (mean = {stats['mean']}, Q1 = {stats['q1']}, Q3 = {stats['q3']}, outliers = {stats['outlier_count']})",
            "supporting_stats": supporting,
            "confidence": 0.85 if stats["valid_count"] >= 5 else 0.72,
            "confidence_rationale": "Median resists extreme outliers better than mean.",
            "requires_manual_review": True,
        }

    # --- SEMANTIC TYPE: CATEGORICAL ---
    if semantic_type == "Categorical":
        valid_str = work_df.loc[valid_mask, col_name].astype(str).str.strip()
        vc = valid_str.value_counts()
        mode_val = str(vc.index[0])
        mode_cnt = int(vc.iloc[0])
        total_valid_cat = int(len(valid_str))
        mode_share = round(mode_cnt / max(1, total_valid_cat), 4)
        nunique_cat = int(len(vc))

        group_info = _find_best_categorical_group_column(
            work_df, col_name, mask, col_classifications, mode_share, excluded_indices
        )
        any_group_col = group_info["group_column"] if group_info else None
        if not any_group_col:
            for c_other, c_info in col_classifications.items():
                if c_other != col_name and c_info["semantic_type"] in ("Categorical", "Boolean"):
                    any_group_col = c_other
                    break

        avail = [{"key": "mode", "label": METHOD_LABELS["mode"]}]
        if any_group_col:
            avail.append({"key": "group_mode", "label": f"Group-wise mode (by {any_group_col})"})
        avail.extend(
            [
                {"key": "unknown", "label": METHOD_LABELS["unknown"]},
                {"key": "not_provided", "label": METHOD_LABELS["not_provided"]},
                {"key": "preserve_missing", "label": METHOD_LABELS["preserve_missing"]},
            ]
        )

        if method_key is None:
            if col_class.get("is_ambiguous"):
                selected_key = "preserve_missing"
            elif missing_pct >= 30.0 or total_valid_cat < 3 or (mode_share < 0.35 and nunique_cat >= 4):
                selected_key = "unknown"
            elif group_info is not None:
                selected_key = "group_mode"
            else:
                selected_key = "mode"
        else:
            selected_key = method_key if method_key in {m["key"] for m in avail} else "mode"

        supporting = {
            "semantic_type": semantic_type,
            "strategy_kind": "placeholder" if selected_key in ("unknown", "not_provided") else ("statistical_estimation" if selected_key in ("mode", "group_mode") else "preserve_missing"),
            "valid_count": total_valid_cat,
            "valid_values_count": total_valid_cat,
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
            "unique_categories": nunique_cat,
            "most_frequent_value": mode_val,
            "most_frequent_count": mode_cnt,
            "mode_frequency": mode_cnt,
            "mode_percentage": round(mode_share * 100.0, 1),
            "mode_share_pct": round(mode_share * 100.0, 1),
            "top_categories": {str(k): int(v) for k, v in vc.head(5).items()},
        }

        if selected_key == "preserve_missing":
            is_ambig_cat = bool(col_class.get("is_ambiguous"))
            return {
                "column": col_name,
                "semantic_type": semantic_type,
                "method_key": "preserve_missing",
                "strategy": METHOD_LABELS["preserve_missing"],
                "action_type": "preserve_missing",
                "proposed_value": "[Preserve Missing]",
                "per_row_proposals": {
                    r: {"proposed_value": "[Preserve Missing]", "action_type": "preserve_missing"}
                    for r in row_numbers
                },
                "available_methods": avail,
                "reason": (
                    f"Column '{col_name}' has ambiguous semantic classification ({col_class.get('ambiguity_reason') or 'mixed signals'}). "
                    f"Preserving missing values for manual confirmation."
                    if is_ambig_cat
                    else f"Preserving missing values in categorical column '{col_name}' per selection/policy."
                ),
                "rule_applied": (
                    "Ambiguous Column Manual Confirmation Guard"
                    if is_ambig_cat
                    else "Categorical Missing Preservation"
                ),
                "calculation": f"missing_count={missing_count}/{total_rows} ({missing_pct}%)",
                "supporting_stats": {
                    **supporting,
                    "classification_confidence": col_class.get("confidence", 0.85),
                    "is_ambiguous": is_ambig_cat,
                    "ambiguity_reason": col_class.get("ambiguity_reason"),
                },
                "confidence": 0.85,
                "confidence_rationale": "Preserves exact missingness state without injecting artificial labels.",
                "requires_manual_review": True,
            }

        if selected_key in ("unknown", "not_provided"):
            label_val = "Unknown" if selected_key == "unknown" else "Not Provided"
            reason = (
                f"Explicit category '{label_val}' selected for '{col_name}' because missingness is substantial "
                f"({missing_pct}%) or categories lack a clear dominant mode (top mode '{mode_val}' is {round(mode_share*100,1)}% across {nunique_cat} categories). "
                f"Preserves missingness information as an explicit category."
            )
            return {
                "column": col_name,
                "semantic_type": semantic_type,
                "method_key": selected_key,
                "strategy": METHOD_LABELS[selected_key],
                "action_type": "impute_value",
                "proposed_value": label_val,
                "per_row_proposals": {
                    r: {"proposed_value": label_val, "action_type": "impute_value"} for r in row_numbers
                },
                "available_methods": avail,
                "reason": reason,
                "rule_applied": f"Explicit Missing Category ('{label_val}')",
                "calculation": f"mode_share={round(mode_share*100,1)}%, missing_pct={missing_pct}%, nunique={nunique_cat}",
                "supporting_stats": supporting,
                "confidence": 0.82,
                "confidence_rationale": "Avoids over-inflating an unrepresentative mode category.",
                "requires_manual_review": True,
            }

        if selected_key == "group_mode" and any_group_col:
            grp_col = any_group_col
            grp_series = work_df[grp_col]
            grp_missing = is_missing_mask(grp_series)
            usable_idx = valid_mask & (~grp_missing)
            grp_mode_map: Dict[str, str] = {}
            if int(usable_idx.sum()) > 0:
                df_grp = pd.DataFrame(
                    {
                        "grp": grp_series.loc[usable_idx].astype(str).str.strip().values,
                        "val": work_df.loc[usable_idx, col_name].astype(str).str.strip().values,
                    }
                )
                for g_k, g_sub in df_grp.groupby("grp")["val"]:
                    grp_mode_map[str(g_k)] = str(g_sub.value_counts().index[0])

            per_row = {}
            distinct_vals: Set[str] = set()
            for r in row_numbers:
                idx = r - 1
                g_lbl = str(grp_series.iloc[idx]).strip() if not grp_missing.iloc[idx] else None
                val_str = grp_mode_map.get(g_lbl, mode_val) if g_lbl else mode_val
                per_row[r] = {
                    "proposed_value": val_str,
                    "action_type": "impute_value",
                    "group_label": f"{grp_col}={g_lbl}" if g_lbl in grp_mode_map else "global mode",
                }
                distinct_vals.add(val_str)

            supporting["group_column"] = grp_col
            supporting["group_modes"] = grp_mode_map
            if group_info:
                supporting["conditional_purity_pct"] = group_info["conditional_purity_pct"]

            summary_prop = (
                next(iter(distinct_vals))
                if len(distinct_vals) == 1
                else f"Group-wise ({grp_col}): " + ", ".join(f"{k}={v}" for k, v in list(grp_mode_map.items())[:3])
            )
            return {
                "column": col_name,
                "semantic_type": semantic_type,
                "method_key": "group_mode",
                "strategy": f"Group-wise mode (by {grp_col})",
                "action_type": "impute_value",
                "proposed_value": summary_prop,
                "per_row_proposals": per_row,
                "available_methods": avail,
                "reason": (
                    f"Conditional mode grouped by '{grp_col}' increases category prediction consistency"
                    + (f" to {group_info['conditional_purity_pct']}%" if group_info else "")
                    + f" ({grp_mode_map})."
                ),
                "rule_applied": f"Group-wise Mode Imputation by '{grp_col}'",
                "calculation": f"group_modes={grp_mode_map} (fallback global mode='{mode_val}')",
                "supporting_stats": supporting,
                "confidence": 0.87 if group_info else 0.76,
                "confidence_rationale": f"Category distribution strongly depends on '{grp_col}'.",
                "requires_manual_review": True,
            }

        # Standard Mode imputation
        return {
            "column": col_name,
            "semantic_type": semantic_type,
            "method_key": "mode",
            "strategy": METHOD_LABELS["mode"],
            "action_type": "impute_value",
            "proposed_value": mode_val,
            "per_row_proposals": {
                r: {"proposed_value": mode_val, "action_type": "impute_value"} for r in row_numbers
            },
            "available_methods": avail,
            "reason": (
                f"'{mode_val}' is the dominant valid category in '{col_name}' "
                f"({mode_cnt}/{total_valid_cat} occurrences, {round(mode_share*100, 1)}%), "
                f"making mode imputation appropriate at {missing_pct}% missingness."
            ),
            "rule_applied": "Categorical Mode Imputation Policy",
            "calculation": f"Mode('{col_name}') = '{mode_val}' occurring {mode_cnt} time(s) out of {total_valid_cat} valid entries ({round(mode_share*100, 1)}%)",
            "supporting_stats": supporting,
            "confidence": round(min(0.95, 0.55 + 0.4 * mode_share), 2),
            "confidence_rationale": f"Mode accounts for {round(mode_share*100, 1)}% of valid categories.",
            "requires_manual_review": True,
        }

    # --- SEMANTIC TYPE: DATE / DATETIME ---
    if semantic_type == "Date / DateTime":
        chrono = _check_chronological_order(work_df, col_name, mask)
        avail = [
            {"key": "preserve_missing", "label": METHOD_LABELS["preserve_missing"]},
            {"key": "ffill", "label": METHOD_LABELS["ffill"]},
            {"key": "bfill", "label": METHOD_LABELS["bfill"]},
        ]

        if method_key is None:
            if chrono.get("is_chronological") and missing_pct < 50.0:
                ffill_props = _compute_row_fill_proposals(work_df, col_name, mask, "ffill")
                if all(v is not None for v in ffill_props.values()):
                    selected_key = "ffill"
                else:
                    bfill_props = _compute_row_fill_proposals(work_df, col_name, mask, "bfill")
                    selected_key = "bfill" if all(v is not None for v in bfill_props.values()) else "preserve_missing"
            else:
                selected_key = "preserve_missing"
        else:
            selected_key = method_key if method_key in {m["key"] for m in avail} else "preserve_missing"

        supporting = {
            "semantic_type": semantic_type,
            "strategy_kind": "statistical_estimation" if selected_key in ("ffill", "bfill") else "preserve_missing",
            "valid_count": valid_count,
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
            **chrono,
        }

        if selected_key in ("ffill", "bfill"):
            props = _compute_row_fill_proposals(work_df, col_name, mask, selected_key)
            per_row: Dict[int, Dict[str, Any]] = {}
            resolved_vals: List[str] = []
            for r in row_numbers:
                v = props.get(r)
                if v is not None:
                    per_row[r] = {"proposed_value": v, "action_type": "impute_value"}
                    resolved_vals.append(v)
                else:
                    per_row[r] = {"proposed_value": "[Preserve Missing]", "action_type": "preserve_missing"}
            summary_prop = (
                resolved_vals[0]
                if len(set(resolved_vals)) == 1
                else ", ".join(resolved_vals[:3]) if resolved_vals else "[Preserve Missing]"
            )
            dir_label = "forward fill" if selected_key == "ffill" else "backward fill"
            return {
                "column": col_name,
                "semantic_type": semantic_type,
                "method_key": selected_key,
                "strategy": METHOD_LABELS[selected_key],
                "action_type": "impute_value" if resolved_vals else "preserve_missing",
                "proposed_value": summary_prop,
                "per_row_proposals": per_row,
                "available_methods": avail,
                "reason": (
                    f"Date column '{col_name}' follows a chronological sequence "
                    f"(min={chrono.get('min_date')}, max={chrono.get('max_date')}, non_decreasing={chrono.get('non_decreasing_ratio')}). "
                    f"Applying {dir_label} propagates the nearest verified adjacent date without fabricating timestamps."
                ),
                "rule_applied": f"Chronological Sequence {dir_label.title()}",
                "calculation": f"monotonic={chrono.get('is_chronological')}, resolved={len(resolved_vals)}/{len(row_numbers)} row(s)",
                "supporting_stats": supporting,
                "confidence": 0.78 if chrono.get("is_chronological") else 0.55,
                "confidence_rationale": "Adjacent chronological carry-over preserves observed timeline bounds.",
                "requires_manual_review": True,
            }

        return {
            "column": col_name,
            "semantic_type": semantic_type,
            "method_key": "preserve_missing",
            "strategy": METHOD_LABELS["preserve_missing"],
            "action_type": "preserve_missing",
            "proposed_value": "[Preserve Missing]",
            "per_row_proposals": {
                r: {"proposed_value": "[Preserve Missing]", "action_type": "preserve_missing"} for r in row_numbers
            },
            "available_methods": avail,
            "reason": (
                f"Dates in '{col_name}' must never be fabricated. Because records lack a reliable unbroken "
                f"chronological ordering (is_chronological={chrono.get('is_chronological')}), missing dates are "
                f"preserved and flagged for source recovery."
            ),
            "rule_applied": "No-Fabrication Date Policy",
            "calculation": f"valid_dates={chrono.get('parsed_count')}, is_chronological={chrono.get('is_chronological')}",
            "supporting_stats": supporting,
            "confidence": 0.92,
            "confidence_rationale": "Preserving unverified dates prevents false timeline attribution.",
            "requires_manual_review": True,
        }

    # --- SEMANTIC TYPE: IDENTIFIER (ID) or EMAIL / PHONE ---
    if semantic_type in ("Identifier (ID)", "Email / Phone"):
        recovery = _find_source_recovery_mapping(work_df, col_name, mask, col_classifications)
        avail = [{"key": "preserve_missing", "label": METHOD_LABELS["preserve_missing"]}]
        if recovery:
            avail.insert(0, {"key": "source_recovery", "label": f"Recover from '{recovery['source_key_column']}'"})

        if method_key is None:
            selected_key = "source_recovery" if recovery else "preserve_missing"
        else:
            selected_key = method_key if method_key in {m["key"] for m in avail} else "preserve_missing"

        supporting = {
            "semantic_type": semantic_type,
            "strategy_kind": "deterministic_recovery" if recovery else "preserve_missing",
            "valid_count": valid_count,
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
            "never_apply_mean_median_mode": True,
            "source_key_column": recovery["source_key_column"] if recovery else None,
            "recoverable_count": recovery["recoverable_count"] if recovery else 0,
        }

        if selected_key == "source_recovery" and recovery:
            rec_rows = recovery["recoverable_rows"]
            per_row: Dict[int, Dict[str, Any]] = {}
            rec_vals: List[str] = []
            for r in row_numbers:
                if r in rec_rows:
                    per_row[r] = {"proposed_value": rec_rows[r], "action_type": "impute_value"}
                    rec_vals.append(rec_rows[r])
                else:
                    per_row[r] = {"proposed_value": "[Preserve Missing]", "action_type": "preserve_missing"}
            summary_prop = rec_vals[0] if len(set(rec_vals)) == 1 else ", ".join(rec_vals[:3])
            return {
                "column": col_name,
                "semantic_type": semantic_type,
                "method_key": "source_recovery",
                "strategy": f"Recover from matching '{recovery['source_key_column']}'",
                "action_type": "impute_value",
                "proposed_value": summary_prop,
                "per_row_proposals": per_row,
                "available_methods": avail,
                "reason": (
                    f"{semantic_type} column '{col_name}' cannot be estimated using mean/median/mode, "
                    f"but {recovery['recoverable_count']} missing row(s) have a consistent 1-to-1 match on "
                    f"'{recovery['source_key_column']}' in existing verified records."
                ),
                "rule_applied": f"Deterministic Source Recovery via '{recovery['source_key_column']}'",
                "calculation": f"1-to-1 verified lookup via '{recovery['source_key_column']}' matched {recovery['recoverable_count']}/{missing_count} row(s)",
                "supporting_stats": supporting,
                "confidence": 0.90,
                "confidence_rationale": "Exact 1-to-1 deterministic match found in other rows of the same entity.",
                "requires_manual_review": False,
            }

        never_msg = (
            "Identifiers must never use mean, median, or mode imputation."
            if semantic_type == "Identifier (ID)"
            else "Contact details (email/phone) must never be fabricated or statistically guessed."
        )
        return {
            "column": col_name,
            "semantic_type": semantic_type,
            "method_key": "preserve_missing",
            "strategy": METHOD_LABELS["preserve_missing"],
            "action_type": "preserve_missing",
            "proposed_value": "[Preserve Missing]",
            "per_row_proposals": {
                r: {"proposed_value": "[Preserve Missing]", "action_type": "preserve_missing"} for r in row_numbers
            },
            "available_methods": avail,
            "reason": f"{never_msg} No deterministic source key relationship was found for '{col_name}'; missing values are preserved and flagged.",
            "rule_applied": f"{semantic_type} No-Synthesis Policy",
            "calculation": f"recoverable_rows=0 / {missing_count}; valid_records={valid_count}",
            "supporting_stats": supporting,
            "confidence": 0.96,
            "confidence_rationale": "Preserving missing keys/contacts prevents identity corruption and fake contact generation.",
            "requires_manual_review": True,
        }

    # --- SEMANTIC TYPE: BOOLEAN ---
    if semantic_type == "Boolean":
        valid_bools = work_df.loc[valid_mask, col_name].astype(str).str.strip()
        vc = valid_bools.value_counts()
        mode_val = str(vc.index[0])
        mode_cnt = int(vc.iloc[0])
        total_b = int(len(valid_bools))
        mode_share = round(mode_cnt / max(1, total_b), 4)
        avail = [
            {"key": "preserve_missing", "label": METHOD_LABELS["preserve_missing"]},
            {"key": "mode", "label": METHOD_LABELS["mode"]},
        ]

        if method_key is None:
            selected_key = "mode" if (total_b >= 3 and missing_pct < 35.0 and mode_share >= 0.60) else "preserve_missing"
        else:
            selected_key = method_key if method_key in {m["key"] for m in avail} else "preserve_missing"

        supporting = {
            "semantic_type": semantic_type,
            "valid_count": total_b,
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
            "dominant_value": mode_val,
            "dominant_share_pct": round(mode_share * 100.0, 1),
            "value_counts": {str(k): int(v) for k, v in vc.items()},
        }

        if selected_key == "mode":
            return {
                "column": col_name,
                "semantic_type": semantic_type,
                "method_key": "mode",
                "strategy": METHOD_LABELS["mode"],
                "action_type": "impute_value",
                "proposed_value": mode_val,
                "per_row_proposals": {
                    r: {"proposed_value": mode_val, "action_type": "impute_value"} for r in row_numbers
                },
                "available_methods": avail,
                "reason": (
                    f"Boolean column '{col_name}' has a clear majority value '{mode_val}' "
                    f"({round(mode_share*100,1)}% across {total_b} records) and low missingness ({missing_pct}%)."
                ),
                "rule_applied": "Boolean Majority Mode Imputation (share >= 60%, missing < 35%)",
                "calculation": f"mode = '{mode_val}' ({mode_cnt}/{total_b} = {round(mode_share*100,1)}%)",
                "supporting_stats": supporting,
                "confidence": round(min(0.9, 0.5 + 0.4 * mode_share), 2),
                "confidence_rationale": "Strong boolean skew supports majority-flag imputation.",
                "requires_manual_review": True,
            }

        return {
            "column": col_name,
            "semantic_type": semantic_type,
            "method_key": "preserve_missing",
            "strategy": METHOD_LABELS["preserve_missing"],
            "action_type": "preserve_missing",
            "proposed_value": "[Preserve Missing]",
            "per_row_proposals": {
                r: {"proposed_value": "[Preserve Missing]", "action_type": "preserve_missing"} for r in row_numbers
            },
            "available_methods": avail,
            "reason": (
                f"Boolean column '{col_name}' lacks a safe dominant split or has high missingness "
                f"(top value '{mode_val}' = {round(mode_share*100,1)}%, missing={missing_pct}%). "
                f"Guessing True/False risks flipping factual flags; preserving missing state."
            ),
            "rule_applied": "Conservative Boolean Preservation",
            "calculation": f"dominant_share={round(mode_share*100,1)}%, missing_pct={missing_pct}%",
            "supporting_stats": supporting,
            "confidence": 0.91,
            "confidence_rationale": "Avoids falsely asserting binary state flags.",
            "requires_manual_review": True,
        }

    # --- SEMANTIC TYPE: FREE-TEXT ---
    tokens = set(_tokenize_name(col_name))
    is_optional_desc = bool(tokens & _OPTIONAL_FREETEXT_TOKENS)
    avail = [
        {"key": "not_provided", "label": METHOD_LABELS["not_provided"]},
        {"key": "preserve_missing", "label": METHOD_LABELS["preserve_missing"]},
    ]
    if method_key is None:
        selected_key = "not_provided" if (is_optional_desc and missing_pct < 70.0) else "preserve_missing"
    else:
        selected_key = method_key if method_key in {m["key"] for m in avail} else "preserve_missing"

    supporting = {
        "semantic_type": semantic_type,
        "valid_count": valid_count,
        "missing_count": missing_count,
        "missing_percentage": missing_pct,
        "optional_descriptive_field": is_optional_desc,
    }
    if selected_key == "not_provided":
        return {
            "column": col_name,
            "semantic_type": semantic_type,
            "method_key": "not_provided",
            "strategy": METHOD_LABELS["not_provided"],
            "action_type": "impute_value",
            "proposed_value": "Not Provided",
            "per_row_proposals": {
                r: {"proposed_value": "Not Provided", "action_type": "impute_value"} for r in row_numbers
            },
            "available_methods": avail,
            "reason": (
                f"Free-text descriptive field '{col_name}' supports an explicit 'Not Provided' marker "
                f"for {missing_count} missing entry(ies) without fabricating narrative text."
            ),
            "rule_applied": "Free-text Explicit Placeholder ('Not Provided')",
            "calculation": f"missing={missing_count}/{total_rows} ({missing_pct}%)",
            "supporting_stats": supporting,
            "confidence": 0.84,
            "confidence_rationale": "Explicit non-fabricated marker preserves downstream text parsing.",
            "requires_manual_review": True,
        }

    return {
        "column": col_name,
        "semantic_type": semantic_type,
        "method_key": "preserve_missing",
        "strategy": METHOD_LABELS["preserve_missing"],
        "action_type": "preserve_missing",
        "proposed_value": "[Preserve Missing]",
        "per_row_proposals": {
            r: {"proposed_value": "[Preserve Missing]", "action_type": "preserve_missing"} for r in row_numbers
        },
        "available_methods": avail,
        "reason": (
            f"Free-text column '{col_name}' cannot be statistically imputed without inventing narrative content. "
            f"Missing values are preserved for manual completion."
        ),
        "rule_applied": "Free-text No-Fabrication Policy",
        "calculation": f"missing={missing_count}/{total_rows} ({missing_pct}%)",
        "supporting_stats": supporting,
        "confidence": 0.92,
        "confidence_rationale": "Preserves free-text integrity without inventing text.",
        "requires_manual_review": True,
    }
