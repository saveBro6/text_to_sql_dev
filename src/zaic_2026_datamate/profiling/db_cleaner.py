"""In-place SQLite database cleaner and type normalizer.

Cleans dirty Vietnamese SMB tabular values directly inside ingested SQLite databases:
- Multi-format dates and datetimes -> ISO-8601 TEXT (YYYY-MM-DD / YYYY-MM-DD HH:MM:SS)
- Multi-format VND currencies and formatted numbers -> INTEGER or REAL with updated SQLite affinity
- Order status TEXT columns -> 4 canonical rulebook labels (hoàn thành, huỷ, trả hàng, đang giao)
- Plain TEXT columns -> Unicode NFC normalized, trimmed, internal whitespace collapsed,
  case-only variants canonicalized by frequency (first-appearance tie-breaker),
  empty strings converted to NULL

Guarantees atomic table rebuilds with unified VIEW preservation, strict parse-ratio gates,
value-based identifier protection, and full idempotency.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Literal, TypedDict

import polars as pl

from zaic_2026_datamate.constants import (
    ACCOUNTING_DASH_ZERO_REGEX,
    ACCOUNTING_PARENTHESES_REGEX,
    CANONICAL_ORDER_STATUS_LABELS,
    DASH_DATE_NO_YEAR_REGEX,
    DASH_DATE_REGEX,
    DATE_NAME_TOKENS,
    DEFAULT_CLEAN_MIN_PARSE_RATIO,
    DEFAULT_CLEAN_PRECHECK_RATIO,
    DEFAULT_CLEAN_SAMPLE_SIZE,
    DEFAULT_FFILL_DETAIL_NON_NULL_RATIO,
    DEFAULT_FFILL_INT_ID_MIN_UNIQUE_RATIO,
    DEFAULT_FFILL_LOCKSTEP_EQ_RATIO,
    DEFAULT_FFILL_MAX_NULL_RATIO,
    DEFAULT_FFILL_MIN_ANCHOR_COLS,
    DEFAULT_FFILL_MIN_NULL_RATIO,
    DEFAULT_FFILL_MIN_TABLE_ROWS,
    DEFAULT_STATUS_CLEAN_MAX_DISTINCT,
    DEFAULT_STATUS_CLEAN_MIN_CATEGORIES,
    DEFAULT_SUBTOTAL_CORE_COL_MIN_RATIO,
    DEFAULT_SUBTOTAL_MAX_REMOVAL_RATIO,
    DEFAULT_SUBTOTAL_MIN_CORE_COLS,
    DEFAULT_SUBTOTAL_MIN_TABLE_ROWS,
    DEFAULT_SUBTOTAL_ROW_NULL_CORE_RATIO,
    DEFAULT_UNLABELED_SUBTOTAL_MIN_TEXT_CORE_COLS,
    EN_DATE_ABBR_REGEX,
    EN_DATE_FULL_REGEX,
    EN_DATE_WEEKDAY_REGEX,
    EU_DECIMAL_REGEX,
    EXCEL_SERIAL_MAX,
    EXCEL_SERIAL_MIN,
    EXCEL_SERIAL_MONETARY_MAX_RATIO,
    EXCEL_SERIAL_REGEX,
    FIXED_NUMERIC_CODE_MIN_LEN,
    ISO_DATE_REGEX,
    ISO_DATETIME_REGEX,
    MAX_SAFE_INT_DIGITS,
    MONETARY_MULTIPLE_MODULO,
    NULL_SENTINEL_STRINGS,
    ORDER_STATUS_CANCELLED_REGEX,
    ORDER_STATUS_COMPLETED_REGEX,
    ORDER_STATUS_RETURNED_REGEX,
    ORDER_STATUS_SHIPPING_REGEX,
    PERCENT_STRING_REGEX,
    PLAIN_NUMBER_REGEX,
    SCALED_BILLION_TY_REGEX,
    SCALED_MILLION_TR_REGEX,
    SCALED_THOUSAND_K_REGEX,
    SLASH_DATE_NO_YEAR_REGEX,
    SLASH_DATE_REGEX,
    SLASH_DATE_SHORT_REGEX,
    SLASH_DATETIME_REGEX,
    STANDARD_THOUSAND_SEPARATOR_REGEX,
    SUBTOTAL_LABEL_REGEX,
    TABLE_YEAR_REGEX,
    VIEW_FROM_REGEX,
    VN_DATE_ABBR_REGEX,
    VN_DATE_FULL_REGEX,
    VN_DATE_WEEKDAY_REGEX,
    VND_SYMBOL_REGEX,
    VND_TEXT_REGEX,
)
from zaic_2026_datamate.ingestion.sql_utils import quote_ident
from zaic_2026_datamate.ingestion.sqlite_sink import polars_type_to_sqlite

_MAX_SAFE_INT64_FLOAT = float(2**53)

_EU_BOTH_RE = re.compile(r"^\d{1,3}(?:\.\d{3})+,\d+$")
_US_BOTH_RE = re.compile(r"^\d{1,3}(?:,\d{3})+\.\d+$")
_MULTI_DOT_RE = re.compile(r"^\d{1,3}(?:\.\d{3}){2,}$")
_MULTI_COMMA_RE = re.compile(r"^\d{1,3}(?:,\d{3}){2,}$")
_DOT_NON3_DEC_RE = re.compile(r"^\d+\.(?:\d{1,2}|\d{4,})$")
_COMMA_NON3_DEC_RE = re.compile(r"^\d+,(?:\d{1,2}|\d{4,})$")
_DOT_3_SINGLE_RE = re.compile(r"^\d{1,3}\.\d{3}$")
_COMMA_3_SINGLE_RE = re.compile(r"^\d{1,3},\d{3}$")
_HAS_VND_UNIT_RE = re.compile(r"(?:đ|vnđ|vnd)$", re.IGNORECASE)
_SLASH_OR_DASH_PAIR_RE = re.compile(
    r"^(?:(?:thứ\s+(?:hai|ba|tư|bốn|năm|sáu|bảy|[2-7])|chủ\s+nhật|cn)[,\s]+)?"
    r"(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?$",
    re.IGNORECASE,
)
_STATUS_DELIM_RE = re.compile(r"[_\-/]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_RULEBOOK_STATUS_LINE_RE = re.compile(r"tr[aạ]ng\s*th[aá]i\s*[dđ][oơ]n", re.IGNORECASE)
_MARKDOWN_BOLD_TOKEN_RE = re.compile(r"\*\*([^*]+)\*\*")

OrderStatusCategory = Literal["completed", "cancelled", "returned", "shipping"]


class ColumnCleanResult(TypedDict):
    """Summary of cleaning actions applied to an individual column."""

    col_name: str
    original_sqlite_type: str
    new_sqlite_type: str
    cleaned_from: str | None
    target_format: str | None
    parsed_count: int
    unparsed_count: int
    modified: bool


class TableCleanReport(TypedDict):
    """Cleaning summary for a single base table."""

    table_name: str
    row_count: int
    rebuilt: bool
    subtotal_rows_removed: int
    blank_rows_removed: int
    forward_filled_cells: int
    columns: dict[str, ColumnCleanResult]


class DatabaseCleanReport(TypedDict):
    """Aggregated cleaning report across an entire SQLite database."""

    db_path: str
    tables_rebuilt: int
    columns_cleaned: int
    subtotal_rows_removed: int
    blank_rows_removed: int
    forward_filled_cells: int
    tables: dict[str, TableCleanReport]


def _fold_status_key(val: str) -> str:
    """Fold a raw status string to accent-free, delimiter-normalized lowercase ASCII."""
    s = unicodedata.normalize("NFC", val).strip().lower()
    s = s.strip(".,;:!?-_()[]")
    s = s.replace("đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = _STATUS_DELIM_RE.sub(" ", s)
    return _MULTI_SPACE_RE.sub(" ", s).strip()


def classify_order_status_category(val: str) -> OrderStatusCategory | None:
    """Classify a raw status literal into one of the four canonical order status categories.

    Evaluates anchored whole-string patterns in strict priority order
    (cancelled -> returned -> shipping -> completed) so negative/failed-delivery
    phrases never collide with positive delivery or completion tokens.
    """
    folded = _fold_status_key(val)
    if not folded:
        return None
    if ORDER_STATUS_CANCELLED_REGEX.match(folded):
        return "cancelled"
    if ORDER_STATUS_RETURNED_REGEX.match(folded):
        return "returned"
    if ORDER_STATUS_SHIPPING_REGEX.match(folded):
        return "shipping"
    if ORDER_STATUS_COMPLETED_REGEX.match(folded):
        return "completed"
    return None


def resolve_canonical_status_labels(
    rulebook_path: str | Path | None = None,
) -> dict[str, str]:
    """Resolve canonical order status surface labels from a split rulebook when available.

    Falls back to ``CANONICAL_ORDER_STATUS_LABELS`` for any category not explicitly
    declared in ``rulebook_path`` or when ``rulebook_path`` is omitted/unreadable.
    """
    labels = dict(CANONICAL_ORDER_STATUS_LABELS)
    if not rulebook_path:
        return labels

    path = Path(rulebook_path)
    if not path.is_file():
        return labels

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return labels

    for raw_line in text.splitlines():
        line = unicodedata.normalize("NFC", raw_line)
        if not _RULEBOOK_STATUS_LINE_RE.search(line):
            continue
        bold_tokens = _MARKDOWN_BOLD_TOKEN_RE.findall(line)
        if not bold_tokens:
            continue

        resolved_on_line: dict[str, str] = {}
        for token in bold_tokens:
            clean_token = _MULTI_SPACE_RE.sub(
                " ", unicodedata.normalize("NFC", token).strip()
            ).lower()
            if not clean_token:
                continue
            category = classify_order_status_category(clean_token)
            if category is not None and category not in resolved_on_line:
                resolved_on_line[category] = clean_token

        if len(resolved_on_line) >= DEFAULT_STATUS_CLEAN_MIN_CATEGORIES:
            labels.update(resolved_on_line)
            break

    return labels


def _evaluate_status_value_counts(
    value_counts: dict[str, int],
    min_parse_ratio: float = DEFAULT_CLEAN_MIN_PARSE_RATIO,
    max_distinct: int = DEFAULT_STATUS_CLEAN_MAX_DISTINCT,
    min_categories: int = DEFAULT_STATUS_CLEAN_MIN_CATEGORIES,
) -> tuple[bool, dict[str, OrderStatusCategory]]:
    """Evaluate value-based eligibility gates for order status column normalization.

    Requires:
      1. Bounded folded distinct cardinality (``2 <= distinct_folded <= max_distinct``).
      2. At least ``min_categories`` distinct canonical order status categories matched.
      3. Matched row coverage ``>= min_parse_ratio`` over non-sentinel effective rows.
    """
    effective_counts = {
        raw: cnt
        for raw, cnt in value_counts.items()
        if raw and raw.lower() not in NULL_SENTINEL_STRINGS and cnt > 0
    }
    if not effective_counts:
        return False, {}

    distinct_folded = {_fold_status_key(k) or k.lower() for k in effective_counts}
    if not (2 <= len(distinct_folded) <= max_distinct):
        return False, {}

    total_rows = 0
    mapped_rows = 0
    matched_categories: set[OrderStatusCategory] = set()
    raw_to_cat: dict[str, OrderStatusCategory] = {}

    for raw_val, cnt in effective_counts.items():
        total_rows += cnt
        category = classify_order_status_category(raw_val)
        if category is not None:
            mapped_rows += cnt
            matched_categories.add(category)
            raw_to_cat[raw_val] = category

    if len(matched_categories) < min_categories:
        return False, {}
    if total_rows == 0 or (mapped_rows / total_rows) < min_parse_ratio:
        return False, {}

    return True, raw_to_cat


def _canonicalize_text_series(series: pl.Series) -> pl.Series:
    """Collapse internal whitespace and canonicalize case-only variants in a TEXT series.

    Replaces runs of internal whitespace with a single space, then groups non-null
    values by Unicode lowercase. When a group has multiple surface forms, all rows
    in that group are mapped to the highest-frequency variant, breaking ties by
    first appearance order in the column.
    """
    collapsed = (
        pl.DataFrame({"s": series})
        .select(pl.col("s").str.replace_all(r"\s+", " ").alias("s"))["s"]
    )
    if collapsed.len() - collapsed.null_count() <= 1:
        return collapsed

    df = pl.DataFrame({"s": collapsed}).with_row_index("_idx")
    stats = (
        df.filter(pl.col("s").is_not_null())
        .with_columns(pl.col("s").str.to_lowercase().alias("_lower"))
        .group_by(["_lower", "s"])
        .agg(
            pl.len().alias("_cnt"),
            pl.col("_idx").min().alias("_first_idx"),
        )
    )

    if stats.height == stats["_lower"].n_unique():
        return collapsed

    canonical_map = (
        stats.sort(["_lower", "_cnt", "_first_idx"], descending=[False, True, False])
        .group_by("_lower", maintain_order=False)
        .first()
        .select(["_lower", pl.col("s").alias("_canon")])
    )

    return (
        df.with_columns(pl.col("s").str.to_lowercase().alias("_lower"))
        .join(canonical_map, on="_lower", how="left", maintain_order="left")
        .select(pl.coalesce([pl.col("_canon"), pl.col("s")]).alias("s"))["s"]
    )


def extract_name_tokens(col_name: str) -> set[str]:
    """Tokenize an identifier by whitespace and standard delimiters."""
    cleaned = col_name.lower()
    for delim in ("_", "-", " ", ".", "/", "(", ")", "[", "]"):
        cleaned = cleaned.replace(delim, " ")
    return set(cleaned.split())


def stratified_unique_sample(
    series: pl.Series,
    max_samples: int = DEFAULT_CLEAN_SAMPLE_SIZE,
) -> list[str]:
    """Deterministically sample up to max_samples evenly spaced unique non-null strings."""
    non_null = series.drop_nulls()
    if non_null.len() == 0:
        return []
    uniq = non_null.cast(pl.String).unique(maintain_order=True)
    n = uniq.len()
    if n <= max_samples:
        return [s for s in uniq.to_list() if s]
    if max_samples <= 1:
        first = uniq[0]
        return [first] if first else []
    step = (n - 1) / (max_samples - 1)
    indices = [round(i * step) for i in range(max_samples)]
    return [s for s in uniq.gather(indices).to_list() if s]


def is_json_sample(samples: list[str]) -> bool:
    """Return True if sampled strings represent valid JSON objects or arrays."""
    if not samples:
        return False
    is_candidate = all(
        (
            (v.startswith("{") and v.endswith("}"))
            or (v.startswith("[") and v.endswith("]"))
        )
        and len(v) >= 2
        for v in samples
    )
    if not is_candidate:
        return False
    for cand in samples[:5]:
        try:
            parsed = json.loads(cand)
            if not isinstance(parsed, (dict, list)):
                return False
        except (json.JSONDecodeError, TypeError, ValueError):
            return False
    return True


def is_percent_sample(samples: list[str]) -> bool:
    """Return True if at least half of sampled strings are percentage literals."""
    if not samples:
        return False
    hits = sum(1 for v in samples if PERCENT_STRING_REGEX.match(v))
    return (hits / len(samples)) >= 0.5


def _extract_year_from_table_name(table_name: str) -> int | None:
    """Extract a unique 4-digit year (20xx) from a table/sheet name, or None if absent/ambiguous."""
    if not table_name:
        return None
    years = set(TABLE_YEAR_REGEX.findall(table_name))
    if len(years) == 1:
        return int(next(iter(years)))
    return None


def _is_valid_day_month_pair(val: str, sep: str, is_mdy: bool = False) -> bool:
    """Return True if a two-part numeric date token has valid day and month bounds."""
    parts = val.split(sep)
    if len(parts) != 2:
        return False
    try:
        first, second = int(parts[0]), int(parts[1])
    except ValueError:
        return False
    month, day = (first, second) if is_mdy else (second, first)
    return 1 <= month <= 12 and 1 <= day <= 31


def _detect_date_subtypes(
    samples: list[str],
    col_name: str = "",
    default_year: int | None = None,
    is_mdy: bool = False,
) -> tuple[set[str], float, bool, bool]:
    """Inspect sampled values against the date taxonomy.

    Returns:
        Tuple of (matched_subtypes, match_ratio, allow_excel_serial, allow_no_year).
    """
    if not samples:
        return set(), 0.0, False, False

    explicit_subtypes: set[str] = set()
    explicit_hits = 0
    serial_values: list[int] = []
    no_year_slash_hits = 0
    no_year_dash_hits = 0

    for val in samples:
        if ISO_DATETIME_REGEX.match(val):
            explicit_subtypes.add("ISO_DATETIME")
            explicit_hits += 1
        elif ISO_DATE_REGEX.match(val):
            explicit_subtypes.add("ISO_DATE")
            explicit_hits += 1
        elif SLASH_DATETIME_REGEX.match(val):
            explicit_subtypes.add("SLASH_DATETIME")
            explicit_hits += 1
        elif SLASH_DATE_REGEX.match(val):
            explicit_subtypes.add("SLASH_DATE")
            explicit_hits += 1
        elif SLASH_DATE_SHORT_REGEX.match(val):
            explicit_subtypes.add("SLASH_DATE_SHORT")
            explicit_hits += 1
        elif DASH_DATE_REGEX.match(val):
            explicit_subtypes.add("DASH_DATE")
            explicit_hits += 1
        elif VN_DATE_ABBR_REGEX.match(val):
            explicit_subtypes.add("VN_DATE_ABBR")
            explicit_hits += 1
        elif VN_DATE_FULL_REGEX.match(val):
            explicit_subtypes.add("VN_DATE_FULL")
            explicit_hits += 1
        elif VN_DATE_WEEKDAY_REGEX.match(val):
            explicit_subtypes.add("VN_DATE_WEEKDAY")
            explicit_hits += 1
        elif EN_DATE_ABBR_REGEX.match(val):
            explicit_subtypes.add("EN_DATE_ABBR")
            explicit_hits += 1
        elif EN_DATE_FULL_REGEX.match(val):
            explicit_subtypes.add("EN_DATE_FULL")
            explicit_hits += 1
        elif EN_DATE_WEEKDAY_REGEX.match(val):
            explicit_subtypes.add("EN_DATE_WEEKDAY")
            explicit_hits += 1
        elif EXCEL_SERIAL_REGEX.match(val):
            int_v = int(float(val))
            if EXCEL_SERIAL_MIN <= int_v <= EXCEL_SERIAL_MAX:
                serial_values.append(int_v)
        elif SLASH_DATE_NO_YEAR_REGEX.match(val) and _is_valid_day_month_pair(
            val, "/", is_mdy=is_mdy
        ):
            no_year_slash_hits += 1
        elif DASH_DATE_NO_YEAR_REGEX.match(val) and _is_valid_day_month_pair(
            val, "-", is_mdy=is_mdy
        ):
            no_year_dash_hits += 1

    allow_excel_serial = False
    if serial_values:
        if explicit_subtypes:
            # Mixed with explicit date formats: 100% value-based certainty
            allow_excel_serial = True
        else:
            # Pure 5-digit numbers: require non-monetary distribution + date column name signal
            col_tokens = extract_name_tokens(col_name)
            monetary_ratio = sum(
                1 for v in serial_values if v % MONETARY_MULTIPLE_MODULO == 0
            ) / len(serial_values)
            if (
                bool(col_tokens & DATE_NAME_TOKENS)
                and monetary_ratio < EXCEL_SERIAL_MONETARY_MAX_RATIO
            ):
                allow_excel_serial = True

    subtypes = set(explicit_subtypes)
    total_hits = explicit_hits
    if allow_excel_serial:
        subtypes.add("EXCEL_SERIAL")
        total_hits += len(serial_values)

    allow_no_year = False
    no_year_total = no_year_slash_hits + no_year_dash_hits
    if no_year_total > 0:
        has_explicit_date_context = bool(explicit_subtypes) or allow_excel_serial
        has_named_sheet_year_context = default_year is not None and bool(
            extract_name_tokens(col_name) & DATE_NAME_TOKENS
        )
        if has_explicit_date_context or has_named_sheet_year_context:
            allow_no_year = True
            if no_year_slash_hits > 0:
                subtypes.add("SLASH_DATE_NO_YEAR")
            if no_year_dash_hits > 0:
                subtypes.add("DASH_DATE_NO_YEAR")
            total_hits += no_year_total

    return subtypes, total_hits / len(samples), allow_excel_serial, allow_no_year


def _detect_is_mdy(samples: list[str]) -> bool:
    """Detect whether slash/dash dates in a column follow MDY rather than Vietnamese DMY."""
    dmy_evidence = 0
    mdy_evidence = 0
    for val in samples:
        m = _SLASH_OR_DASH_PAIR_RE.match(val)
        if not m:
            continue
        first = int(m.group(1))
        second = int(m.group(2))
        if first > 12 and 1 <= second <= 12:
            dmy_evidence += 1
        elif second > 12 and 1 <= first <= 12:
            mdy_evidence += 1
    return mdy_evidence > 0 and dmy_evidence == 0


def _detect_number_convention(samples: list[str]) -> str:
    """Disambiguate dot vs comma decimal/thousand conventions at column level.

    Returns:
        'EU_VN' (dot = thousand, comma = decimal) or 'US' (comma = thousand, dot = decimal).
    """
    eu_both = 0
    us_both = 0
    multi_dot = 0
    multi_comma = 0
    dot_non3_dec = 0
    comma_non3_dec = 0
    dot_3_with_curr = 0
    comma_3 = 0

    for raw in samples:
        if (
            SCALED_BILLION_TY_REGEX.match(raw)
            or SCALED_MILLION_TR_REGEX.match(raw)
            or SCALED_THOUSAND_K_REGEX.match(raw)
            or ACCOUNTING_DASH_ZERO_REGEX.match(raw)
        ):
            continue

        s = raw.strip()
        if s.startswith("(") and s.endswith(")"):
            s = s[1:-1].strip()
        has_vnd = bool(_HAS_VND_UNIT_RE.search(s))
        body = re.sub(r"(?i)\s*(?:vnđ|vnd|đ)$", "", s).strip()
        body = body.lstrip("+-").strip()
        if not body:
            continue

        if _EU_BOTH_RE.match(body):
            eu_both += 1
        elif _US_BOTH_RE.match(body):
            us_both += 1
        elif _MULTI_DOT_RE.match(body):
            multi_dot += 1
        elif _MULTI_COMMA_RE.match(body):
            multi_comma += 1
        elif _DOT_NON3_DEC_RE.match(body):
            dot_non3_dec += 1
        elif _COMMA_NON3_DEC_RE.match(body):
            comma_non3_dec += 1
        elif _DOT_3_SINGLE_RE.match(body) and has_vnd:
            dot_3_with_curr += 1
        elif _COMMA_3_SINGLE_RE.match(body):
            comma_3 += 1

    if eu_both > 0 or multi_dot > 0:
        if us_both > eu_both and multi_comma >= multi_dot:
            return "US"
        return "EU_VN"
    if us_both > 0 or multi_comma > 0:
        return "US"
    if dot_non3_dec > 0 and comma_non3_dec == 0:
        return "US"
    if comma_non3_dec > 0 and dot_non3_dec == 0:
        return "EU_VN"
    if dot_3_with_curr > 0:
        return "EU_VN"
    if comma_3 > 0:
        return "US"
    return "US"


def _has_explicit_currency_or_format_markers(samples: list[str]) -> bool:
    """Return True if sampled values include currency units, accounting symbols, or thousand separators."""
    for val in samples:
        if (
            VND_TEXT_REGEX.match(val)
            or VND_SYMBOL_REGEX.match(val)
            or ACCOUNTING_PARENTHESES_REGEX.match(val)
            or SCALED_THOUSAND_K_REGEX.match(val)
            or SCALED_MILLION_TR_REGEX.match(val)
            or SCALED_BILLION_TY_REGEX.match(val)
            or STANDARD_THOUSAND_SEPARATOR_REGEX.match(val)
            or EU_DECIMAL_REGEX.match(val)
        ):
            return True
    return False


def _matches_any_numeric_or_currency(val: str) -> bool:
    """Return True if a single string matches any supported currency or numeric pattern."""
    return bool(
        ACCOUNTING_PARENTHESES_REGEX.match(val)
        or ACCOUNTING_DASH_ZERO_REGEX.match(val)
        or SCALED_BILLION_TY_REGEX.match(val)
        or SCALED_MILLION_TR_REGEX.match(val)
        or SCALED_THOUSAND_K_REGEX.match(val)
        or VND_TEXT_REGEX.match(val)
        or VND_SYMBOL_REGEX.match(val)
        or STANDARD_THOUSAND_SEPARATOR_REGEX.match(val)
        or PLAIN_NUMBER_REGEX.match(val)
        or EU_DECIMAL_REGEX.match(val)
    )


def _has_leading_zero_code(effective_series: pl.Series) -> bool:
    """Return True if any value starts with '0' followed immediately by another digit (e.g. '091...', '00123')."""
    return bool(effective_series.str.contains(r"^0\d").any())


def _passes_value_based_id_guards(
    effective_series: pl.Series,
    min_parse_ratio: float = DEFAULT_CLEAN_MIN_PARSE_RATIO,
) -> bool:
    """Return True if a plain-digit column is safe to convert to numeric without corrupting IDs.

    Guards (100% value-based, zero column-name blacklists):
      1. Leading-Zero Guard: reject if any value matches ^0\\d (phones, zero-padded codes, CCCD).
      2. Precision / Long-Digit Guard: reject if any numeric integer part exceeds MAX_SAFE_INT_DIGITS (15).
      3. Fixed-Length Numeric Code Guard: reject if >= min_parse_ratio values are pure unsigned
         digits sharing a fixed length >= FIXED_NUMERIC_CODE_MIN_LEN (8), e.g. EAN barcodes or
         10-digit tax IDs, even when a few dirty rows are present.
    """
    if effective_series.len() == 0:
        return False

    # 1. Leading-Zero Guard
    if _has_leading_zero_code(effective_series):
        return False

    # 2. Long-Digit Guard (integer digits of numeric entries before optional decimal point)
    numeric_only = effective_series.filter(
        effective_series.str.contains(r"^-?\d+(?:\.\d+)?$")
    )
    if numeric_only.len() > 0:
        int_part = numeric_only.str.replace(r"^-", "").str.replace(r"\.\d+$", "")
        max_int_digits = int_part.str.len_chars().max()
        if max_int_digits is not None and int(max_int_digits) > MAX_SAFE_INT_DIGITS:
            return False

    # 3. Fixed-Length Numeric Code Guard (resilient to < 5% dirty non-digit noise)
    pure_digits = effective_series.filter(effective_series.str.contains(r"^\d+$"))
    if (
        pure_digits.len() > 0
        and (pure_digits.len() / effective_series.len()) >= min_parse_ratio
    ):
        lens = pure_digits.str.len_chars()
        min_len = lens.min()
        max_len = lens.max()
        if (
            min_len is not None
            and max_len is not None
            and int(min_len) == int(max_len)
            and int(min_len) >= FIXED_NUMERIC_CODE_MIN_LEN
        ):
            return False

    return True


def _build_date_parse_expressions(
    col: pl.Expr,
    is_mdy: bool,
    allow_excel_serial: bool,
    default_year: int | None = None,
) -> tuple[pl.Expr, pl.Expr]:
    """Construct vectorized Polars expressions returning (parsed_date, parsed_datetime)."""
    # 1. ISO datetime: YYYY-M-D[ T]H:MM(:SS)?(.fff)?
    iso_dt_parts = col.str.extract_groups(
        r"^(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})[ T](?P<H>\d{1,2}):(?P<M>\d{2})(?::(?P<S>\d{2}))?(?:\.\d+)?$"
    )
    iso_dt = pl.concat_str(
        [
            iso_dt_parts.struct.field("y"),
            pl.lit("-"),
            iso_dt_parts.struct.field("m").str.zfill(2),
            pl.lit("-"),
            iso_dt_parts.struct.field("d").str.zfill(2),
            pl.lit(" "),
            iso_dt_parts.struct.field("H").str.zfill(2),
            pl.lit(":"),
            iso_dt_parts.struct.field("M").str.zfill(2),
            pl.lit(":"),
            iso_dt_parts.struct.field("S").fill_null("00").str.zfill(2),
        ]
    ).str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False)

    # 2. ISO date: YYYY-M-D
    iso_d_parts = col.str.extract_groups(r"^(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})$")
    iso_d = pl.concat_str(
        [
            iso_d_parts.struct.field("y"),
            pl.lit("-"),
            iso_d_parts.struct.field("m").str.zfill(2),
            pl.lit("-"),
            iso_d_parts.struct.field("d").str.zfill(2),
        ]
    ).str.to_date("%Y-%m-%d", strict=False)

    # 3. Slash datetime: a/b/yyyy H:MM(:SS)?
    slash_dt_parts = col.str.extract_groups(
        r"^(?P<a>\d{1,2})/(?P<b>\d{1,2})/(?P<y>\d{2,4})\s+(?P<H>\d{1,2}):(?P<M>\d{2})(?::(?P<S>\d{2}))?$"
    )
    sdt_year = (
        pl.when(slash_dt_parts.struct.field("y").str.len_chars() == 2)
        .then(pl.concat_str([pl.lit("20"), slash_dt_parts.struct.field("y")]))
        .otherwise(slash_dt_parts.struct.field("y"))
    )
    sdt_month = slash_dt_parts.struct.field("a" if is_mdy else "b").str.zfill(2)
    sdt_day = slash_dt_parts.struct.field("b" if is_mdy else "a").str.zfill(2)
    slash_dt = pl.concat_str(
        [
            sdt_year,
            pl.lit("-"),
            sdt_month,
            pl.lit("-"),
            sdt_day,
            pl.lit(" "),
            slash_dt_parts.struct.field("H").str.zfill(2),
            pl.lit(":"),
            slash_dt_parts.struct.field("M").str.zfill(2),
            pl.lit(":"),
            slash_dt_parts.struct.field("S").fill_null("00").str.zfill(2),
        ]
    ).str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False)

    # 4. Slash date (+ optional Vietnamese weekday prefix)
    no_vn_wk = col.str.replace(
        r"(?i)^(?:thứ\s+(?:hai|ba|tư|bốn|năm|sáu|bảy|[2-7])|chủ\s+nhật|cn)[,\s]+",
        "",
    )
    slash_d_parts = no_vn_wk.str.extract_groups(
        r"^(?P<a>\d{1,2})/(?P<b>\d{1,2})/(?P<y>\d{2,4})$"
    )
    sd_year = (
        pl.when(slash_d_parts.struct.field("y").str.len_chars() == 2)
        .then(pl.concat_str([pl.lit("20"), slash_d_parts.struct.field("y")]))
        .otherwise(slash_d_parts.struct.field("y"))
    )
    sd_month = slash_d_parts.struct.field("a" if is_mdy else "b").str.zfill(2)
    sd_day = slash_d_parts.struct.field("b" if is_mdy else "a").str.zfill(2)
    slash_d = pl.concat_str(
        [sd_year, pl.lit("-"), sd_month, pl.lit("-"), sd_day]
    ).str.to_date("%Y-%m-%d", strict=False)

    # 5. Dash date: a-b-yyyy (DMY/MDY)
    dash_d_parts = col.str.extract_groups(
        r"^(?P<a>\d{1,2})-(?P<b>\d{1,2})-(?P<y>\d{2,4})$"
    )
    dd_year = (
        pl.when(dash_d_parts.struct.field("y").str.len_chars() == 2)
        .then(pl.concat_str([pl.lit("20"), dash_d_parts.struct.field("y")]))
        .otherwise(dash_d_parts.struct.field("y"))
    )
    dd_month = dash_d_parts.struct.field("a" if is_mdy else "b").str.zfill(2)
    dd_day = dash_d_parts.struct.field("b" if is_mdy else "a").str.zfill(2)
    dash_d = pl.concat_str(
        [dd_year, pl.lit("-"), dd_month, pl.lit("-"), dd_day]
    ).str.to_date("%Y-%m-%d", strict=False)

    # 6. Vietnamese abbreviated date: d thg m yyyy
    vn_abbr_parts = col.str.extract_groups(
        r"(?i)^(?P<d>\d{1,2})\s+thg\s+(?P<m>\d{1,2})\s+(?P<y>\d{4})$"
    )
    vn_abbr_d = pl.concat_str(
        [
            vn_abbr_parts.struct.field("y"),
            pl.lit("-"),
            vn_abbr_parts.struct.field("m").str.zfill(2),
            pl.lit("-"),
            vn_abbr_parts.struct.field("d").str.zfill(2),
        ]
    ).str.to_date("%Y-%m-%d", strict=False)

    # 7. Vietnamese full date: (ngày) d tháng m (năm) yyyy
    vn_full_parts = col.str.extract_groups(
        r"(?i)^(?:ngày\s+)?(?P<d>\d{1,2})\s+tháng\s+(?P<m>\d{1,2})(?:,?\s+(?:năm\s+)?)?(?P<y>\d{4})$"
    )
    vn_full_d = pl.concat_str(
        [
            vn_full_parts.struct.field("y"),
            pl.lit("-"),
            vn_full_parts.struct.field("m").str.zfill(2),
            pl.lit("-"),
            vn_full_parts.struct.field("d").str.zfill(2),
        ]
    ).str.to_date("%Y-%m-%d", strict=False)

    # 8. English dates (+ optional English weekday prefix)
    en_clean = (
        col.str.replace(
            r"(?i)^(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|wed|thu|fri|sat|sun)[,\s]+",
            "",
        )
        .str.replace_all(r"\s+", " ")
        .str.to_titlecase()
    )
    en_d = pl.coalesce(
        [
            en_clean.str.to_date("%d-%b-%Y", strict=False),
            en_clean.str.to_date("%d-%b-%y", strict=False),
            en_clean.str.to_date("%d %b %Y", strict=False),
            en_clean.str.to_date("%B %d, %Y", strict=False),
            en_clean.str.to_date("%B %d %Y", strict=False),
        ]
    )

    dt_candidates = [iso_dt, slash_dt]
    date_candidates = [iso_d, slash_d, dash_d, vn_abbr_d, vn_full_d, en_d]

    # 8b. Yearless slash/dash dates (d/m or d-m) using resolved sheet/column year
    if default_year is not None:
        year_lit = pl.lit(str(default_year))
        slash_ny_parts = col.str.extract_groups(r"^(?P<a>\d{1,2})/(?P<b>\d{1,2})$")
        slash_ny_d = pl.concat_str(
            [
                year_lit,
                pl.lit("-"),
                slash_ny_parts.struct.field("a" if is_mdy else "b").str.zfill(2),
                pl.lit("-"),
                slash_ny_parts.struct.field("b" if is_mdy else "a").str.zfill(2),
            ]
        ).str.to_date("%Y-%m-%d", strict=False)

        dash_ny_parts = col.str.extract_groups(r"^(?P<a>\d{1,2})-(?P<b>\d{1,2})$")
        dash_ny_d = pl.concat_str(
            [
                year_lit,
                pl.lit("-"),
                dash_ny_parts.struct.field("a" if is_mdy else "b").str.zfill(2),
                pl.lit("-"),
                dash_ny_parts.struct.field("b" if is_mdy else "a").str.zfill(2),
            ]
        ).str.to_date("%Y-%m-%d", strict=False)

        date_candidates.extend([slash_ny_d, dash_ny_d])

    # 9. Excel serial date/datetime
    if allow_excel_serial:
        serial_f = (
            pl.when(col.str.contains(r"^\d{5}(?:\.\d+)?$"))
            .then(col.cast(pl.Float64, strict=False))
            .otherwise(None)
        )
        valid_serial = (
            pl.when(
                (serial_f.floor() >= EXCEL_SERIAL_MIN)
                & (serial_f.floor() <= EXCEL_SERIAL_MAX)
            )
            .then(serial_f)
            .otherwise(None)
        )
        serial_days = valid_serial.floor().cast(pl.Int64, strict=False)
        serial_secs = ((valid_serial - valid_serial.floor()) * 86400.0).round(0).cast(
            pl.Int64, strict=False
        )
        base_dt = pl.lit("1899-12-30 00:00:00").str.to_datetime("%Y-%m-%d %H:%M:%S")
        excel_dt = base_dt + pl.duration(days=serial_days, seconds=serial_secs)
        dt_candidates.append(excel_dt)

    parsed_dt = pl.coalesce(dt_candidates)
    parsed_date = pl.coalesce(date_candidates)
    return parsed_date, parsed_dt


def _build_numeric_parse_expr(col: pl.Expr, convention: str) -> pl.Expr:
    """Construct a row-wise vectorized Polars Float64 parser for VND currencies and numbers."""
    is_dash_zero = col.str.contains(r"(?i)^-\s*(?:đ|vnđ|vnd)?$")
    is_paren = col.str.contains(r"^\(\s*[^-].*\)$")
    inner = (
        pl.when(is_paren)
        .then(col.str.replace(r"^\(\s*", "").str.replace(r"\s*\)$", ""))
        .otherwise(col)
    )

    is_ty = inner.str.contains(
        r"(?i)^-?(?:\d+(?:[,\.]\d+)?\s*(?:tỷ|ty)|\d+\s*(?:tỷ|ty)\s*\d+)(?:\s*(?:vnđ|vnd|đ))?$"
    )
    is_tr = inner.str.contains(
        r"(?i)^-?(?:\d+(?:[,\.]\d+)?\s*(?:tr|triệu)|\d+\s*(?:tr|triệu)\s*\d+)(?:\s*(?:vnđ|vnd|đ))?$"
    )
    is_k = inner.str.contains(
        r"(?i)^-?(?:\d+(?:[,\.]\d+)?\s*k|\d+\s*k\s*\d+)(?:\s*(?:vnđ|vnd|đ))?$"
    )

    def _clean_standard_body(expr: pl.Expr) -> pl.Expr:
        stripped = expr.str.replace_all(r"(?i)(?:vnđ|vnd|đ|\s)", "")
        if convention == "EU_VN":
            normalized = stripped.str.replace_all(r"\.", "").str.replace_all(",", ".")
        else:
            normalized = stripped.str.replace_all(",", "")
        return normalized.cast(pl.Float64, strict=False)

    def _clean_scaled_body(expr: pl.Expr, unit_token: str, multiplier: float) -> pl.Expr:
        body = (
            expr.str.replace(r"(?i)\s*(?:vnđ|vnd|đ)$", "")
            .str.replace(rf"(?i)\s*(?:{unit_token})\s*(\d+)$", ".$1")
            .str.replace(rf"(?i)\s*(?:{unit_token})$", "")
            .str.replace_all(r"\s", "")
            .str.replace_all(",", ".")
        )
        return (body.cast(pl.Float64, strict=False) * multiplier).round(6)

    is_standard_num = inner.str.contains(
        r"(?i)^-?(?:\d{1,3}(?:[,\.]\d{3})*|\d+)(?:[,\.]\d+)?\s*(?:vnđ|vnd|đ)?$"
    )

    magnitude = (
        pl.when(is_ty)
        .then(_clean_scaled_body(inner, "tỷ|ty", 1e9))
        .when(is_tr)
        .then(_clean_scaled_body(inner, "tr|triệu", 1e6))
        .when(is_k)
        .then(_clean_scaled_body(inner, "k", 1e3))
        .when(is_standard_num)
        .then(_clean_standard_body(inner))
        .otherwise(None)
    )

    return (
        pl.when(is_dash_zero)
        .then(pl.lit(0.0))
        .when(is_paren)
        .then(-magnitude)
        .otherwise(magnitude)
    )


class DatabaseCleaner:
    """In-place SQLite cleaner normalizing dates, currencies, numbers, statuses, and text."""

    def __init__(
        self,
        db_path: str | Path,
        min_parse_ratio: float = DEFAULT_CLEAN_MIN_PARSE_RATIO,
        precheck_ratio: float = DEFAULT_CLEAN_PRECHECK_RATIO,
        sample_size: int = DEFAULT_CLEAN_SAMPLE_SIZE,
        rulebook_path: str | Path | None = None,
    ) -> None:
        """Initialize DatabaseCleaner.

        Args:
            db_path: Path to SQLite database file to clean in-place.
            min_parse_ratio: Minimum full-column parse success ratio required to mutate a column.
            precheck_ratio: Minimum sampled pattern ratio to trigger full-column parsing.
            sample_size: Number of stratified unique values inspected during pattern pre-check.
            rulebook_path: Optional split rulebook.md path for resolving canonical status spelling.
        """
        self.db_path = Path(db_path)
        self.min_parse_ratio = min_parse_ratio
        self.precheck_ratio = precheck_ratio
        self.sample_size = sample_size
        self.rulebook_path = Path(rulebook_path) if rulebook_path else None
        self.status_labels = resolve_canonical_status_labels(self.rulebook_path)

    def clean(self) -> DatabaseCleanReport:
        """Clean all base tables in-place while preserving unified VIEWs."""
        if not self.db_path.is_file():
            raise FileNotFoundError(f"Database file not found: {self.db_path}")

        conn = sqlite3.connect(self.db_path, isolation_level=None)
        try:
            cur = conn.cursor()
            cur.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY name ASC;"
            )
            table_names = [r[0] for r in cur.fetchall()]

            cur.execute(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type = 'view' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY name ASC;"
            )
            saved_views: list[tuple[str, str]] = [
                (name, sql) for name, sql in cur.fetchall() if sql
            ]

            partition_groups = self._extract_view_partition_groups(
                table_names, saved_views
            )
            eligible_status_by_tbl, denied_status_by_tbl = (
                self._resolve_partition_group_status_columns(conn, partition_groups)
            )

            tables_report: dict[str, TableCleanReport] = {}
            modified_tables: dict[str, tuple[pl.DataFrame, dict[str, str]]] = {}
            total_cols_cleaned = 0
            total_subtotal_removed = 0
            total_blank_removed = 0
            total_ffill_cells = 0

            for tbl_name in table_names:
                orig_types = self._get_sqlite_column_types(conn, tbl_name)
                df = self._read_table_df(conn, tbl_name)
                (
                    cleaned_df,
                    col_reports,
                    table_modified,
                    subtotal_removed,
                    blank_removed,
                    ffill_cells,
                ) = self._clean_dataframe(
                    df,
                    orig_types,
                    table_name=tbl_name,
                    eligible_status_cols=eligible_status_by_tbl.get(tbl_name),
                    denied_status_cols=denied_status_by_tbl.get(tbl_name),
                )

                rebuilt = table_modified and df.width > 0
                if rebuilt:
                    resolved_sql_types = {
                        c: col_reports[c]["new_sqlite_type"] for c in cleaned_df.columns
                    }
                    modified_tables[tbl_name] = (cleaned_df, resolved_sql_types)

                total_cols_cleaned += sum(1 for r in col_reports.values() if r["modified"])
                total_subtotal_removed += subtotal_removed
                total_blank_removed += blank_removed
                total_ffill_cells += ffill_cells
                tables_report[tbl_name] = {
                    "table_name": tbl_name,
                    "row_count": cleaned_df.height,
                    "rebuilt": rebuilt,
                    "subtotal_rows_removed": subtotal_removed,
                    "blank_rows_removed": blank_removed,
                    "forward_filled_cells": ffill_cells,
                    "columns": col_reports,
                }

            if modified_tables:
                self._apply_atomic_rebuilds(conn, modified_tables, saved_views)

            return {
                "db_path": str(self.db_path),
                "tables_rebuilt": len(modified_tables),
                "columns_cleaned": total_cols_cleaned,
                "subtotal_rows_removed": total_subtotal_removed,
                "blank_rows_removed": total_blank_removed,
                "forward_filled_cells": total_ffill_cells,
                "tables": tables_report,
            }
        finally:
            conn.close()

    @staticmethod
    def _get_sqlite_column_types(
        conn: sqlite3.Connection, table_name: str
    ) -> dict[str, str]:
        """Read declared SQLite column affinities for a table via PRAGMA table_info."""
        cur = conn.cursor()
        cur.execute(f"PRAGMA table_info({quote_ident(table_name)});")
        return {row[1]: (row[2] or "TEXT").upper() for row in cur.fetchall()}

    @staticmethod
    def _read_table_df(conn: sqlite3.Connection, table_name: str) -> pl.DataFrame:
        """Read a SQLite base table into Polars with safe string fallback for mixed types."""
        query = f"SELECT * FROM {quote_ident(table_name)}"
        try:
            return pl.read_database(query, conn, infer_schema_length=None)
        except (sqlite3.Error, pl.exceptions.PolarsError, TypeError, ValueError):
            cur = conn.cursor()
            cur.execute(query)
            col_names = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchall()
            return pl.DataFrame(
                [[str(v) if v is not None else None for v in r] for r in rows],
                schema={c: pl.String for c in col_names},
                orient="row",
            )

    @staticmethod
    def _extract_view_partition_groups(
        table_names: list[str],
        saved_views: list[tuple[str, str]],
    ) -> dict[str, list[str]]:
        """Map each unified VIEW name to its ordered list of >= 2 source partition tables."""
        table_set = set(table_names)
        groups: dict[str, list[str]] = {}
        for view_name, view_sql in saved_views:
            sources: list[str] = []
            for match in VIEW_FROM_REGEX.findall(view_sql):
                raw_name = (
                    match[0].replace('""', '"')
                    if match[0]
                    else (match[1] or match[2] or match[3])
                )
                if raw_name and raw_name in table_set and raw_name not in sources:
                    sources.append(raw_name)
            if len(sources) >= 2:
                groups[view_name] = sources
        return groups

    def _resolve_partition_group_status_columns(
        self,
        conn: sqlite3.Connection,
        partition_groups: dict[str, list[str]],
    ) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
        """Pre-evaluate order status column eligibility across unified VIEW partition groups.

        Aggregating value counts across all sibling partitions guarantees consistent
        normalization even when an individual partition (e.g., a single quiet month)
        contains only one status value.
        """
        eligible_by_table: dict[str, set[str]] = {}
        denied_by_table: dict[str, set[str]] = {}
        if not partition_groups:
            return eligible_by_table, denied_by_table

        cur = conn.cursor()
        for member_tables in partition_groups.values():
            col_counts: dict[str, dict[str, int]] = {}
            col_tables: dict[str, list[str]] = {}

            for tbl_name in member_tables:
                orig_types = self._get_sqlite_column_types(conn, tbl_name)
                quoted_tbl = quote_ident(tbl_name)
                for col_name, sql_type in orig_types.items():
                    if sql_type in ("INTEGER", "REAL"):
                        continue
                    col_tables.setdefault(col_name, []).append(tbl_name)
                    quoted_col = quote_ident(col_name)
                    try:
                        cur.execute(
                            f"SELECT {quoted_col}, COUNT(*) FROM {quoted_tbl} "
                            f"WHERE {quoted_col} IS NOT NULL GROUP BY {quoted_col};"
                        )
                    except sqlite3.Error:
                        continue
                    counts = col_counts.setdefault(col_name, {})
                    for raw_val, cnt in cur.fetchall():
                        if raw_val is None or not cnt:
                            continue
                        norm_val = unicodedata.normalize("NFC", str(raw_val)).strip()
                        if not norm_val or norm_val.lower() in NULL_SENTINEL_STRINGS:
                            continue
                        counts[norm_val] = counts.get(norm_val, 0) + int(cnt)

            for col_name, tbl_list in col_tables.items():
                counts = col_counts.get(col_name, {})
                sample_keys = list(counts.keys())[: self.sample_size]
                if is_json_sample(sample_keys) or is_percent_sample(sample_keys):
                    eligible = False
                else:
                    eligible, _ = _evaluate_status_value_counts(
                        counts,
                        min_parse_ratio=self.min_parse_ratio,
                    )

                target_map = eligible_by_table if eligible else denied_by_table
                for tbl_name in tbl_list:
                    target_map.setdefault(tbl_name, set()).add(col_name)

        return eligible_by_table, denied_by_table

    def _clean_dataframe(
        self,
        df: pl.DataFrame,
        orig_sqlite_types: dict[str, str],
        table_name: str = "",
        eligible_status_cols: set[str] | None = None,
        denied_status_cols: set[str] | None = None,
    ) -> tuple[pl.DataFrame, dict[str, ColumnCleanResult], bool, int, int, int]:
        """Clean columns, drop blank/subtotal rows, forward-fill grouped headers, and report changes."""
        new_series_list: list[pl.Series] = []
        col_reports: dict[str, ColumnCleanResult] = {}
        any_modified = False

        for col_name in df.columns:
            orig_series = df[col_name]
            orig_sql_type = orig_sqlite_types.get(col_name, "TEXT")
            force_status_eligible = bool(
                eligible_status_cols and col_name in eligible_status_cols
            )
            force_status_denied = bool(
                not force_status_eligible
                and denied_status_cols
                and col_name in denied_status_cols
            )
            cleaned_series, report = self._clean_single_column(
                orig_series,
                col_name,
                orig_sql_type,
                table_name=table_name,
                force_status_eligible=force_status_eligible,
                force_status_denied=force_status_denied,
            )
            new_series_list.append(cleaned_series.alias(col_name))
            col_reports[col_name] = report
            if report["modified"]:
                any_modified = True

        cleaned_df = pl.DataFrame(new_series_list) if new_series_list else df
        raw_df_active, cleaned_df, blank_removed = self._drop_blank_rows(df, cleaned_df)
        if blank_removed > 0:
            any_modified = True

        cleaned_df, subtotal_removed = self._drop_subtotal_rows(
            raw_df_active, cleaned_df
        )
        if subtotal_removed > 0:
            any_modified = True

        cleaned_df, ffill_cells = self._forward_fill_grouped_rows(cleaned_df)
        if ffill_cells > 0:
            any_modified = True

        return (
            cleaned_df,
            col_reports,
            any_modified,
            subtotal_removed,
            blank_removed,
            ffill_cells,
        )

    @staticmethod
    def _drop_blank_rows(
        raw_df: pl.DataFrame,
        cleaned_df: pl.DataFrame,
    ) -> tuple[pl.DataFrame, pl.DataFrame, int]:
        """Drop completely empty (all-NULL) rows while keeping raw_df aligned."""
        if cleaned_df.height == 0 or cleaned_df.width == 0:
            return raw_df, cleaned_df, 0

        blank_mask = cleaned_df.select(pl.all_horizontal(pl.all().is_null()).alias("b"))[
            "b"
        ]
        removed_count = int(blank_mask.sum())
        if removed_count == 0:
            return raw_df, cleaned_df, 0

        return raw_df.filter(~blank_mask), cleaned_df.filter(~blank_mask), removed_count

    @staticmethod
    def _drop_subtotal_rows(
        raw_df: pl.DataFrame,
        cleaned_df: pl.DataFrame,
    ) -> tuple[pl.DataFrame, int]:
        """Detect and drop labeled and unlabeled spreadsheet subtotal rows with strict guards.

        A row is removed when:
        - Labeled subtotal: >= 60% of core columns (and >= 2) are NULL, >= 1 numeric column is
          non-null, and >= 1 text column matches a subtotal/summary label prefix; OR
        - Unlabeled subtotal: table has >= 2 dense non-numeric core columns, ALL non-numeric
          columns in the table are NULL on the row, and >= 1 numeric column is non-null.
        Total matched rows must not exceed the defensive 15% table removal cap.
        """
        n_rows = cleaned_df.height
        if (
            n_rows < DEFAULT_SUBTOTAL_MIN_TABLE_ROWS
            or cleaned_df.width < DEFAULT_SUBTOTAL_MIN_CORE_COLS
        ):
            return cleaned_df, 0

        core_cols = [
            col
            for col in cleaned_df.columns
            if ((n_rows - cleaned_df[col].null_count()) / n_rows)
            >= DEFAULT_SUBTOTAL_CORE_COL_MIN_RATIO
        ]
        if len(core_cols) < DEFAULT_SUBTOTAL_MIN_CORE_COLS:
            return cleaned_df, 0

        numeric_cols = [
            col for col in cleaned_df.columns if cleaned_df[col].dtype.is_numeric()
        ]
        if not numeric_cols:
            return cleaned_df, 0

        min_null_cores = max(
            2, math.ceil(len(core_cols) * DEFAULT_SUBTOTAL_ROW_NULL_CORE_RATIO)
        )
        structural_df = cleaned_df.select(
            (
                pl.sum_horizontal([pl.col(c).is_null().cast(pl.UInt32) for c in core_cols])
                >= min_null_cores
            ).alias("sparse_core"),
            pl.any_horizontal([pl.col(c).is_not_null() for c in numeric_cols]).alias(
                "has_numeric"
            ),
        )

        label_pattern = SUBTOTAL_LABEL_REGEX.pattern
        label_masks: list[pl.Series] = []
        for col in cleaned_df.columns:
            if col in raw_df.columns and raw_df[col].dtype == pl.String:
                label_masks.append(
                    raw_df.select(
                        pl.col(col)
                        .str.normalize("NFC")
                        .str.strip_chars()
                        .str.to_lowercase()
                        .str.contains(label_pattern)
                        .fill_null(False)
                        .alias("m")
                    )["m"]
                )
            elif cleaned_df[col].dtype == pl.String:
                label_masks.append(
                    cleaned_df.select(
                        pl.col(col)
                        .str.to_lowercase()
                        .str.contains(label_pattern)
                        .fill_null(False)
                        .alias("m")
                    )["m"]
                )

        if label_masks:
            has_label_series = pl.DataFrame(
                {f"m{i}": s for i, s in enumerate(label_masks)}
            ).select(pl.any_horizontal(pl.all()).alias("has_label"))["has_label"]
            labeled_mask = (
                structural_df["sparse_core"]
                & structural_df["has_numeric"]
                & has_label_series
            )
        else:
            labeled_mask = pl.Series("labeled", [False] * n_rows, dtype=pl.Boolean)

        non_numeric_cols = [
            col for col in cleaned_df.columns if not cleaned_df[col].dtype.is_numeric()
        ]
        non_numeric_core_cols = [
            col for col in core_cols if not cleaned_df[col].dtype.is_numeric()
        ]
        if (
            len(non_numeric_core_cols) >= DEFAULT_UNLABELED_SUBTOTAL_MIN_TEXT_CORE_COLS
            and non_numeric_cols
        ):
            all_non_numeric_null = cleaned_df.select(
                pl.all_horizontal([pl.col(c).is_null() for c in non_numeric_cols]).alias(
                    "all_nn_null"
                )
            )["all_nn_null"]
            unlabeled_mask = all_non_numeric_null & structural_df["has_numeric"]
        else:
            unlabeled_mask = pl.Series("unlabeled", [False] * n_rows, dtype=pl.Boolean)

        subtotal_mask = labeled_mask | unlabeled_mask
        removed_count = int(subtotal_mask.sum())
        if (
            removed_count == 0
            or (removed_count / n_rows) > DEFAULT_SUBTOTAL_MAX_REMOVAL_RATIO
        ):
            return cleaned_df, 0

        return cleaned_df.filter(~subtotal_mask), removed_count

    @staticmethod
    def _forward_fill_grouped_rows(df: pl.DataFrame) -> tuple[pl.DataFrame, int]:
        """Forward-fill merged/grouped Excel header columns onto child detail rows.

        Detects a lockstep group of >= 2 columns sharing an identical (>= 99%) NULL
        bitmap whose row 0 is non-null, accompanied by >= 1 dense detail column
        (>= 95% non-null on the child rows). Fills eligible non-numeric (and ID-like
        integer anchor) header columns strictly within each anchor group boundary
        using ``first().over(group_id)`` so NULLs on header rows (e.g. walk-in
        customers) never leak across orders and additive numeric columns are never
        duplicated.
        """
        n_rows = df.height
        if n_rows < DEFAULT_FFILL_MIN_TABLE_ROWS or df.width < 3:
            return df, 0

        candidates: list[tuple[str, pl.Series]] = []
        for col in df.columns:
            null_count = df[col].null_count()
            null_ratio = null_count / n_rows
            if (
                DEFAULT_FFILL_MIN_NULL_RATIO <= null_ratio <= DEFAULT_FFILL_MAX_NULL_RATIO
                and df[col][0] is not None
            ):
                candidates.append((col, df[col].is_null()))

        if len(candidates) < DEFAULT_FFILL_MIN_ANCHOR_COLS:
            return df, 0

        best_group: list[str] = []
        best_mask: pl.Series | None = None
        for idx_i, (col_i, mask_i) in enumerate(candidates):
            group = [col_i]
            for idx_j, (col_j, mask_j) in enumerate(candidates):
                if idx_i == idx_j:
                    continue
                eq_ratio = float((mask_i == mask_j).mean() or 0.0)
                if eq_ratio >= DEFAULT_FFILL_LOCKSTEP_EQ_RATIO:
                    group.append(col_j)
            if len(group) > len(best_group):
                best_group = group
                best_mask = mask_i

        if len(best_group) < DEFAULT_FFILL_MIN_ANCHOR_COLS or best_mask is None:
            return df, 0

        child_count = int(best_mask.sum())
        if child_count == 0:
            return df, 0

        anchor_set = set(best_group)
        has_dense_detail = any(
            int((df[col].is_not_null() & best_mask).sum()) / child_count
            >= DEFAULT_FFILL_DETAIL_NON_NULL_RATIO
            for col in df.columns
            if col not in anchor_set
        )
        if not has_dense_detail:
            return df, 0

        header_mask = ~best_mask
        fill_cols: list[str] = []
        for col in df.columns:
            series = df[col]
            null_on_children_ratio = int((series.is_null() & best_mask).sum()) / child_count
            if null_on_children_ratio < DEFAULT_FFILL_LOCKSTEP_EQ_RATIO:
                continue

            header_non_null = series.filter(header_mask).drop_nulls()
            if header_non_null.len() == 0:
                continue

            if series.dtype == pl.String:
                fill_cols.append(col)
            elif col in anchor_set and series.dtype.is_integer():
                unique_ratio = header_non_null.n_unique() / header_non_null.len()
                monetary_ratio = float(
                    ((header_non_null % MONETARY_MULTIPLE_MODULO) == 0).mean() or 0.0
                )
                if (
                    unique_ratio >= DEFAULT_FFILL_INT_ID_MIN_UNIQUE_RATIO
                    and monetary_ratio < EXCEL_SERIAL_MONETARY_MAX_RATIO
                ):
                    fill_cols.append(col)

        if not fill_cols:
            return df, 0

        before_nulls = {c: df[c].null_count() for c in fill_cols}
        group_ids = header_mask.cast(pl.UInt32).cum_sum()
        work_df = df.with_columns(
            best_mask.alias("__anchor_null"),
            group_ids.alias("__group_id"),
        )
        filled_df = work_df.with_columns(
            [
                pl.when(pl.col("__anchor_null") & pl.col(c).is_null())
                .then(pl.col(c).first().over("__group_id"))
                .otherwise(pl.col(c))
                .alias(c)
                for c in fill_cols
            ]
        ).drop(["__anchor_null", "__group_id"])

        filled_cells = sum(before_nulls[c] - filled_df[c].null_count() for c in fill_cols)
        return filled_df, int(filled_cells)

    def _clean_single_column(
        self,
        series: pl.Series,
        col_name: str,
        orig_sqlite_type: str,
        table_name: str = "",
        force_status_eligible: bool = False,
        force_status_denied: bool = False,
    ) -> tuple[pl.Series, ColumnCleanResult]:
        """Clean a single Polars Series according to date, numeric/currency, status, and text rules."""
        # Empty table or all-null column: keep as-is
        if series.len() == 0 or series.null_count() == series.len():
            return series, {
                "col_name": col_name,
                "original_sqlite_type": orig_sqlite_type,
                "new_sqlite_type": orig_sqlite_type,
                "cleaned_from": None,
                "target_format": None,
                "parsed_count": 0,
                "unparsed_count": 0,
                "modified": False,
            }

        # Native numeric column: only check pure Excel serial date edge case or affinity sync
        if series.dtype.is_numeric():
            excel_res = self._try_clean_numeric_excel_serial(
                series, col_name, orig_sqlite_type
            )
            if excel_res is not None:
                return excel_res

            new_sql_type = polars_type_to_sqlite(series.dtype)
            affinity_changed = new_sql_type != orig_sqlite_type
            return series, {
                "col_name": col_name,
                "original_sqlite_type": orig_sqlite_type,
                "new_sqlite_type": new_sql_type,
                "cleaned_from": "AFFINITY_SYNC" if affinity_changed else None,
                "target_format": new_sql_type,
                "parsed_count": 0,
                "unparsed_count": 0,
                "modified": affinity_changed,
            }

        # Cast to string and apply Unicode NFC + strip + blank-to-NULL
        raw_str = series.cast(pl.String)
        normalized = pl.DataFrame({"s": raw_str}).select(
            pl.col("s")
            .str.normalize("NFC")
            .str.strip_chars()
            .alias("s")
        ).select(
            pl.when(pl.col("s") == "").then(None).otherwise(pl.col("s")).alias("s")
        )["s"]

        text_changed = not raw_str.equals(normalized, null_equal=True)
        affinity_changed = orig_sqlite_type != "TEXT"

        if normalized.null_count() == normalized.len():
            return normalized, {
                "col_name": col_name,
                "original_sqlite_type": orig_sqlite_type,
                "new_sqlite_type": "TEXT",
                "cleaned_from": "TEXT_NORMALIZED" if text_changed else None,
                "target_format": "EMPTY",
                "parsed_count": 0,
                "unparsed_count": 0,
                "modified": text_changed or affinity_changed,
            }

        samples = stratified_unique_sample(normalized, max_samples=self.sample_size)
        non_sentinel_samples = [
            s for s in samples if s.lower() not in NULL_SENTINEL_STRINGS
        ]

        # Guards: never mutate JSON or percentage columns into dates/numbers
        if is_json_sample(non_sentinel_samples) or is_percent_sample(non_sentinel_samples):
            return normalized, {
                "col_name": col_name,
                "original_sqlite_type": orig_sqlite_type,
                "new_sqlite_type": "TEXT",
                "cleaned_from": "TEXT_NORMALIZED" if text_changed else None,
                "target_format": "TEXT",
                "parsed_count": 0,
                "unparsed_count": 0,
                "modified": text_changed or affinity_changed,
            }

        # 1. Try Date / Datetime Cleaning
        date_res = self._try_clean_date_column(
            raw_str=raw_str,
            normalized=normalized,
            samples=non_sentinel_samples,
            col_name=col_name,
            orig_sqlite_type=orig_sqlite_type,
            table_name=table_name,
        )
        if date_res is not None:
            return date_res

        # 2. Try Currency / Numeric Cleaning
        num_res = self._try_clean_numeric_column(
            normalized=normalized,
            samples=non_sentinel_samples,
            col_name=col_name,
            orig_sqlite_type=orig_sqlite_type,
        )
        if num_res is not None:
            return num_res

        # 3. Try Order Status Canonicalization (4 canonical rulebook labels)
        status_res = self._try_clean_status_column(
            raw_str=raw_str,
            normalized=normalized,
            col_name=col_name,
            orig_sqlite_type=orig_sqlite_type,
            force_eligible=force_status_eligible,
            force_denied=force_status_denied,
        )
        if status_res is not None:
            return status_res

        # 4. Regular TEXT column (NFC + trim + collapse whitespace + case canonicalization)
        canonical = _canonicalize_text_series(normalized)
        text_changed = not raw_str.equals(canonical, null_equal=True)
        return canonical, {
            "col_name": col_name,
            "original_sqlite_type": orig_sqlite_type,
            "new_sqlite_type": "TEXT",
            "cleaned_from": "TEXT_NORMALIZED" if text_changed else None,
            "target_format": "TEXT",
            "parsed_count": 0,
            "unparsed_count": 0,
            "modified": text_changed or affinity_changed,
        }

    def _try_clean_numeric_excel_serial(
        self,
        series: pl.Series,
        col_name: str,
        orig_sqlite_type: str,
    ) -> tuple[pl.Series, ColumnCleanResult] | None:
        """Convert a native numeric column storing Excel serial dates when guarded by name and distribution."""
        col_tokens = extract_name_tokens(col_name)
        if not (col_tokens & DATE_NAME_TOKENS):
            return None

        non_null = series.drop_nulls().cast(pl.Float64)
        if non_null.len() == 0:
            return None

        in_range = (
            non_null.is_finite()
            & (non_null.floor() >= EXCEL_SERIAL_MIN)
            & (non_null.floor() <= EXCEL_SERIAL_MAX)
        )
        if float(in_range.mean() or 0.0) < self.min_parse_ratio:
            return None

        int_vals = non_null.filter(in_range).floor().cast(pl.Int64)
        monetary_ratio = float(
            ((int_vals % MONETARY_MULTIPLE_MODULO) == 0).mean() or 0.0
        )
        if monetary_ratio >= EXCEL_SERIAL_MONETARY_MAX_RATIO:
            return None

        # Convert Excel serial numbers to ISO dates/datetimes
        df_tmp = pl.DataFrame({"v": series.cast(pl.Float64)})
        valid = (
            pl.when(
                pl.col("v").is_finite()
                & (pl.col("v").floor() >= EXCEL_SERIAL_MIN)
                & (pl.col("v").floor() <= EXCEL_SERIAL_MAX)
            )
            .then(pl.col("v"))
            .otherwise(None)
        )
        days = valid.floor().cast(pl.Int64)
        secs = ((valid - valid.floor()) * 86400.0).round(0).cast(pl.Int64)
        base_dt = pl.lit("1899-12-30 00:00:00").str.to_datetime("%Y-%m-%d %H:%M:%S")
        dt_series = df_tmp.select((base_dt + pl.duration(days=days, seconds=secs)).alias("dt"))["dt"]

        has_time = bool(
            (
                (dt_series.dt.hour() != 0)
                | (dt_series.dt.minute() != 0)
                | (dt_series.dt.second() != 0)
            ).any()
        )
        fmt = "%Y-%m-%d %H:%M:%S" if has_time else "%Y-%m-%d"
        iso_series = dt_series.dt.to_string(fmt)
        parsed_count = int(iso_series.is_not_null().sum())
        unparsed_count = int(non_null.len() - parsed_count)

        return iso_series, {
            "col_name": col_name,
            "original_sqlite_type": orig_sqlite_type,
            "new_sqlite_type": "TEXT",
            "cleaned_from": "EXCEL_SERIAL",
            "target_format": "ISO_DATETIME" if has_time else "ISO_DATE",
            "parsed_count": parsed_count,
            "unparsed_count": unparsed_count,
            "modified": True,
        }

    def _try_clean_date_column(
        self,
        raw_str: pl.Series,
        normalized: pl.Series,
        samples: list[str],
        col_name: str,
        orig_sqlite_type: str,
        table_name: str = "",
    ) -> tuple[pl.Series, ColumnCleanResult] | None:
        """Attempt full-column multi-format date/datetime parsing with strict coverage gate."""
        date_sentinels = NULL_SENTINEL_STRINGS | {"-"}
        clean_samples = [s for s in samples if s.lower() not in date_sentinels]
        table_year = _extract_year_from_table_name(table_name)
        is_mdy = _detect_is_mdy(clean_samples)
        subtypes, ratio, allow_excel_serial, allow_no_year = _detect_date_subtypes(
            clean_samples,
            col_name=col_name,
            default_year=table_year,
            is_mdy=is_mdy,
        )
        if not subtypes or ratio < self.precheck_ratio:
            return None

        resolved_year: int | None = table_year if allow_no_year else None
        parsed_date_expr, parsed_dt_expr = _build_date_parse_expressions(
            pl.col("s"),
            is_mdy=is_mdy,
            allow_excel_serial=allow_excel_serial,
            default_year=resolved_year,
        )

        df_eval = pl.DataFrame({"s": normalized}).select(
            pl.col("s"),
            parsed_date_expr.alias("d"),
            parsed_dt_expr.alias("dt"),
            (
                pl.col("s").is_not_null()
                & ~pl.col("s").str.to_lowercase().is_in(list(date_sentinels))
            ).alias("effective"),
        )

        # If yearless dates are present without a sheet year, infer a unanimous year from full dates
        if allow_no_year and resolved_year is None:
            inferred_years = (
                df_eval.select(
                    pl.coalesce([pl.col("d").dt.year(), pl.col("dt").dt.year()]).alias(
                        "yr"
                    )
                )["yr"]
                .drop_nulls()
                .unique()
                .to_list()
            )
            if len(inferred_years) == 1:
                resolved_year = int(inferred_years[0])
                parsed_date_expr, parsed_dt_expr = _build_date_parse_expressions(
                    pl.col("s"),
                    is_mdy=is_mdy,
                    allow_excel_serial=allow_excel_serial,
                    default_year=resolved_year,
                )
                df_eval = pl.DataFrame({"s": normalized}).select(
                    pl.col("s"),
                    parsed_date_expr.alias("d"),
                    parsed_dt_expr.alias("dt"),
                    (
                        pl.col("s").is_not_null()
                        & ~pl.col("s").str.to_lowercase().is_in(list(date_sentinels))
                    ).alias("effective"),
                )

        effective_count = int(df_eval["effective"].sum())
        if effective_count == 0:
            return None

        has_parsed = df_eval.select(
            (pl.col("d").is_not_null() | pl.col("dt").is_not_null()).alias("ok")
        )["ok"]
        parsed_count = int((has_parsed & df_eval["effective"]).sum())
        if (parsed_count / effective_count) < self.min_parse_ratio:
            return None

        dt_col = df_eval["dt"]
        has_nonzero_time = bool(
            (
                dt_col.is_not_null()
                & (
                    (dt_col.dt.hour() != 0)
                    | (dt_col.dt.minute() != 0)
                    | (dt_col.dt.second() != 0)
                )
            ).any()
        )

        if has_nonzero_time:
            iso_series = df_eval.select(
                pl.coalesce(
                    [
                        pl.col("dt").dt.to_string("%Y-%m-%d %H:%M:%S"),
                        pl.concat_str(
                            [pl.col("d").dt.to_string("%Y-%m-%d"), pl.lit(" 00:00:00")]
                        ),
                    ]
                ).alias("iso")
            )["iso"]
            target_format = "ISO_DATETIME"
        else:
            iso_series = df_eval.select(
                pl.coalesce(
                    [
                        pl.col("d").dt.to_string("%Y-%m-%d"),
                        pl.col("dt").dt.to_string("%Y-%m-%d"),
                    ]
                ).alias("iso")
            )["iso"]
            target_format = "ISO_DATE"

        # Null out unparsed sentinel/non-date rows cleanly
        final_series = pl.DataFrame({"iso": iso_series, "eff": df_eval["effective"]}).select(
            pl.when(pl.col("eff")).then(pl.col("iso")).otherwise(None).alias("iso")
        )["iso"]

        unparsed_count = effective_count - parsed_count
        values_changed = not raw_str.equals(final_series, null_equal=True)
        affinity_changed = orig_sqlite_type != "TEXT"
        modified = values_changed or affinity_changed

        cleaned_from: str | None = None
        if modified:
            if len(subtypes) > 1:
                cleaned_from = "DATE_MIXED"
            else:
                cleaned_from = next(iter(subtypes))

        return final_series, {
            "col_name": col_name,
            "original_sqlite_type": orig_sqlite_type,
            "new_sqlite_type": "TEXT",
            "cleaned_from": cleaned_from,
            "target_format": target_format,
            "parsed_count": parsed_count,
            "unparsed_count": unparsed_count,
            "modified": modified,
        }

    def _try_clean_numeric_column(
        self,
        normalized: pl.Series,
        samples: list[str],
        col_name: str,
        orig_sqlite_type: str,
    ) -> tuple[pl.Series, ColumnCleanResult] | None:
        """Attempt full-column row-wise currency/numeric parsing with value-based ID guards."""
        if not samples:
            return None

        non_dash_samples = [
            s for s in samples if not ACCOUNTING_DASH_ZERO_REGEX.match(s)
        ]
        if not non_dash_samples:
            return None

        # Evaluate precheck strictly on non-dash samples so dash-only placeholders cannot trigger numeric conversion
        hits = sum(1 for s in non_dash_samples if _matches_any_numeric_or_currency(s))
        if (hits / len(non_dash_samples)) < self.precheck_ratio:
            return None

        has_explicit_currency = _has_explicit_currency_or_format_markers(non_dash_samples)

        effective_mask = normalized.is_not_null() & ~normalized.str.to_lowercase().is_in(
            list(NULL_SENTINEL_STRINGS)
        )
        effective_series = normalized.filter(effective_mask)
        effective_count = effective_series.len()
        if effective_count == 0:
            return None

        # Unconditional Leading-Zero Guard: protects phones/zero-padded codes even if dotted (e.g. '091.234.567')
        if _has_leading_zero_code(effective_series):
            return None

        # Additional value-based identifier guards for plain-digit strings without currency/separator markers
        if not has_explicit_currency and not _passes_value_based_id_guards(
            effective_series, min_parse_ratio=self.min_parse_ratio
        ):
            return None

        convention = _detect_number_convention(non_dash_samples)
        parse_expr = _build_numeric_parse_expr(pl.col("s"), convention=convention)
        is_dash_expr = pl.col("s").str.contains(r"(?i)^-\s*(?:đ|vnđ|vnd)?$")

        df_eval = pl.DataFrame({"s": normalized, "eff": effective_mask}).select(
            pl.when(pl.col("eff")).then(parse_expr).otherwise(None).alias("num"),
            pl.col("eff"),
            (pl.col("eff") & ~is_dash_expr).alias("non_dash_eff"),
        )
        num_col = df_eval["num"]

        # Reject if non-dash values are absent or fail the parse coverage gate independently of '-' placeholders
        non_dash_effective_count = int(df_eval["non_dash_eff"].sum())
        if non_dash_effective_count == 0:
            return None

        finite_mask = num_col.is_not_null() & num_col.is_finite()
        parsed_count = int((finite_mask & df_eval["eff"]).sum())
        non_dash_parsed_count = int((finite_mask & df_eval["non_dash_eff"]).sum())
        if (
            (parsed_count / effective_count) < self.min_parse_ratio
            or (non_dash_parsed_count / non_dash_effective_count) < self.min_parse_ratio
        ):
            return None

        cleaned_f64 = pl.DataFrame({"num": num_col, "ok": finite_mask}).select(
            pl.when(pl.col("ok")).then(pl.col("num")).otherwise(None).alias("num")
        )["num"]

        non_null_f64 = cleaned_f64.drop_nulls()
        if non_null_f64.len() == 0:
            return None

        is_all_int = bool(
            (
                (non_null_f64 == non_null_f64.floor())
                & (non_null_f64 >= -_MAX_SAFE_INT64_FLOAT)
                & (non_null_f64 <= _MAX_SAFE_INT64_FLOAT)
            ).all()
        )

        if is_all_int:
            final_series = cleaned_f64.cast(pl.Int64)
            new_sql_type = "INTEGER"
        else:
            final_series = cleaned_f64
            new_sql_type = "REAL"

        cleaned_from = "CURRENCY" if has_explicit_currency else "NUMERIC_STRING"
        unparsed_count = effective_count - parsed_count

        return final_series, {
            "col_name": col_name,
            "original_sqlite_type": orig_sqlite_type,
            "new_sqlite_type": new_sql_type,
            "cleaned_from": cleaned_from,
            "target_format": new_sql_type,
            "parsed_count": parsed_count,
            "unparsed_count": unparsed_count,
            "modified": True,
        }

    def _try_clean_status_column(
        self,
        raw_str: pl.Series,
        normalized: pl.Series,
        col_name: str,
        orig_sqlite_type: str,
        force_eligible: bool = False,
        force_denied: bool = False,
    ) -> tuple[pl.Series, ColumnCleanResult] | None:
        """Normalize an order status TEXT column to canonical rulebook labels.

        Preserves any unrecognized non-sentinel values verbatim (never converting
        unknown statuses to NULL) and guarantees strict idempotency on repeated runs.
        """
        if force_denied:
            return None

        non_null = normalized.drop_nulls()
        if non_null.len() == 0:
            return None

        vc_df = non_null.value_counts()
        raw_counts: dict[str, int] = dict(
            zip(
                vc_df[non_null.name].to_list(),
                vc_df["count"].to_list(),
                strict=True,
            )
        )
        effective_counts = {
            k: int(v)
            for k, v in raw_counts.items()
            if k and k.lower() not in NULL_SENTINEL_STRINGS and int(v) > 0
        }
        if not effective_counts:
            return None

        if force_eligible:
            raw_to_cat: dict[str, OrderStatusCategory] = {}
            for raw_val in effective_counts:
                cat = classify_order_status_category(raw_val)
                if cat is not None:
                    raw_to_cat[raw_val] = cat
            if not raw_to_cat:
                return None
        else:
            eligible, raw_to_cat = _evaluate_status_value_counts(
                effective_counts,
                min_parse_ratio=self.min_parse_ratio,
            )
            if not eligible or not raw_to_cat:
                return None

        value_map: dict[str, str] = {
            raw_val: self.status_labels[cat] for raw_val, cat in raw_to_cat.items()
        }
        sentinel_list = list(NULL_SENTINEL_STRINGS)

        mapped = pl.DataFrame({"s": normalized}).select(
            pl.when(
                pl.col("s").is_not_null()
                & pl.col("s").str.to_lowercase().is_in(sentinel_list)
            )
            .then(None)
            .otherwise(pl.col("s").replace(value_map))
            .alias("s")
        )["s"]
        final_series = _canonicalize_text_series(mapped)

        parsed_count = sum(effective_counts[k] for k in raw_to_cat)
        values_changed = not raw_str.equals(final_series, null_equal=True)
        affinity_changed = orig_sqlite_type != "TEXT"
        modified = values_changed or affinity_changed

        return final_series, {
            "col_name": col_name,
            "original_sqlite_type": orig_sqlite_type,
            "new_sqlite_type": "TEXT",
            "cleaned_from": "ORDER_STATUS" if modified else None,
            "target_format": "TEXT",
            "parsed_count": parsed_count,
            "unparsed_count": 0,
            "modified": modified,
        }

    @staticmethod
    def _apply_atomic_rebuilds(
        conn: sqlite3.Connection,
        modified_tables: dict[str, tuple[pl.DataFrame, dict[str, str]]],
        saved_views: list[tuple[str, str]],
    ) -> None:
        """Atomically rebuild modified base tables and restore all VIEWs in one transaction."""
        cur = conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            # Drop existing views before swapping base tables
            for view_name, _ in saved_views:
                cur.execute(f"DROP VIEW IF EXISTS {quote_ident(view_name)};")

            for tbl_name, (df, resolved_sql_types) in modified_tables.items():
                tmp_name = f"__clean_tmp_{tbl_name}"
                quoted_tmp = quote_ident(tmp_name)
                quoted_tbl = quote_ident(tbl_name)

                cur.execute(f"DROP TABLE IF EXISTS {quoted_tmp};")
                col_defs = [
                    f"{quote_ident(c)} {resolved_sql_types.get(c, polars_type_to_sqlite(dt))}"
                    for c, dt in zip(df.columns, df.dtypes, strict=True)
                ]
                cur.execute(f"CREATE TABLE {quoted_tmp} ({', '.join(col_defs)});")

                if df.height > 0:
                    placeholders = ", ".join(["?"] * len(df.columns))
                    insert_sql = f"INSERT INTO {quoted_tmp} VALUES ({placeholders})"
                    cur.executemany(insert_sql, df.iter_rows())

                cur.execute(f"DROP TABLE {quoted_tbl};")
                cur.execute(f"ALTER TABLE {quoted_tmp} RENAME TO {quoted_tbl};")

            # Restore all views on top of cleaned base tables
            for _, view_sql in saved_views:
                cur.execute(view_sql)

            cur.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                cur.execute("ROLLBACK;")
            raise


def clean_database(
    db_path: str | Path,
    min_parse_ratio: float = DEFAULT_CLEAN_MIN_PARSE_RATIO,
    precheck_ratio: float = DEFAULT_CLEAN_PRECHECK_RATIO,
    sample_size: int = DEFAULT_CLEAN_SAMPLE_SIZE,
    rulebook_path: str | Path | None = None,
) -> DatabaseCleanReport:
    """Convenience entrypoint to clean a SQLite database in-place."""
    cleaner = DatabaseCleaner(
        db_path=db_path,
        min_parse_ratio=min_parse_ratio,
        precheck_ratio=precheck_ratio,
        sample_size=sample_size,
        rulebook_path=rulebook_path,
    )
    return cleaner.clean()
