"""Global constants for the ZAIC 2026 DataMate pipeline.

Maintains zero internal project dependencies to eliminate circular import risks.
"""

from __future__ import annotations

import re
from pathlib import Path

# Ingestion defaults
DEFAULT_BASE_OUTPUT_DIR: Path = Path("/tmp/zaic_db")

# Database cleaning defaults
DEFAULT_CLEAN_MIN_PARSE_RATIO: float = 0.95
DEFAULT_CLEAN_PRECHECK_RATIO: float = 0.30
DEFAULT_CLEAN_SAMPLE_SIZE: int = 200
MAX_SAFE_INT_DIGITS: int = 15
FIXED_NUMERIC_CODE_MIN_LEN: int = 8
EXCEL_SERIAL_MIN: int = 36526  # 2000-01-01
EXCEL_SERIAL_MAX: int = 55153  # 2050-12-31
EXCEL_SERIAL_MONETARY_MAX_RATIO: float = 0.50

NULL_SENTINEL_STRINGS: frozenset[str] = frozenset({
    "",
    "null",
    "none",
    "nan",
    "n/a",
    "na",
    "#n/a",
    "#value!",
    "#ref!",
    "#div/0!",
    "#name?",
})

# Minimal language-general date tokens used solely as a secondary guard for pure 5-digit Excel serials
DATE_NAME_TOKENS: frozenset[str] = frozenset({
    "ngay",
    "ngày",
    "date",
    "time",
    "thoi",
    "thời",
    "gian",
    "diem",
    "điểm",
    "dob",
    "sinh",
    "han",
    "hạn",
    "created",
    "updated",
    "timestamp",
})

# Date and datetime regex taxonomy
ISO_DATE_REGEX: re.Pattern[str] = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}$")
ISO_DATETIME_REGEX: re.Pattern[str] = re.compile(
    r"^\d{4}-\d{1,2}-\d{1,2}[ T]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?$"
)
SLASH_DATE_REGEX: re.Pattern[str] = re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")
SLASH_DATETIME_REGEX: re.Pattern[str] = re.compile(
    r"^\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}(?::\d{2})?$"
)
SLASH_DATE_SHORT_REGEX: re.Pattern[str] = re.compile(r"^\d{1,2}/\d{1,2}/\d{2}$")
DASH_DATE_REGEX: re.Pattern[str] = re.compile(r"^\d{1,2}-\d{1,2}-\d{2,4}$")
VN_DATE_ABBR_REGEX: re.Pattern[str] = re.compile(
    r"^\d{1,2}\s+thg\s+\d{1,2}\s+\d{4}$",
    re.IGNORECASE,
)
VN_DATE_FULL_REGEX: re.Pattern[str] = re.compile(
    r"^(?:ngày\s+)?\d{1,2}\s+tháng\s+\d{1,2}(?:,?\s+(?:năm\s+)?)?\d{4}$",
    re.IGNORECASE,
)
VN_DATE_WEEKDAY_REGEX: re.Pattern[str] = re.compile(
    r"^(?:thứ\s+(?:hai|ba|tư|bốn|năm|sáu|bảy|[2-7])|chủ\s+nhật|cn)[,\s]+\d{1,2}/\d{1,2}/\d{2,4}$",
    re.IGNORECASE,
)
EN_DATE_ABBR_REGEX: re.Pattern[str] = re.compile(
    r"^\d{1,2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-\d{2,4}$",
    re.IGNORECASE,
)
EN_DATE_FULL_REGEX: re.Pattern[str] = re.compile(
    r"^(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:,\s*|\s+)\d{4}$",
    re.IGNORECASE,
)
EN_DATE_WEEKDAY_REGEX: re.Pattern[str] = re.compile(
    r"^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)[,\s]+\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}$",
    re.IGNORECASE,
)
EXCEL_SERIAL_REGEX: re.Pattern[str] = re.compile(r"^\d{5}(?:\.\d+)?$")

# Currency, numeric, and percentage regex taxonomy
VND_TEXT_REGEX: re.Pattern[str] = re.compile(
    r"^-?(?:\d{1,3}(?:[,\.]\d{3})*|\d+)(?:[,\.]\d+)?\s*(?:vnđ|vnd)$",
    re.IGNORECASE,
)
VND_SYMBOL_REGEX: re.Pattern[str] = re.compile(
    r"^-?(?:\d{1,3}(?:[,\.]\d{3})*|\d+)(?:[,\.]\d+)?\s*đ$",
    re.IGNORECASE,
)
ACCOUNTING_PARENTHESES_REGEX: re.Pattern[str] = re.compile(
    r"^\(\s*(?:\d{1,3}(?:[,\.]\d{3})*|\d+)(?:(?:[,\.]\d+)?\s*(?:(?:k|tr|triệu|tỷ|ty)\s*)?|\s*(?:k|tr|triệu|tỷ|ty)\s*\d+\s*)(?:đ|vnđ|vnd)?\s*\)$",
    re.IGNORECASE,
)
ACCOUNTING_DASH_ZERO_REGEX: re.Pattern[str] = re.compile(
    r"^-\s*(?:đ|vnđ|vnd)?$",
    re.IGNORECASE,
)
SCALED_THOUSAND_K_REGEX: re.Pattern[str] = re.compile(
    r"^-?(?:\d+(?:[,\.]\d+)?\s*k|\d+\s*k\s*\d+)(?:\s*(?:vnđ|vnd|đ))?$",
    re.IGNORECASE,
)
SCALED_MILLION_TR_REGEX: re.Pattern[str] = re.compile(
    r"^-?(?:\d+(?:[,\.]\d+)?\s*(?:tr|triệu)|\d+\s*(?:tr|triệu)\s*\d+)(?:\s*(?:vnđ|vnd|đ))?$",
    re.IGNORECASE,
)
SCALED_BILLION_TY_REGEX: re.Pattern[str] = re.compile(
    r"^-?(?:\d+(?:[,\.]\d+)?\s*(?:tỷ|ty)|\d+\s*(?:tỷ|ty)\s*\d+)(?:\s*(?:vnđ|vnd|đ))?$",
    re.IGNORECASE,
)
STANDARD_THOUSAND_SEPARATOR_REGEX: re.Pattern[str] = re.compile(
    r"^-?[1-9]\d{0,2}(?:[,\.]\d{3})+(?:[,\.]\d+)?$"
)
PLAIN_NUMBER_REGEX: re.Pattern[str] = re.compile(r"^-?\d+(?:\.\d+)?$")
EU_DECIMAL_REGEX: re.Pattern[str] = re.compile(r"^-?\d+,\d+$")
PERCENT_STRING_REGEX: re.Pattern[str] = re.compile(r"^-?\d+(?:[,\.]\d+)?\s*%$")

# Raw profiling and join discovery defaults
VIEW_FROM_REGEX: re.Pattern[str] = re.compile(
    r'FROM\s+(?:"((?:[^"]|"")+)"|`([^`]+)`|\[([^\]]+)\]|([^\s,;]+))',
    re.IGNORECASE,
)
DEFAULT_NUM_PERM: int = 128
DEFAULT_MAX_SAMPLE_VALUES: int = 10000
DEFAULT_EXACT_JOIN_MAX_DISTINCT: int = 100000
DEFAULT_JOIN_CONTAINMENT_THRESHOLD: float = 0.80
DEFAULT_JOIN_MIN_OVERLAP: int = 2
DEFAULT_LOW_CARDINALITY_JOIN_LIMIT: int = 10
MONETARY_MULTIPLE_MODULO: int = 500
MONETARY_MULTIPLE_RATIO_THRESHOLD: float = 0.80
DATE_FORMATS: frozenset[str] = frozenset({"ISO_DATE", "ISO_DATETIME"})

__all__ = [
    "ACCOUNTING_DASH_ZERO_REGEX",
    "ACCOUNTING_PARENTHESES_REGEX",
    "DASH_DATE_REGEX",
    "DATE_FORMATS",
    "DATE_NAME_TOKENS",
    "DEFAULT_BASE_OUTPUT_DIR",
    "DEFAULT_CLEAN_MIN_PARSE_RATIO",
    "DEFAULT_CLEAN_PRECHECK_RATIO",
    "DEFAULT_CLEAN_SAMPLE_SIZE",
    "DEFAULT_EXACT_JOIN_MAX_DISTINCT",
    "DEFAULT_JOIN_CONTAINMENT_THRESHOLD",
    "DEFAULT_JOIN_MIN_OVERLAP",
    "DEFAULT_LOW_CARDINALITY_JOIN_LIMIT",
    "DEFAULT_MAX_SAMPLE_VALUES",
    "DEFAULT_NUM_PERM",
    "EN_DATE_ABBR_REGEX",
    "EN_DATE_FULL_REGEX",
    "EN_DATE_WEEKDAY_REGEX",
    "EU_DECIMAL_REGEX",
    "EXCEL_SERIAL_MAX",
    "EXCEL_SERIAL_MIN",
    "EXCEL_SERIAL_MONETARY_MAX_RATIO",
    "EXCEL_SERIAL_REGEX",
    "FIXED_NUMERIC_CODE_MIN_LEN",
    "ISO_DATETIME_REGEX",
    "ISO_DATE_REGEX",
    "MAX_SAFE_INT_DIGITS",
    "MONETARY_MULTIPLE_MODULO",
    "MONETARY_MULTIPLE_RATIO_THRESHOLD",
    "NULL_SENTINEL_STRINGS",
    "PERCENT_STRING_REGEX",
    "PLAIN_NUMBER_REGEX",
    "SCALED_BILLION_TY_REGEX",
    "SCALED_MILLION_TR_REGEX",
    "SCALED_THOUSAND_K_REGEX",
    "SLASH_DATETIME_REGEX",
    "SLASH_DATE_REGEX",
    "SLASH_DATE_SHORT_REGEX",
    "STANDARD_THOUSAND_SEPARATOR_REGEX",
    "VIEW_FROM_REGEX",
    "VND_SYMBOL_REGEX",
    "VND_TEXT_REGEX",
    "VN_DATE_ABBR_REGEX",
    "VN_DATE_FULL_REGEX",
    "VN_DATE_WEEKDAY_REGEX",
]
