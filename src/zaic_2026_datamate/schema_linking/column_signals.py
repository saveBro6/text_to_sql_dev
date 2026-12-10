"""Shared column-level semantic signal and distinct-value extraction helpers.

Provides data-agnostic status column detection and complete distinct-value
extraction from profiled column metadata so both DDL formatting and
post-linking key preservation share a single source of truth without circular
imports.
"""

from __future__ import annotations

from typing import Any

from zaic_2026_datamate.constants import (
    STATUS_ENUM_MAX_DISTINCT,
    STATUS_NAME_OR_SUMMARY_REGEX,
    STATUS_VALUE_MIN_HITS,
    STATUS_VALUE_REGEX,
)

_NON_STATUS_DATA_FORMATS: frozenset[str] = frozenset({
    "INTEGER",
    "REAL",
    "ISO_DATE",
    "ISO_DATETIME",
    "EMPTY",
})


def _extract_distinct_count(
    col_meta: dict[str, Any],
    raw_col_meta: dict[str, Any] | None = None,
) -> int | None:
    """Resolve integer distinct_count from col_meta with fallback to raw_col_meta."""
    raw_meta = raw_col_meta if isinstance(raw_col_meta, dict) else {}
    distinct_raw = col_meta.get("distinct_count")
    if distinct_raw is None:
        distinct_raw = raw_meta.get("distinct_count")
    if isinstance(distinct_raw, bool) or not isinstance(distinct_raw, (int, float)):
        return None
    return int(distinct_raw)


def _extract_ordered_raw_values(
    col_meta: dict[str, Any],
    raw_col_meta: dict[str, Any] | None = None,
) -> list[str]:
    """Extract deduplicated non-null values ordered by descending frequency.

    Prioritizes ``top_10_samples`` sorted by descending count (tie-broken
    lexicographically by value) before falling back to ``sample_values``.
    """
    raw_meta = raw_col_meta if isinstance(raw_col_meta, dict) else {}
    raw_items: list[Any] = []

    top_samples = col_meta.get("top_10_samples") or raw_meta.get("top_10_samples")
    if isinstance(top_samples, dict) and top_samples:
        ordered = sorted(
            top_samples.items(),
            key=lambda kv: (
                -(
                    int(kv[1])
                    if isinstance(kv[1], (int, float)) and not isinstance(kv[1], bool)
                    else 0
                ),
                str(kv[0]),
            ),
        )
        raw_items = [k for k, _ in ordered]
    else:
        sample_vals = col_meta.get("sample_values") or raw_meta.get("sample_values")
        if isinstance(sample_vals, (list, tuple)):
            raw_items = list(sample_vals)

    values: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if item is None:
            continue
        text = str(item)
        if text not in seen:
            seen.add(text)
            values.append(text)
    return values


def is_status_column(
    col_name: str,
    col_meta: dict[str, Any],
    raw_col_meta: dict[str, Any] | None = None,
) -> bool:
    """Detect low-cardinality transaction status columns using value-based and semantic signals."""
    raw_meta = raw_col_meta if isinstance(raw_col_meta, dict) else {}
    data_format = str(
        col_meta.get("data_format") or raw_meta.get("data_format") or ""
    ).upper()
    if data_format in _NON_STATUS_DATA_FORMATS:
        return False

    distinct_count = _extract_distinct_count(col_meta, raw_meta)
    if distinct_count is None or not (2 <= distinct_count <= STATUS_ENUM_MAX_DISTINCT):
        return False

    values = _extract_ordered_raw_values(col_meta, raw_meta)
    if not values:
        return False

    hits = sum(1 for val in values if STATUS_VALUE_REGEX.search(val))
    if hits >= STATUS_VALUE_MIN_HITS:
        return True

    if hits >= 1:
        summary_text = " ".join(
            str(part)
            for part in (
                col_name,
                col_meta.get("minimal_profile") or "",
                col_meta.get("maximal_profile") or "",
            )
            if part
        )
        if STATUS_NAME_OR_SUMMARY_REGEX.search(summary_text):
            return True

    return False


def get_full_distinct_values(
    col_meta: dict[str, Any],
    raw_col_meta: dict[str, Any] | None = None,
    max_distinct: int = STATUS_ENUM_MAX_DISTINCT,
) -> list[str] | None:
    """Return all distinct values ordered by frequency when the profile covers every value.

    Returns the deduplicated raw value list only when
    ``2 <= distinct_count <= max_distinct`` and the extracted sample count equals
    ``distinct_count``; otherwise returns ``None``.
    """
    distinct_count = _extract_distinct_count(col_meta, raw_col_meta)
    if distinct_count is None or not (2 <= distinct_count <= max_distinct):
        return None

    values = _extract_ordered_raw_values(col_meta, raw_col_meta)
    if len(values) != distinct_count:
        return None
    return values


__all__ = [
    "get_full_distinct_values",
    "is_status_column",
]
