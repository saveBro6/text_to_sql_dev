"""Excel header row detection based on cell density, uniqueness, and text dominance."""

from __future__ import annotations

import datetime as dt
import re

import fastexcel
import polars as pl

_PURE_NUMBER_RE = re.compile(r"^[+-]?(?:\d{1,3}(?:[,\.]\d{3})+|\d+)(?:[,\.]\d+)?%?$")
_DATE_LIKE_RE = re.compile(
    r"^(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?$"
)


def _is_text_like_cell(value: object) -> bool:
    """Return True if a cell looks like a textual header label rather than numeric/date data."""
    if isinstance(value, (bool, int, float, dt.date, dt.datetime, dt.time)):
        return False
    text = str(value).strip()
    if not text:
        return False
    return not (_PURE_NUMBER_RE.match(text) or _DATE_LIKE_RE.match(text))


def detect_header_row(
    reader: fastexcel.ExcelReader,
    sheet_name: str | int,
    max_scan_rows: int = 20,
) -> int:
    """Detect the true header row index of an Excel sheet.

    Scores candidate rows based on non-empty count, value uniqueness, and
    text-like cell count, skipping title banners, filter notes, and blank rows
    without domain-specific pattern rules.
    """
    try:
        sample_df = reader.load_sheet(
            sheet_name, header_row=None, n_rows=max_scan_rows
        ).to_polars()
    except (fastexcel.FastExcelError, pl.exceptions.PolarsError, ValueError):
        return 0

    if sample_df.height == 0:
        return 0

    best_row_idx = 0
    best_score = -1

    for r_idx in range(sample_df.height):
        row = sample_df.row(r_idx)
        non_empty_cells = [
            v for v in row if v is not None and str(v).strip() != ""
        ]
        if not non_empty_cells:
            continue

        str_cells = [str(v).strip() for v in non_empty_cells]
        non_empty_count = len(str_cells)
        distinct_count = len(set(str_cells))
        text_like_count = sum(1 for v in non_empty_cells if _is_text_like_cell(v))

        score = non_empty_count * 2 + distinct_count + text_like_count * 2

        if score > best_score:
            best_score = score
            best_row_idx = r_idx

    return best_row_idx
