"""Contract-compliant answer formatter and Abstain Guardrail for DataMate submissions."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any

from zaic_2026_datamate.sql_generation.models import (
    VALID_MODEL_ANSWER_TYPES,
    DataMateAnswerType,
    ExecutionResult,
)
from zaic_2026_datamate.sql_generation.sqlite_executor import normalize_date_string

_NON_ALNUM_SPACE_RE: re.Pattern[str] = re.compile(r"[^\w\s]", re.UNICODE)
_MULTISPACE_RE: re.Pattern[str] = re.compile(r"\s+")
_STRICT_ISO_DATE_OR_MONTH_RE: re.Pattern[str] = re.compile(
    r"^\d{4}-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?$"
)
_BOOLEAN_TRUE_STRINGS: frozenset[str] = frozenset({
    "true",
    "1",
    "t",
    "yes",
    "có",
    "đúng",
})
_BOOLEAN_FALSE_STRINGS: frozenset[str] = frozenset({
    "false",
    "0",
    "f",
    "no",
    "không",
    "sai",
})


def normalize_contract_string(s: str) -> str:
    """Normalize a string according to the DataMate evaluation string matching rules.

    Applies Unicode NFC normalization, lowercases, replaces non-alphanumeric
    characters (except whitespace) with spaces, and collapses whitespace.
    """
    text = unicodedata.normalize("NFC", str(s)).lower()
    text = _NON_ALNUM_SPACE_RE.sub(" ", text)
    text = text.replace("_", " ")
    return _MULTISPACE_RE.sub(" ", text).strip()


def _format_number(value: Any) -> int | float | None:
    """Format a scalar number cell without precision loss on large integers."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        if value == 0.0:
            return 0
        if value.is_integer():
            return int(value)
        rounded = round(value, 2)
        if rounded == 0.0:
            return 0
        return int(rounded) if rounded.is_integer() else rounded

    text = str(value).strip()
    if not text:
        return None
    try:
        num = float(text)
    except ValueError:
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    if num == 0.0:
        return 0
    if num.is_integer():
        return int(num)
    rounded = round(num, 2)
    if rounded == 0.0:
        return 0
    return int(rounded) if rounded.is_integer() else rounded


def _format_percent(value: Any) -> float | None:
    """Format a scalar percent cell to 2 decimals without rescaling by 100."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.endswith("%"):
            text = text[:-1].strip()
        try:
            num = float(text)
        except ValueError:
            return None

    if math.isnan(num) or math.isinf(num):
        return None
    val = round(num, 2)
    return 0.0 if val == 0.0 else val


def _format_boolean(value: Any) -> bool | None:
    """Format a scalar boolean cell from bool, numeric, or Vietnamese/English text."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return bool(value)
    lowered = unicodedata.normalize("NFC", str(value)).strip().lower()
    if lowered in _BOOLEAN_TRUE_STRINGS:
        return True
    if lowered in _BOOLEAN_FALSE_STRINGS:
        return False
    return None


def _format_cell(value: Any) -> tuple[bool, Any]:
    """Format a single list or table cell, returning ``(is_valid, formatted_value)``."""
    if value is None:
        return True, None
    if isinstance(value, bool):
        return True, value
    if isinstance(value, int):
        return True, value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return False, None
        if value == 0.0:
            return True, 0
        if value.is_integer():
            return True, int(value)
        rounded = round(value, 2)
        if rounded == 0.0:
            return True, 0
        return True, (int(rounded) if rounded.is_integer() else rounded)
    return True, unicodedata.normalize("NFC", str(value)).strip()


class ResultFormatter:
    """Format SQLite execution results into DataMate contract answers with Abstain Guardrail."""

    def format_result(
        self,
        execution: ExecutionResult | None,
        target_type: str | None,
        *,
        abstain_triggered: bool = False,
        reason: str | None = None,
    ) -> tuple[DataMateAnswerType, Any, str | None]:
        """Convert an execution result and declared TYPE into a submission tuple.

        Returns:
            ``(final_type, formatted_answer, reason)`` ready for ``QuestionSubmission``.
        """
        if target_type == "unanswerable" and not abstain_triggered:
            clean_reason = (
                unicodedata.normalize("NFC", reason).strip()
                if isinstance(reason, str) and reason.strip()
                else None
            )
            return "unanswerable", None, clean_reason

        if (
            abstain_triggered
            or execution is None
            or not execution.success
            or execution.truncated
            or target_type not in VALID_MODEL_ANSWER_TYPES
            or target_type == "unanswerable"
        ):
            return "abstain", None, None

        rows = execution.rows
        if not rows or all(all(cell is None for cell in row) for row in rows):
            return "abstain", None, None

        if target_type == "number":
            if len(rows) != 1 or len(rows[0]) != 1:
                return "abstain", None, None
            formatted = _format_number(rows[0][0])
            if formatted is None:
                return "abstain", None, None
            return "number", formatted, None

        if target_type == "percent":
            if len(rows) != 1 or len(rows[0]) != 1:
                return "abstain", None, None
            formatted_pct = _format_percent(rows[0][0])
            if formatted_pct is None:
                return "abstain", None, None
            return "percent", formatted_pct, None

        if target_type == "date":
            if len(rows) != 1 or len(rows[0]) != 1:
                return "abstain", None, None
            formatted_date = normalize_date_string(rows[0][0])
            if formatted_date is None:
                return "abstain", None, None
            return "date", formatted_date, None

        if target_type == "boolean":
            if len(rows) != 1 or len(rows[0]) != 1:
                return "abstain", None, None
            formatted_bool = _format_boolean(rows[0][0])
            if formatted_bool is None:
                return "abstain", None, None
            return "boolean", formatted_bool, None

        if target_type == "string":
            if len(rows) != 1 or len(rows[0]) != 1 or rows[0][0] is None:
                return "abstain", None, None
            formatted_str = unicodedata.normalize("NFC", str(rows[0][0])).strip()
            if _STRICT_ISO_DATE_OR_MONTH_RE.fullmatch(formatted_str):
                normalized_date = normalize_date_string(formatted_str)
                if normalized_date == formatted_str:
                    return "date", normalized_date, None
            return "string", formatted_str, None

        if target_type == "list":
            if len(rows) > 1 and len(rows[0]) > 1:
                return "abstain", None, None
            raw_items = list(rows[0]) if (len(rows) == 1 and len(rows[0]) > 1) else [
                row[0] for row in rows
            ]
            formatted_list: list[Any] = []
            for item in raw_items:
                if item is None:
                    continue
                ok, cell_val = _format_cell(item)
                if not ok:
                    return "abstain", None, None
                if cell_val is not None:
                    formatted_list.append(cell_val)
            if not formatted_list:
                return "abstain", None, None
            return "list", formatted_list, None

        if target_type == "table":
            num_cols = len(rows[0])
            if execution.columns and len(execution.columns) == num_cols:
                columns = [
                    unicodedata.normalize("NFC", str(col)).strip() or f"col_{idx + 1}"
                    for idx, col in enumerate(execution.columns)
                ]
            else:
                columns = [f"col_{idx + 1}" for idx in range(num_cols)]

            formatted_rows: list[list[Any]] = []
            for row in rows:
                out_row: list[Any] = []
                for cell in row:
                    ok, cell_val = _format_cell(cell)
                    if not ok:
                        return "abstain", None, None
                    out_row.append(cell_val)
                formatted_rows.append(out_row)
            return "table", {"columns": columns, "rows": formatted_rows}, None

        return "abstain", None, None


__all__ = [
    "ResultFormatter",
    "normalize_contract_string",
]
