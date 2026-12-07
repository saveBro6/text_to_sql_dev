"""Read-only SQLite execution with wall-clock timeout and anomaly detection."""

from __future__ import annotations

import datetime
import math
import re
import sqlite3
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

from zaic_2026_datamate.constants import (
    DEFAULT_SQL_MAX_ROWS,
    DEFAULT_SQL_TIMEOUT_SECONDS,
    ISO_DATE_REGEX,
    ISO_DATETIME_REGEX,
    SLASH_DATE_REGEX,
)
from zaic_2026_datamate.sql_generation.models import (
    SCALAR_ANSWER_TYPES,
    ExecutionResult,
)

_YEAR_MONTH_RE: re.Pattern[str] = re.compile(r"^\d{4}-(?:0[1-9]|1[0-2])$")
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


def _is_valid_boolean_value(value: Any) -> bool:
    """Return True when a scalar cell can be cleanly converted into a boolean."""
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return not (isinstance(value, float) and (math.isnan(value) or math.isinf(value)))
    if isinstance(value, str):
        lowered = value.strip().lower()
        return lowered in _BOOLEAN_TRUE_STRINGS or lowered in _BOOLEAN_FALSE_STRINGS
    return False


def normalize_date_string(value: Any) -> str | None:
    """Validate and normalize a SQLite date value to ``YYYY-MM-DD`` or ``YYYY-MM``.

    Returns ``None`` if the value cannot be parsed into a valid calendar date.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime.datetime):
        return value.date().isoformat()
    if isinstance(value, datetime.date):
        return value.isoformat()

    text = str(value).strip()
    if not text:
        return None

    if ISO_DATETIME_REGEX.match(text):
        text = re.split(r"[ T]", text, maxsplit=1)[0]

    if ISO_DATE_REGEX.match(text):
        try:
            year, month, day = (int(part) for part in text.split("-"))
            return datetime.date(year, month, day).isoformat()
        except ValueError:
            return None

    if _YEAR_MONTH_RE.match(text):
        return text

    if SLASH_DATE_REGEX.match(text):
        parts = text.split("/")
        if len(parts) == 3:
            try:
                day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
                return datetime.date(year, month, day).isoformat()
            except ValueError:
                return None

    return None


def _parse_numeric_value(value: Any) -> float | None:
    """Parse a scalar cell into float (excluding booleans), or return None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("%"):
        text = text[:-1].strip()
    try:
        return float(text)
    except ValueError:
        return None


def check_execution_anomalies(
    execution: ExecutionResult,
    predicted_type: str | None,
    *,
    abstain_on_zero_scalar: bool = True,
) -> tuple[str | None, str | None]:
    """Inspect a successful SQLite result for contract or suspicious-value anomalies.

    Returns ``(anomaly_code, feedback_message)`` when a retry/guardrail trigger is
    detected, or ``(None, None)`` when the execution result is clean.
    """
    if execution.truncated:
        return (
            "truncated_result",
            (
                f"Truy vấn trả về quá {len(execution.rows)} dòng và bị cắt cụt; "
                "hãy kiểm tra lại điều kiện lọc, GROUP BY hoặc LIMIT."
            ),
        )

    rows = execution.rows
    if not rows or all(all(cell is None for cell in row) for row in rows):
        return (
            "suspicious_empty_or_null",
            (
                "Truy vấn thực thi thành công nhưng trả về 0 dòng hoặc toàn bộ giá trị NULL. "
                "Hãy kiểm tra lại điều kiện lọc ngày (ISO_DATE 'YYYY-MM-DD'), giá trị chuỗi/enum và phép JOIN."
            ),
        )

    for row in rows:
        for cell in row:
            if isinstance(cell, float) and (math.isnan(cell) or math.isinf(cell)):
                return (
                    "invalid_numeric_nan_inf",
                    "Kết quả chứa giá trị NaN hoặc vô cực. Hãy dùng NULLIF(..., 0) khi thực hiện phép chia.",
                )

    num_rows = len(rows)
    num_cols = len(rows[0]) if rows else 0

    if predicted_type in SCALAR_ANSWER_TYPES and (num_rows != 1 or num_cols != 1):
        return (
            "shape_mismatch",
            (
                f"Kiểu '{predicted_type}' yêu cầu kết quả đúng 1 dòng 1 cột, "
                f"nhưng truy vấn trả về {num_rows} dòng × {num_cols} cột."
            ),
        )

    if predicted_type == "list" and num_rows > 1 and num_cols > 1:
        return (
            "shape_mismatch",
            (
                f"Kiểu 'list' chỉ chấp nhận 1 cột nhiều dòng (đặt tiêu chí xếp hạng vào ORDER BY, "
                f"không đưa cột phụ vào SELECT) hoặc 1 dòng nhiều giá trị, nhưng truy vấn trả về "
                f"{num_rows} dòng × {num_cols} cột."
            ),
        )

    if predicted_type == "date" and normalize_date_string(rows[0][0]) is None:
        return (
            "invalid_date_format",
            (
                f"Kiểu 'date' yêu cầu định dạng ISO 'YYYY-MM-DD' hoặc 'YYYY-MM', "
                f"nhưng truy vấn trả về giá trị không hợp lệ: {rows[0][0]!r}."
            ),
        )

    if predicted_type == "boolean" and not _is_valid_boolean_value(rows[0][0]):
        return (
            "invalid_boolean_value",
            (
                f"Kiểu 'boolean' yêu cầu giá trị đúng/sai (1/0, true/false), "
                f"nhưng truy vấn trả về giá trị không hợp lệ: {rows[0][0]!r}."
            ),
        )

    if predicted_type in ("number", "percent"):
        num_val = _parse_numeric_value(rows[0][0])
        if num_val is None:
            return (
                "invalid_numeric_value",
                (
                    f"Kiểu '{predicted_type}' yêu cầu giá trị số, "
                    f"nhưng truy vấn trả về giá trị không phải số: {rows[0][0]!r}."
                ),
            )
        if math.isnan(num_val) or math.isinf(num_val):
            return (
                "invalid_numeric_nan_inf",
                "Kết quả chứa giá trị NaN hoặc vô cực. Hãy dùng NULLIF(..., 0) khi thực hiện phép chia.",
            )
        if abstain_on_zero_scalar and num_val == 0.0:
            return (
                "suspicious_zero_scalar",
                (
                    f"Truy vấn kiểu '{predicted_type}' trả về giá trị 0. "
                    "Hãy kiểm tra xem điều kiện lọc ngày, trạng thái hoặc chuỗi có quá chặt làm kết quả bị rỗng hay không."
                ),
            )

    return None, None


class SQLiteExecutor:
    """Safe read-only SQLite executor with wall-clock progress timeout and row capping."""

    def __init__(
        self,
        db_path: Path | str,
        timeout_seconds: float = DEFAULT_SQL_TIMEOUT_SECONDS,
        max_rows: int = DEFAULT_SQL_MAX_ROWS,
        progress_handler_steps: int = 10_000,
    ) -> None:
        self.db_path = Path(db_path).resolve()
        self.timeout_seconds = max(0.05, float(timeout_seconds))
        self.max_rows = max(1, int(max_rows))
        self.progress_handler_steps = max(1, int(progress_handler_steps))

    def execute(self, sql: str) -> ExecutionResult:
        """Execute a read-only SQLite query and return bounded rows and column names."""
        start = time.perf_counter()
        if not self.db_path.is_file():
            return ExecutionResult(
                success=False,
                error=f"SQLite database file not found: {self.db_path}",
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )

        encoded_path = quote(self.db_path.as_posix(), safe="/:")
        uri = f"file:{encoded_path}?mode=ro"
        conn: sqlite3.Connection | None = None
        timed_out = False

        try:
            conn = sqlite3.connect(uri, uri=True, timeout=self.timeout_seconds)
            conn.execute("PRAGMA query_only = ON;")

            deadline = time.perf_counter() + self.timeout_seconds

            def _check_deadline() -> int:
                nonlocal timed_out
                if time.perf_counter() > deadline:
                    timed_out = True
                    return 1
                return 0

            conn.set_progress_handler(_check_deadline, self.progress_handler_steps)
            cursor = conn.execute(sql)
            columns = [desc[0] for desc in (cursor.description or [])]
            fetched = cursor.fetchmany(self.max_rows + 1)
            truncated = len(fetched) > self.max_rows
            rows = fetched[: self.max_rows]
            return ExecutionResult(
                success=True,
                error=None,
                columns=columns,
                rows=rows,
                truncated=truncated,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )
        except sqlite3.OperationalError as exc:
            if timed_out or "interrupted" in str(exc).lower():
                error_msg = (
                    f"Query execution exceeded timeout ({self.timeout_seconds:.1f}s)."
                )
            else:
                error_msg = f"SQLite OperationalError: {exc}"
            return ExecutionResult(
                success=False,
                error=error_msg,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )
        except sqlite3.Error as exc:
            return ExecutionResult(
                success=False,
                error=f"SQLite Error: {exc}",
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )
        finally:
            if conn is not None:
                try:
                    conn.set_progress_handler(None, 0)
                except sqlite3.Error:
                    pass
                conn.close()


__all__ = [
    "SQLiteExecutor",
    "check_execution_anomalies",
    "normalize_date_string",
]
