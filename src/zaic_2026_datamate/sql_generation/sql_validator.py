"""Template-safe TYPE+SQL output parser and read-only SQLite AST validator."""

from __future__ import annotations

import logging
import re

import sqlglot
from sqlglot import exp

from zaic_2026_datamate.constants import DEFAULT_SQL_MAX_PAREN_DEPTH
from zaic_2026_datamate.ingestion.sql_utils import max_sql_paren_depth
from zaic_2026_datamate.sql_generation.models import (
    VALID_MODEL_ANSWER_TYPES,
    ParsedSQLOutput,
    ValidationResult,
)

logger = logging.getLogger(__name__)

_OPEN_THINK_RE: re.Pattern[str] = re.compile(r"<think>", re.IGNORECASE)
_CLOSE_THINK_RE: re.Pattern[str] = re.compile(r"</think>", re.IGNORECASE)
_LEADING_OPEN_THINK_RE: re.Pattern[str] = re.compile(r"^\s*<think>\s*", re.IGNORECASE)
_TYPE_LINE_RE: re.Pattern[str] = re.compile(r"^\s*TYPE\s*:\s*(.+?)\s*$", re.IGNORECASE)
_REASON_LINE_RE: re.Pattern[str] = re.compile(
    r"^\s*REASON\s*:\s*(.+?)\s*$",
    re.IGNORECASE,
)
_FENCED_BLOCK_RE: re.Pattern[str] = re.compile(
    r"^\s*```(?:sqlite|sql)?\s*\n?(.*?)\n?\s*```\s*$",
    re.IGNORECASE | re.DOTALL,
)
_LEADING_FENCE_LINE_RE: re.Pattern[str] = re.compile(
    r"^\s*```(?:sqlite|sql)?\s*$",
    re.IGNORECASE,
)
_TRAILING_FENCE_LINE_RE: re.Pattern[str] = re.compile(r"^\s*```\s*$")
_LEADING_BLOCK_COMMENT_RE: re.Pattern[str] = re.compile(
    r"^\s*/\*.*?\*/\s*",
    re.DOTALL,
)
_LEADING_LINE_COMMENT_RE: re.Pattern[str] = re.compile(r"^\s*--[^\n]*(?:\n|$)")
_ALLOWED_ROOT_EXPRESSIONS: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
)


def _build_forbidden_ast_nodes() -> tuple[type[exp.Expression], ...]:
    """Collect forbidden write/DDL/transaction AST expression types safely."""
    candidates = [
        "Insert",
        "Update",
        "Delete",
        "Drop",
        "Alter",
        "Create",
        "Command",
        "Pragma",
        "Transaction",
        "Commit",
        "Rollback",
        "Attach",
        "Detach",
        "Merge",
        "TruncateTable",
    ]
    nodes: list[type[exp.Expression]] = []
    for name in candidates:
        expr_cls = getattr(exp, name, None)
        if isinstance(expr_cls, type) and issubclass(expr_cls, exp.Expression):
            nodes.append(expr_cls)
    return tuple(nodes)


FORBIDDEN_AST_NODES: tuple[type[exp.Expression], ...] = _build_forbidden_ast_nodes()


def strip_sql_fences_and_comments(text: str) -> str:
    """Strip markdown code fences, leading SQL comments, and trailing semicolons.

    Deliberately preserves any leading SQL statements (e.g. ``DROP TABLE ...; SELECT 1``)
    so ``SQLValidator`` can detect and reject write/multi-statement payloads.
    """
    cleaned = text.strip()
    if not cleaned:
        return ""

    fence_match = _FENCED_BLOCK_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        lines = cleaned.splitlines()
        while lines and _LEADING_FENCE_LINE_RE.match(lines[0]):
            lines.pop(0)
        while lines and _TRAILING_FENCE_LINE_RE.match(lines[-1]):
            lines.pop()
        cleaned = "\n".join(lines).strip()

    while True:
        before = cleaned
        cleaned = _LEADING_LINE_COMMENT_RE.sub("", cleaned).strip()
        cleaned = _LEADING_BLOCK_COMMENT_RE.sub("", cleaned).strip()
        if cleaned == before:
            break

    while cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()

    return cleaned


def parse_typed_sql_output(raw_output: str) -> ParsedSQLOutput:
    """Parse ``<think>...</think>`` + ``TYPE: <type>`` + pure SQL / ``REASON:`` output.

    Handles Qwen3/Qwen3.5 chat templates where ``<think>`` is prefilled in the prompt
    so only ``</think>`` appears in the generated completion.
    """
    text = (raw_output or "").strip()
    if not text:
        return ParsedSQLOutput(
            parse_issues=["Đầu ra của mô hình bị rỗng."],
        )

    close_matches = list(_CLOSE_THINK_RE.finditer(text))
    has_open_think = bool(_OPEN_THINK_RE.search(text))

    if close_matches:
        last_close = close_matches[-1]
        raw_thinking = text[: last_close.start()]
        thinking_trace = _LEADING_OPEN_THINK_RE.sub("", raw_thinking).strip()
        payload = text[last_close.end() :].strip()
    elif has_open_think:
        thinking_trace = _LEADING_OPEN_THINK_RE.sub("", text).strip()
        return ParsedSQLOutput(
            thinking_trace=thinking_trace,
            parse_issues=[
                "Đầu ra bị cắt cụt trong quá trình suy luận (<think> chưa đóng)."
            ],
        )
    else:
        has_type_header = any(
            _TYPE_LINE_RE.match(line) for line in text.splitlines()
        )
        if not has_type_header:
            return ParsedSQLOutput(
                thinking_trace=text,
                parse_issues=[
                    "Đầu ra chưa đóng thẻ </think> và thiếu dòng TYPE: <type>."
                ],
            )
        thinking_trace = ""
        payload = text

    if not payload:
        return ParsedSQLOutput(
            thinking_trace=thinking_trace,
            parse_issues=["Phần đầu ra sau thẻ </think> bị rỗng."],
        )

    # Strip outer markdown fence only if the model accidentally wrapped TYPE + SQL together
    payload_lines = payload.splitlines()
    stripped_outer_fence = False
    while payload_lines and not payload_lines[0].strip():
        payload_lines.pop(0)
    while payload_lines and _LEADING_FENCE_LINE_RE.match(payload_lines[0]):
        payload_lines.pop(0)
        stripped_outer_fence = True
    while payload_lines and not payload_lines[-1].strip():
        payload_lines.pop()
    if stripped_outer_fence:
        while payload_lines and not payload_lines[0].strip():
            payload_lines.pop(0)
        while payload_lines and _TRAILING_FENCE_LINE_RE.match(payload_lines[-1]):
            payload_lines.pop()
        while payload_lines and not payload_lines[-1].strip():
            payload_lines.pop()

    if not payload_lines:
        return ParsedSQLOutput(
            thinking_trace=thinking_trace,
            parse_issues=["Không tìm thấy dòng TYPE: <type> sau thẻ </think>."],
        )

    type_match = _TYPE_LINE_RE.match(payload_lines[0])
    if not type_match:
        return ParsedSQLOutput(
            thinking_trace=thinking_trace,
            parse_issues=[
                "Dòng đầu tiên sau thẻ </think> phải có định dạng 'TYPE: <type>'."
            ],
        )

    raw_type = type_match.group(1).strip().strip("`\"'.,;:").lower()
    if raw_type not in VALID_MODEL_ANSWER_TYPES:
        allowed_str = ", ".join(VALID_MODEL_ANSWER_TYPES)
        return ParsedSQLOutput(
            thinking_trace=thinking_trace,
            predicted_type=raw_type or None,
            parse_issues=[
                f"Kiểu TYPE '{raw_type}' không hợp lệ. Chỉ chấp nhận 1 trong 8 giá trị: {allowed_str}."
            ],
        )

    remaining_lines = payload_lines[1:]
    if raw_type == "unanswerable":
        reason_text: str | None = None
        fallback_lines: list[str] = []
        for line in remaining_lines:
            stripped = line.strip()
            if not stripped:
                continue
            reason_match = _REASON_LINE_RE.match(stripped)
            if reason_match:
                reason_text = reason_match.group(1).strip()
                break
            fallback_lines.append(stripped)
        if reason_text is None and fallback_lines:
            reason_text = " ".join(fallback_lines).strip()
        return ParsedSQLOutput(
            thinking_trace=thinking_trace,
            predicted_type="unanswerable",
            sql="",
            reason=reason_text,
            parse_issues=[],
        )

    sql_raw = "\n".join(remaining_lines)
    cleaned_sql = strip_sql_fences_and_comments(sql_raw)
    if not cleaned_sql:
        return ParsedSQLOutput(
            thinking_trace=thinking_trace,
            predicted_type=raw_type,
            sql="",
            parse_issues=[
                f"Thiếu câu truy vấn SQLite sau dòng 'TYPE: {raw_type}'."
            ],
        )

    return ParsedSQLOutput(
        thinking_trace=thinking_trace,
        predicted_type=raw_type,
        sql=cleaned_sql,
        reason=None,
        parse_issues=[],
    )


class SQLValidator:
    """Lightweight read-only SQLite syntax and safety validator using sqlglot."""

    def __init__(
        self,
        *,
        max_paren_depth: int = DEFAULT_SQL_MAX_PAREN_DEPTH,
    ) -> None:
        resolved_depth = int(max_paren_depth)
        if resolved_depth < 1:
            raise ValueError(
                f"max_paren_depth must be >= 1, got {max_paren_depth!r}."
            )
        self.max_paren_depth = resolved_depth

    def validate(self, sql: str) -> ValidationResult:
        """Validate that ``sql`` is a single read-only SQLite SELECT/set-op query."""
        cleaned = strip_sql_fences_and_comments(sql)
        if not cleaned:
            return ValidationResult(
                is_valid=False,
                issues=["Câu truy vấn SQL bị rỗng."],
            )

        paren_depth = max_sql_paren_depth(cleaned)
        if paren_depth > self.max_paren_depth:
            logger.warning(
                "SQL rejected by nesting depth guardrail (max_paren_depth=%d > %d): %s",
                paren_depth,
                self.max_paren_depth,
                cleaned[:500],
            )
            return ValidationResult(
                is_valid=False,
                issues=[
                    (
                        f"Lỗi cú pháp SQLite: Biểu thức SQL lồng nhau quá sâu "
                        f"(độ sâu ngoặc {paren_depth} vượt ngưỡng {self.max_paren_depth}). "
                        f"Hãy viết lại truy vấn đơn giản hơn, tránh lồng quá nhiều hàm liên tiếp."
                    ),
                ],
            )

        try:
            parsed_statements = sqlglot.parse(cleaned, read="sqlite")
        except RecursionError as exc:
            logger.warning(
                "SQL parse failed (%s, max_paren_depth=%d): %s",
                type(exc).__name__,
                paren_depth,
                cleaned[:500],
            )
            return ValidationResult(
                is_valid=False,
                issues=[
                    (
                        "Lỗi cú pháp SQLite: Biểu thức SQL lồng nhau quá sâu vượt giới hạn phân tích cú pháp. "
                        "Hãy viết lại truy vấn đơn giản hơn, tránh lồng quá nhiều hàm liên tiếp."
                    ),
                ],
            )
        except sqlglot.errors.SqlglotError as exc:
            logger.warning(
                "SQL parse failed (%s, max_paren_depth=%d): %s",
                type(exc).__name__,
                paren_depth,
                cleaned[:500],
            )
            return ValidationResult(
                is_valid=False,
                issues=[f"Lỗi cú pháp SQLite: {exc}"],
            )

        non_empty = [stmt for stmt in parsed_statements if stmt is not None]
        if len(non_empty) != 1:
            return ValidationResult(
                is_valid=False,
                issues=[
                    f"Chỉ được phép đúng 1 câu truy vấn SQLite, nhưng phát hiện {len(non_empty)} câu lệnh."
                ],
            )

        root = non_empty[0]
        issues: list[str] = []

        if not isinstance(root, _ALLOWED_ROOT_EXPRESSIONS):
            issues.append(
                f"Chỉ cho phép truy vấn đọc SELECT/WITH/UNION/INTERSECT/EXCEPT, "
                f"không cho phép câu lệnh kiểu {type(root).__name__}."
            )

        for node in root.walk():
            if isinstance(node, FORBIDDEN_AST_NODES):
                issues.append(
                    f"Phát hiện thao tác không được phép trong chế độ chỉ đọc: {type(node).__name__}."
                )
                break

        return ValidationResult(is_valid=not issues, issues=issues)


__all__ = [
    "FORBIDDEN_AST_NODES",
    "SQLValidator",
    "parse_typed_sql_output",
    "strip_sql_fences_and_comments",
]
