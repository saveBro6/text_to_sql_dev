"""Typed data models for SQL generation, execution, self-correction, and submission."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

ModelAnswerType = Literal[
    "number",
    "percent",
    "string",
    "date",
    "boolean",
    "list",
    "table",
    "unanswerable",
]

VALID_MODEL_ANSWER_TYPES: tuple[str, ...] = (
    "number",
    "percent",
    "string",
    "date",
    "boolean",
    "list",
    "table",
    "unanswerable",
)

DataMateAnswerType = Literal[
    "number",
    "percent",
    "string",
    "date",
    "boolean",
    "list",
    "table",
    "unanswerable",
    "abstain",
]

VALID_DATAMATE_TYPES: tuple[str, ...] = (*VALID_MODEL_ANSWER_TYPES, "abstain")

SCALAR_ANSWER_TYPES: frozenset[str] = frozenset({
    "number",
    "percent",
    "string",
    "date",
    "boolean",
})


@dataclass
class QuestionItem:
    """Single input question loaded from questions.jsonl."""

    id: str
    business_id: str
    question: str
    as_of_date: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuestionItem:
        """Create a QuestionItem from a parsed JSON dictionary."""
        return cls(
            id=str(data.get("id", "")),
            business_id=str(data.get("business_id", "")),
            question=str(data.get("question", "")),
            as_of_date=str(data.get("as_of_date", "")),
        )


@dataclass
class ParsedSQLOutput:
    """Structured parse result of a raw LLM completion after </think>."""

    thinking_trace: str = ""
    predicted_type: str | None = None
    sql: str = ""
    reason: str | None = None
    parse_issues: list[str] = field(default_factory=list)


@dataclass
class ValidationResult:
    """Static SQL syntax and read-only safety validation outcome."""

    is_valid: bool
    issues: list[str] = field(default_factory=list)


@dataclass
class ExecutionResult:
    """Outcome of running a read-only SQLite query."""

    success: bool
    error: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    truncated: bool = False
    elapsed_ms: float = 0.0


def _sanitize_json_cell(value: Any) -> Any:
    """Convert an arbitrary SQLite cell into a strictly JSON-serializable primitive."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return str(value)
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(value)
        try:
            return raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return raw_bytes.hex()
    return str(value)


@dataclass
class SQLAttempt:
    """Diagnostic trace for a single SQL generation or self-correction wave."""

    attempt_index: int
    raw_output: str
    thinking_trace: str
    predicted_type: str | None
    extracted_sql: str
    reason: str | None = None
    parse_issues: list[str] = field(default_factory=list)
    validation_issues: list[str] = field(default_factory=list)
    execution_success: bool = False
    execution_error: str | None = None
    row_count: int = 0
    columns: list[str] = field(default_factory=list)
    sample_rows: list[list[Any]] = field(default_factory=list)
    anomaly_code: str | None = None
    anomaly_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize attempt trace to a JSON-safe dictionary."""
        return {
            "attempt_index": self.attempt_index,
            "raw_output": self.raw_output,
            "thinking_trace": self.thinking_trace,
            "predicted_type": self.predicted_type,
            "extracted_sql": self.extracted_sql,
            "reason": self.reason,
            "parse_issues": list(self.parse_issues),
            "validation_issues": list(self.validation_issues),
            "execution_success": self.execution_success,
            "execution_error": self.execution_error,
            "row_count": self.row_count,
            "columns": list(self.columns),
            "sample_rows": [
                [_sanitize_json_cell(cell) for cell in row]
                for row in self.sample_rows
            ],
            "anomaly_code": self.anomaly_code,
            "anomaly_message": self.anomaly_message,
        }


@dataclass
class SQLGenerationResult:
    """Final output of SQLGenerator for one question across all retry waves."""

    initial_sql: str = ""
    final_sql: str = ""
    predicted_type: str | None = None
    reason: str | None = None
    thinking_trace: str = ""
    retry_count: int = 0
    attempts: list[SQLAttempt] = field(default_factory=list)
    execution: ExecutionResult | None = None
    is_valid_syntax: bool = False
    llm_calls: int = 0
    abstain_triggered: bool = False
    abstain_reason: str | None = None
    self_consistency: Any | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize generation outcome to a JSON-safe dictionary."""
        payload: dict[str, Any] = {
            "initial_sql": self.initial_sql,
            "final_sql": self.final_sql,
            "predicted_type": self.predicted_type,
            "reason": self.reason,
            "thinking_trace": self.thinking_trace,
            "retry_count": self.retry_count,
            "is_valid_syntax": self.is_valid_syntax,
            "llm_calls": self.llm_calls,
            "abstain_triggered": self.abstain_triggered,
            "abstain_reason": self.abstain_reason,
            "execution": (
                {
                    "success": self.execution.success,
                    "error": self.execution.error,
                    "columns": list(self.execution.columns),
                    "row_count": len(self.execution.rows),
                    "truncated": self.execution.truncated,
                    "elapsed_ms": round(self.execution.elapsed_ms, 2),
                }
                if self.execution is not None
                else None
            ),
            "attempts": [attempt.to_dict() for attempt in self.attempts],
        }
        if self.self_consistency is not None:
            payload["self_consistency"] = (
                self.self_consistency.to_dict()
                if hasattr(self.self_consistency, "to_dict")
                else self.self_consistency
            )
        return payload


@dataclass
class QuestionSubmission:
    """Formatted submission entry and per-question diagnostic trace."""

    id: str
    type: DataMateAnswerType
    answer: Any = None
    reason: str | None = None
    elapsed_seconds: float = 0.0
    selection_reason: str = ""
    linking_summary: dict[str, Any] = field(default_factory=dict)
    sql_generation: SQLGenerationResult | None = None

    def to_submission_dict(self) -> dict[str, Any]:
        """Format into the exact DataMate JSONL submission contract."""
        if self.type == "abstain":
            return {"id": self.id, "type": "abstain"}
        if self.type == "unanswerable":
            payload: dict[str, Any] = {"id": self.id, "type": "unanswerable"}
            if self.reason and self.reason.strip():
                payload["reason"] = self.reason.strip()
            return payload
        return {
            "id": self.id,
            "type": self.type,
            "answer": self.answer,
        }

    def to_trace_log(self, question_item: QuestionItem) -> dict[str, Any]:
        """Build the per-question diagnostic log stored under /result/logs/<id>.json."""
        return {
            "question_id": question_item.id,
            "business_id": question_item.business_id,
            "as_of_date": question_item.as_of_date,
            "question": question_item.question,
            "final_predicted_type": self.type,
            "final_predicted_answer": self.answer,
            "reason": self.reason,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "selection_reason": self.selection_reason,
            "linking_summary": self.linking_summary,
            "sql_generation": (
                self.sql_generation.to_dict()
                if self.sql_generation is not None
                else None
            ),
        }


__all__ = [
    "SCALAR_ANSWER_TYPES",
    "VALID_DATAMATE_TYPES",
    "VALID_MODEL_ANSWER_TYPES",
    "DataMateAnswerType",
    "ExecutionResult",
    "ModelAnswerType",
    "ParsedSQLOutput",
    "QuestionItem",
    "QuestionSubmission",
    "SQLAttempt",
    "SQLGenerationResult",
    "ValidationResult",
]
