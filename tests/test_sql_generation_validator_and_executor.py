"""Unit tests for TYPE+SQL output parsing, read-only SQL validation, and SQLite execution."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

import pytest
import sqlglot

from zaic_2026_datamate.ingestion.sql_utils import max_sql_paren_depth
from zaic_2026_datamate.sql_generation.models import ExecutionResult
from zaic_2026_datamate.sql_generation.sql_validator import (
    SQLValidator,
    parse_typed_sql_output,
)
from zaic_2026_datamate.sql_generation.sqlite_executor import (
    SQLiteExecutor,
    check_execution_anomalies,
    normalize_date_string,
)


def _create_sample_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "shop.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            'CREATE TABLE "Orders" ("id" INTEGER, "name" TEXT, "amount" REAL, "order_date" TEXT)'
        )
        conn.executemany(
            'INSERT INTO "Orders" VALUES (?, ?, ?, ?)',
            [
                (1, "Sản phẩm A", 100.0, "2026-03-01"),
                (2, "Sản phẩm B", 250.5, "2026-03-05"),
                (3, "Sản phẩm C", 50.0, "2026-03-10"),
            ],
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def test_parse_typed_sql_output_standard_and_qwen_prefilled_think() -> None:
    raw_full = (
        "<think>\n1. Tính tổng doanh thu.\n</think>\n"
        'TYPE: number\nSELECT SUM("amount") FROM "Orders";'
    )
    parsed = parse_typed_sql_output(raw_full)
    assert parsed.parse_issues == []
    assert parsed.thinking_trace == "1. Tính tổng doanh thu."
    assert parsed.predicted_type == "number"
    assert parsed.sql == 'SELECT SUM("amount") FROM "Orders"'

    # Qwen3.5 chat template prefills <think>\n so only </think> appears in completion
    raw_no_open = (
        "Suy luận tỉ trọng...\n</think>\n"
        "TYPE: percent\n"
        "```sql\n-- comment\nSELECT 45.25;\n```"
    )
    parsed_qwen = parse_typed_sql_output(raw_no_open)
    assert parsed_qwen.parse_issues == []
    assert parsed_qwen.thinking_trace == "Suy luận tỉ trọng..."
    assert parsed_qwen.predicted_type == "percent"
    assert parsed_qwen.sql == "SELECT 45.25"


def test_parse_typed_sql_output_unclosed_unanswerable_and_abstain_rejection() -> None:
    unclosed = parse_typed_sql_output("<think>Đang suy luận nhưng hết budget...")
    assert unclosed.parse_issues

    no_tags_no_type = parse_typed_sql_output("Đang suy luận không có thẻ đóng hay TYPE")
    assert no_tags_no_type.parse_issues

    unans = parse_typed_sql_output(
        "Kiểm tra bảng không có giá vốn.\n</think>\n"
        "TYPE: unanswerable\n"
        "REASON: CSDL thiếu cột giá vốn hàng bán."
    )
    assert unans.parse_issues == []
    assert unans.predicted_type == "unanswerable"
    assert unans.sql == ""
    assert unans.reason == "CSDL thiếu cột giá vốn hàng bán."

    # LLM must not emit abstain directly
    abstain_attempt = parse_typed_sql_output(
        "Không chắc lắm</think>\nTYPE: abstain\nSELECT 1"
    )
    assert abstain_attempt.parse_issues
    assert "abstain" in abstain_attempt.parse_issues[0]


def test_sql_validator_allows_safe_queries_and_blocks_writes_and_multistatement() -> None:
    validator = SQLValidator()

    valid_queries = [
        'SELECT "name" FROM "Orders" ORDER BY "amount" ASC LIMIT 3',
        'SELECT MIN("order_date") FROM "Orders"',
        'WITH latest AS (SELECT MAX("order_date") AS d FROM "Orders") SELECT * FROM "Orders" WHERE "order_date" = (SELECT d FROM latest)',
        'SELECT "name" || \' - \' || "order_date" FROM "Orders"',
        'SELECT "id" FROM "Orders" UNION SELECT "id" FROM "Orders"',
    ]
    for query in valid_queries:
        res = validator.validate(query)
        assert res.is_valid, f"Expected valid SQL, got issues {res.issues}: {query}"

    blocked_queries = [
        'DROP TABLE "Orders"; SELECT 1',
        'DELETE FROM "Orders"',
        'INSERT INTO "Orders" VALUES (9, "x", 1, "2026-01-01")',
        'UPDATE "Orders" SET "amount" = 0',
        'PRAGMA table_info("Orders")',
        "ATTACH DATABASE '/tmp/x.db' AS x",
        "SELECT 1; SELECT 2",
    ]
    for query in blocked_queries:
        res = validator.validate(query)
        assert not res.is_valid, f"Expected blocked SQL: {query}"


def test_sql_validator_catches_sqlglot_token_error() -> None:
    validator = SQLValidator()
    # Unterminated quote / malformed backtick prose raises sqlglot.errors.TokenError
    malformed_payloads = [
        "SELECT 'unterminated string literal",
        " `col_a` * `col_b` 'unterminated prose",
    ]
    for payload in malformed_payloads:
        res = validator.validate(payload)
        assert not res.is_valid
        assert res.issues
        assert "Lỗi cú pháp SQLite" in res.issues[0]


def test_max_sql_paren_depth_ignores_literals_identifiers_and_comments() -> None:
    assert max_sql_paren_depth('SELECT "a" FROM "t"') == 0
    assert max_sql_paren_depth('SELECT COALESCE(ROUND(SUM("a"), 2), 0) FROM "t"') == 3
    assert max_sql_paren_depth("SELECT " + "COALESCE(" * 40 + '"a"') == 40

    tricky_sql = (
        'SELECT COALESCE("col((1))", `col((2))`, [col((3))], '
        "'text (((with ''escaped'' (((parens)))', "
        "/* block comment (((((((( */ "
        "-- line comment ((((((\n"
        "'ok') FROM \"Orders\""
    )
    assert max_sql_paren_depth(tricky_sql) == 1
    assert max_sql_paren_depth("SELECT 'unterminated ((((((") == 0
    assert max_sql_paren_depth("SELECT /* unterminated ((((((") == 0


def test_sql_validator_rejects_excessive_nesting_depth_pre_parse(
    caplog: pytest.LogCaptureFixture,
) -> None:
    validator = SQLValidator()
    with pytest.raises(ValueError, match="max_paren_depth"):
        SQLValidator(max_paren_depth=0)

    nested_replace = '"name"'
    for _ in range(60):
        nested_replace = f"REPLACE({nested_replace}, 'á', 'a')"
    replace_sql = f'SELECT {nested_replace} FROM "Orders"'

    repetition_sql = "SELECT " + "COALESCE(" * 60 + '"amount"'

    for sql, expected_token in [
        (replace_sql, "REPLACE("),
        (repetition_sql, "COALESCE("),
    ]:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            res = validator.validate(sql)
        assert not res.is_valid
        assert res.issues
        assert "lồng nhau quá sâu" in res.issues[0]
        assert any(
            "nesting depth guardrail" in rec.message and expected_token in rec.message
            for rec in caplog.records
        )


def test_sql_validator_catches_recursion_error(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Real sqlglot RecursionError when pre-parse threshold is raised above crash depth
    permissive_validator = SQLValidator(max_paren_depth=100)
    deep_expr = '"amount"'
    for _ in range(60):
        deep_expr = f"COALESCE({deep_expr}, 0)"
    deep_sql = f'SELECT {deep_expr} FROM "Orders"'

    with caplog.at_level(logging.WARNING):
        res = permissive_validator.validate(deep_sql)
    assert not res.is_valid
    assert res.issues
    assert "lồng nhau quá sâu" in res.issues[0]
    assert any("RecursionError" in rec.message for rec in caplog.records)

    # Defensive catch on simulated RecursionError even for shallow SQL
    caplog.clear()

    def _raise_recursion(*_args: object, **_kwargs: object) -> object:
        raise RecursionError("simulated parser overflow")

    monkeypatch.setattr(sqlglot, "parse", _raise_recursion)
    with caplog.at_level(logging.WARNING):
        res_mock = SQLValidator().validate('SELECT "id" FROM "Orders"')
    assert not res_mock.is_valid
    assert res_mock.issues
    assert "lồng nhau quá sâu" in res_mock.issues[0]
    assert any("RecursionError" in rec.message for rec in caplog.records)


def test_sqlite_executor_readonly_columns_timeout_and_truncation(tmp_path: Path) -> None:
    db_path = _create_sample_db(tmp_path)
    executor = SQLiteExecutor(db_path=db_path, timeout_seconds=5.0, max_rows=2)

    # Read query with real column names + truncation detection
    res = executor.execute('SELECT "id" AS ma_don, "amount" AS doanh_thu FROM "Orders" ORDER BY "id"')
    assert res.success is True
    assert res.columns == ["ma_don", "doanh_thu"]
    assert len(res.rows) == 2
    assert res.truncated is True

    # Write attempt rejected by read-only mode + PRAGMA query_only
    write_res = executor.execute('DELETE FROM "Orders"')
    assert write_res.success is False
    assert write_res.error is not None

    # Real timeout via set_progress_handler on heavy recursive CTE
    fast_timeout_exec = SQLiteExecutor(
        db_path=db_path,
        timeout_seconds=0.05,
        max_rows=500,
        progress_handler_steps=100,
    )
    heavy_sql = (
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 10000000) "
        "SELECT SUM(x) FROM cnt"
    )
    timeout_res = fast_timeout_exec.execute(heavy_sql)
    assert timeout_res.success is False
    assert timeout_res.error is not None
    assert "timeout" in timeout_res.error.lower()


@pytest.mark.parametrize(
    ("execution", "predicted_type", "expected_code"),
    [
        (ExecutionResult(success=True, columns=["c"], rows=[]), "number", "suspicious_empty_or_null"),
        (ExecutionResult(success=True, columns=["c"], rows=[(None,)]), "number", "suspicious_empty_or_null"),
        (ExecutionResult(success=True, columns=["c"], rows=[(None,), (None,)]), "list", "suspicious_empty_or_null"),
        (ExecutionResult(success=True, columns=["c"], rows=[(float("nan"),)]), "number", "invalid_numeric_nan_inf"),
        (ExecutionResult(success=True, columns=["c"], rows=[(float("inf"),)]), "percent", "invalid_numeric_nan_inf"),
        (ExecutionResult(success=True, columns=["c"], rows=[(1,)], truncated=True), "table", "truncated_result"),
        (ExecutionResult(success=True, columns=["a", "b"], rows=[(1, 2)]), "number", "shape_mismatch"),
        (ExecutionResult(success=True, columns=["a"], rows=[(1,), (2,)]), "string", "shape_mismatch"),
        (
            ExecutionResult(success=True, columns=["a", "b"], rows=[("x", 1), ("y", 2)]),
            "list",
            "shape_mismatch",
        ),
        # Multi-number list as 1 row x K cols (rulebook §9) is VALID
        (
            ExecutionResult(success=True, columns=["thung", "lon"], rows=[(3, 10)]),
            "list",
            None,
        ),
        (ExecutionResult(success=True, columns=["d"], rows=[("not-a-date",)]), "date", "invalid_date_format"),
        (ExecutionResult(success=True, columns=["d"], rows=[("2026-03-15 10:20:00",)]), "date", None),
        (ExecutionResult(success=True, columns=["d"], rows=[("2026-3-5 10:20:00",)]), "date", None),
        (ExecutionResult(success=True, columns=["v"], rows=[("nan",)]), "number", "invalid_numeric_nan_inf"),
        (ExecutionResult(success=True, columns=["v"], rows=[("inf",)]), "percent", "invalid_numeric_nan_inf"),
        (ExecutionResult(success=True, columns=["v"], rows=[(0,)]), "number", "suspicious_zero_scalar"),
        (ExecutionResult(success=True, columns=["v"], rows=[(0.0,)]), "percent", "suspicious_zero_scalar"),
        # Boolean 0 is valid false and MUST NOT trigger suspicious_zero_scalar
        (ExecutionResult(success=True, columns=["b"], rows=[(0,)]), "boolean", None),
        (ExecutionResult(success=True, columns=["b"], rows=[("maybe",)]), "boolean", "invalid_boolean_value"),
        (ExecutionResult(success=True, columns=["n"], rows=[("abc",)]), "number", "invalid_numeric_value"),
    ],
)
def test_check_execution_anomalies_matrix(
    execution: ExecutionResult,
    predicted_type: str,
    expected_code: str | None,
) -> None:
    code, _ = check_execution_anomalies(
        execution,
        predicted_type,
        abstain_on_zero_scalar=True,
    )
    assert code == expected_code


def test_normalize_date_string_handles_unpadded_iso_datetime() -> None:
    assert normalize_date_string("2026-3-5 10:20:00") == "2026-03-05"
    assert normalize_date_string("2026-03-15T08:00:00") == "2026-03-15"
    assert normalize_date_string("2026-03") == "2026-03"
    assert normalize_date_string("31/02/2026") is None
