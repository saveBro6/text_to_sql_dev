"""Unit tests for static structural EBNF grammar used in typed SQL generation."""

from __future__ import annotations

import xgrammar as xgr
from xgrammar.testing import _is_grammar_accept_string as grammar_accepts

from zaic_2026_datamate.sql_generation.grammar_builder import (
    ANSWER_SQL_TYPES,
    TYPED_SQL_STRUCTURE_GRAMMAR,
    build_typed_sql_grammar,
)
from zaic_2026_datamate.sql_generation.models import VALID_MODEL_ANSWER_TYPES


def test_answer_sql_types_match_valid_model_answer_types() -> None:
    """Verify EBNF SQL answer types stay synchronized with VALID_MODEL_ANSWER_TYPES."""
    assert set(ANSWER_SQL_TYPES) | {"unanswerable"} == set(VALID_MODEL_ANSWER_TYPES)
    assert "unanswerable" not in ANSWER_SQL_TYPES


def test_build_typed_sql_grammar_returns_constant_for_single_compile_caching() -> None:
    """Verify build_typed_sql_grammar always returns the exact same static grammar string."""
    first = build_typed_sql_grammar()
    second = build_typed_sql_grammar()
    assert first is TYPED_SQL_STRUCTURE_GRAMMAR
    assert second is first
    assert "quoted_ident" not in first


def test_typed_sql_structure_grammar_xgrammar_accept_and_reject() -> None:
    """Compile static structural typed SQL EBNF with xgrammar and verify constraints."""
    compiled = xgr.Grammar.from_ebnf(TYPED_SQL_STRUCTURE_GRAMMAR)

    # Valid SQL across answer types, arbitrary quoted identifiers/aliases, Vietnamese & quotes
    assert grammar_accepts(
        compiled,
        'TYPE: number\n```sql\nSELECT SUM("TongTien") AS "Tổng doanh thu" FROM "DonHang" AS T1 WHERE T1."NgayDat" >= \'2026-01-01\'\n```',
    )
    assert grammar_accepts(
        compiled,
        'TYPE: list\n```sql\nWITH cte1 AS (SELECT "Khách hàng" FROM "DonHang") SELECT * FROM cte1\n```',
    )
    assert grammar_accepts(
        compiled,
        'TYPE: string\n```sql\nSELECT "TenSP" FROM "SanPham" WHERE "MoTa" = \'Man hinh 24" Dell\'\n```',
    )
    assert grammar_accepts(
        compiled,
        'TYPE: date\n```sql\nSELECT MAX("AnyCol") FROM "AnyTable"\n```',
    )
    # Valid unanswerable branch
    assert grammar_accepts(
        compiled,
        "TYPE: unanswerable\nREASON: CSDL thiếu cột giá vốn.",
    )

    # Invalid TYPE rejected (including abstain and placeholder TYPE_2)
    assert not grammar_accepts(
        compiled,
        'TYPE: abstain\n```sql\nSELECT 1\n```',
    )
    assert not grammar_accepts(
        compiled,
        'TYPE: TYPE_2\n```sql\nSELECT 1\n```',
    )
    # Missing ```sql fence rejected
    assert not grammar_accepts(
        compiled,
        'TYPE: date\nSELECT MAX("AnyCol") FROM "AnyTable"',
    )
    # Non-SELECT/WITH, whitespace-only SQL, trailing text, or empty REASON rejected
    assert not grammar_accepts(
        compiled,
        'TYPE: number\n```sql\nDROP TABLE "DonHang"\n```',
    )
    assert not grammar_accepts(
        compiled,
        "TYPE: number\n```sql\nSELECT   \n```",
    )
    assert not grammar_accepts(
        compiled,
        'TYPE: number\n```sql\nSELECT 1\n```\nextra text',
    )
    assert not grammar_accepts(
        compiled,
        "TYPE: unanswerable\nREASON:   ",
    )
