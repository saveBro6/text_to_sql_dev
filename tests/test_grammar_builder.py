"""Unit tests for runtime schema-aware EBNF grammar and JSON schema builders."""

from __future__ import annotations

import xgrammar as xgr
from xgrammar.testing import _is_grammar_accept_string as grammar_accepts

from zaic_2026_datamate.grammar_builder import (
    ANSWER_SQL_TYPES,
    build_column_selection_json_schema,
    build_draft_sql_grammar,
    build_typed_sql_grammar,
    extract_schema_identifiers,
)
from zaic_2026_datamate.sql_generation.models import VALID_MODEL_ANSWER_TYPES


def test_answer_sql_types_match_valid_model_answer_types() -> None:
    """Verify EBNF SQL answer types stay synchronized with VALID_MODEL_ANSWER_TYPES."""
    assert set(ANSWER_SQL_TYPES) | {"unanswerable"} == set(VALID_MODEL_ANSWER_TYPES)
    assert "unanswerable" not in ANSWER_SQL_TYPES


def test_extract_schema_identifiers_handles_tier1_and_tier2_deterministically() -> None:
    """Verify deterministic sorted extraction and Tier-2 remaining-column inclusion."""
    meta = {
        "Orders": {
            "columns": {
                "order_id": {"data_format": "FIXED_CODE"},
                "amount": {"data_format": "NUMERIC"},
                "status": {"data_format": "STRING"},
                "unused_empty": {"data_format": "EMPTY"},
            }
        },
        "Customers": {
            "columns": {
                "customer_id": {"data_format": "FIXED_CODE"},
                "name": {"data_format": "STRING"},
            }
        },
    }

    tier1_only = extract_schema_identifiers(
        ['"Orders"."amount"', "Orders.order_id"],
        processed_metadata=meta,
        include_remaining_columns=False,
    )
    assert tier1_only == ["Orders", "amount", "order_id"]

    with_tier2 = extract_schema_identifiers(
        ['"Orders"."amount"'],
        processed_metadata=meta,
        include_remaining_columns=True,
    )
    assert with_tier2 == ["Orders", "amount", "order_id", "status"]
    assert "unused_empty" not in with_tier2
    assert "Customers" not in with_tier2

    # Flat metadata_profile shape (production format) + raw_profile supplement
    flat_meta = {
        "metadata_profile": {
            "Orders.order_id": {"data_format": "FIXED_CODE"},
            "Orders.amount": {"data_format": "NUMERIC"},
            "Orders.unused_empty": {"data_format": "EMPTY"},
            "Customers.name": {"data_format": "STRING"},
        }
    }
    raw_prof = {
        "tables": {
            "Orders": {
                "columns": {
                    "extra_raw_col": {"data_format": "STRING"},
                }
            }
        }
    }
    flat_with_tier2 = extract_schema_identifiers(
        ['"Orders"."amount"'],
        processed_metadata=flat_meta,
        raw_profile=raw_prof,
        include_remaining_columns=True,
    )
    assert flat_with_tier2 == ["Orders", "amount", "extra_raw_col", "order_id"]


def test_typed_sql_grammar_xgrammar_accept_and_reject() -> None:
    """Compile schema-aware typed SQL EBNF with xgrammar and verify constraints."""
    identifiers = ["DonHang", "NgayDat", "TongTien", "Khách hàng"]
    grammar_str = build_typed_sql_grammar(identifiers, allow_quoted_alias=False)
    compiled = xgr.Grammar.from_ebnf(grammar_str)

    # Valid SQL with schema identifiers and unquoted ASCII aliases/CTEs
    assert grammar_accepts(
        compiled,
        'TYPE: number\n```sql\nSELECT SUM("TongTien") AS total_rev FROM "DonHang" AS T1 WHERE T1."NgayDat" >= \'2026-01-01\'\n```',
    )
    assert grammar_accepts(
        compiled,
        'TYPE: list\n```sql\nWITH cte1 AS (SELECT "Khách hàng" FROM "DonHang") SELECT * FROM cte1\n```',
    )
    # Valid unanswerable branch
    assert grammar_accepts(
        compiled,
        "TYPE: unanswerable\nREASON: CSDL thiếu cột giá vốn.",
    )

    # Hallucinated double-quoted column rejected
    assert not grammar_accepts(
        compiled,
        'TYPE: number\n```sql\nSELECT SUM("Tong_Tien") FROM "DonHang"\n```',
    )
    # Quoted alias rejected when allow_quoted_alias=False
    assert not grammar_accepts(
        compiled,
        'TYPE: number\n```sql\nSELECT SUM("TongTien") AS "Tổng doanh thu" FROM "DonHang"\n```',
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


def test_typed_sql_grammar_allow_quoted_alias_and_unconstrained_mode() -> None:
    """Verify allow_quoted_alias=True and identifier-unconstrained grammar modes."""
    ident_grammar = build_typed_sql_grammar(["DonHang", "TongTien"], allow_quoted_alias=True)
    compiled_alias = xgr.Grammar.from_ebnf(ident_grammar)
    assert grammar_accepts(
        compiled_alias,
        'TYPE: number\n```sql\nSELECT SUM("TongTien") AS "Tổng" FROM "DonHang"\n```',
    )
    assert not grammar_accepts(
        compiled_alias,
        'TYPE: number\n```sql\nSELECT SUM("FakeCol") FROM "DonHang"\n```',
    )

    free_grammar = build_typed_sql_grammar(identifiers=None)
    compiled_free = xgr.Grammar.from_ebnf(free_grammar)
    assert grammar_accepts(
        compiled_free,
        'TYPE: date\n```sql\nSELECT MAX("AnyCol") FROM "AnyTable"\n```',
    )
    assert not grammar_accepts(
        compiled_free,
        "TYPE: date\nSELECT MAX(\"AnyCol\") FROM \"AnyTable\"",
    )


def test_draft_sql_grammar_and_column_selection_json_schema() -> None:
    """Verify schema-linking draft SQL grammar and JSON enum schema."""
    draft_ebnf = build_draft_sql_grammar(["Orders", "amount", "status"])
    compiled = xgr.Grammar.from_ebnf(draft_ebnf)

    assert grammar_accepts(
        compiled,
        '```sql\nSELECT SUM(T1."amount") FROM "Orders" AS T1 WHERE T1."status" = \'Done\'\n```',
    )
    assert not grammar_accepts(
        compiled,
        '```sql\nSELECT SUM(T1."wrong_col") FROM "Orders" AS T1\n```',
    )
    assert not grammar_accepts(
        compiled,
        'SELECT SUM("amount") FROM "Orders"',
    )

    schema = build_column_selection_json_schema(["Orders.status", "Orders.amount", "Orders.amount"])
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["columns"]
    assert schema["properties"]["columns"]["items"]["enum"] == [
        "Orders.amount",
        "Orders.status",
    ]


def test_grammar_handles_quotes_in_string_literals_and_sqlite_escaped_identifiers() -> None:
    """Verify balanced single-quoted literals with double quotes and SQLite-escaped identifiers."""
    identifiers = ["SanPham", "TenSP", 'Screen 24"']
    grammar_str = build_typed_sql_grammar(identifiers, allow_quoted_alias=False)
    compiled = xgr.Grammar.from_ebnf(grammar_str)

    # Single-quoted string literals containing double quotes and escaped single quotes
    assert grammar_accepts(
        compiled,
        'TYPE: number\n```sql\nSELECT COUNT(*) FROM "SanPham" WHERE "TenSP" = \'Man hinh 24" Dell\'\n```',
    )
    assert grammar_accepts(
        compiled,
        'TYPE: string\n```sql\nSELECT \'O\'\'Reilly 24"\' FROM "SanPham"\n```',
    )
    # Hallucinated double-quoted column between two valid single-quoted strings MUST still reject
    assert not grammar_accepts(
        compiled,
        'TYPE: string\n```sql\nSELECT \'foo\' || "FakeCol" || \'bar\' FROM "SanPham"\n```',
    )
    # SQLite-escaped doubled quotes inside identifier ("Screen 24""") must be accepted
    assert grammar_accepts(
        compiled,
        'TYPE: number\n```sql\nSELECT COUNT("Screen 24""") FROM "SanPham"\n```',
    )
    # Invalid unescaped quote inside identifier must be rejected
    assert not grammar_accepts(
        compiled,
        'TYPE: number\n```sql\nSELECT COUNT("Screen 24"") FROM "SanPham"\n```',
    )

