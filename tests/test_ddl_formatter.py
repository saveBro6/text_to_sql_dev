"""Unit tests for SQLite DDL formatting, SQL AST parsing, and schema post-processing."""

from __future__ import annotations

import logging
from typing import Any

import pytest
import sqlglot
from sqlglot import exp

from zaic_2026_datamate.schema_linking.ast_parser import SQLASTExtractor
from zaic_2026_datamate.schema_linking.ddl_formatter import (
    extract_column_dict,
    format_schema_ddl,
    sanitize_sql_comment,
)
from zaic_2026_datamate.schema_linking.post_processor import (
    SchemaPostProcessor,
    clean_candidate_field,
    normalize_identifier,
)


def _assert_valid_sqlite_ddl(ddl: str, expected_table_count: int) -> list[exp.Expression]:
    """Assert that a generated DDL string parses cleanly via sqlglot SQLite dialect."""
    statements = [stmt for stmt in sqlglot.parse(ddl, read="sqlite") if stmt is not None]
    create_stmts = [stmt for stmt in statements if isinstance(stmt, exp.Create)]
    assert len(create_stmts) == expected_table_count
    return create_stmts


def _sample_metadata_and_profile() -> tuple[dict[str, Any], dict[str, Any]]:
    """Build synthetic Vietnamese SMB metadata and raw profile fixtures for testing."""
    processed_metadata: dict[str, Any] = {
        "DanhSachHoaDon.Mã hóa đơn": {
            "minimal_profile": 'Cột "Mã hóa đơn" lưu mã định danh duy nhất của từng hóa đơn bán hàng.',
            "maximal_profile": (
                'Cột "Mã hóa đơn" lưu mã định danh duy nhất của từng hóa đơn bán hàng. '
                "Định dạng FIXED_CODE (10 ký tự), không NULL, 12,450 giá trị duy nhất (khóa chính). "
                'Join: "Chi tiết đơn hàng"."Mã hóa đơn" (khóa ngoại).'
            ),
            "sqlite_type": "TEXT",
            "data_format": "FIXED_CODE",
            "is_unique": True,
            "distinct_count": 12450,
            "top_10_samples": {"HD00000001": 1, "HD00000002": 1},
            "sample_values": ["HD00000001", "HD00000002"],
            "join_candidates": [
                {
                    "target": "Chi tiết đơn hàng.Mã hóa đơn",
                    "containment": 1.0,
                    "direction": "pk_to_fk",
                    "requires_date_cast": False,
                },
                {
                    "target": "BangKhongDuocChon.MaHD",
                    "containment": 0.95,
                    "direction": "pk_to_fk",
                    "requires_date_cast": False,
                },
            ],
        },
        "DanhSachHoaDon.Trạng thái": {
            "minimal_profile": 'Cột "Trạng thái" thể hiện tình trạng xử lý của hóa đơn.',
            "maximal_profile": (
                'Cột "Trạng thái" thể hiện tình trạng xử lý của hóa đơn. '
                "Định dạng STRING, không NULL, 3 giá trị khác nhau; "
                "tập giá trị đầy đủ: 'Hoàn thành', 'Đã hủy', 'Hoàn trả'."
            ),
            "sqlite_type": "TEXT",
            "data_format": "STRING",
            "distinct_count": 3,
            "top_10_samples": {
                "Đã hủy": 120,
                "Hoàn thành": 11500,
                "Hoàn trả": 830,
            },
            "sample_values": ["Hoàn thành", "Đã hủy", "Hoàn trả"],
            "join_candidates": [],
        },
        "DanhSachHoaDon.Ngày lập": {
            "minimal_profile": 'Cột "Ngày lập" lưu thời điểm tạo hóa đơn.',
            "maximal_profile": (
                'Cột "Ngày lập" lưu thời điểm tạo hóa đơn. '
                "Định dạng ISO_DATETIME (YYYY-MM-DD HH:MM:SS), không NULL. "
                "Có thể nối với calendar.date."
            ),
            "sqlite_type": "TEXT",
            "data_format": "ISO_DATETIME",
            "top_10_samples": {},
            "sample_values": [],
            "join_candidates": [
                {
                    "target": "calendar.date",
                    "containment": 0.98,
                    "direction": "fk_to_pk",
                    "requires_date_cast": True,
                }
            ],
        },
        "Chi tiết đơn hàng.Mã hóa đơn": {
            "minimal_profile": 'Cột "Mã hóa đơn" liên kết dòng chi tiết về hóa đơn gốc.',
            "maximal_profile": (
                'Cột "Mã hóa đơn" liên kết dòng chi tiết về hóa đơn gốc. '
                "Định dạng FIXED_CODE (10 ký tự), không NULL. "
                'Liên kết với "DanhSachHoaDon"."Mã hóa đơn".'
            ),
            "sqlite_type": "TEXT",
            "data_format": "FIXED_CODE",
            "top_10_samples": {},
            "sample_values": ["HD00000001", "HD00000002"],
            "join_candidates": [
                {
                    "target": "DanhSachHoaDon.Mã hóa đơn",
                    "containment": 1.0,
                    "direction": "fk_to_pk",
                    "requires_date_cast": False,
                }
            ],
        },
        "Chi tiết đơn hàng.Thành tiền": {
            "minimal_profile": 'Cột "Thành tiền" lưu tổng giá trị dòng hàng tính bằng VNĐ.',
            "maximal_profile": (
                'Cột "Thành tiền" lưu tổng giá trị dòng hàng tính bằng VNĐ. '
                "Định dạng REAL, không NULL."
            ),
            "sqlite_type": "REAL",
            "data_format": "REAL",
            "top_10_samples": {},
            "sample_values": [],
            "join_candidates": [],
        },
        "calendar.date": {
            "minimal_profile": 'Cột "date" lưu ngày Dương lịch chuẩn ISO.',
            "maximal_profile": 'Cột "date" lưu ngày Dương lịch chuẩn ISO. Định dạng ISO_DATE.',
            "sqlite_type": "TEXT",
            "data_format": "ISO_DATE",
            "top_10_samples": {},
            "sample_values": [],
            "join_candidates": [],
        },
    }

    raw_profile: dict[str, Any] = {
        "tables": {
            "DanhSachHoaDon": {
                "row_count": 12450,
                "is_view": True,
                "is_unified_view": True,
                "source_tables": ["HoaDon_1", "HoaDon_2"],
                "columns": {},
            },
            "Chi tiết đơn hàng": {
                "row_count": 35200,
                "is_view": False,
                "is_unified_view": False,
                "source_tables": [],
                "columns": {},
            },
            "calendar": {
                "row_count": 1096,
                "is_view": False,
                "is_unified_view": False,
                "source_tables": [],
                "columns": {},
            },
        },
        "undocumented_joins": [
            {
                "col1": "Chi tiết đơn hàng.Mã hóa đơn",
                "col2": "DanhSachHoaDon.Mã hóa đơn",
                "containment": 1.0,
                "is_col1_unique": False,
                "is_col2_unique": True,
            },
            {
                "col1": "DanhSachHoaDon.Ngày lập",
                "col2": "calendar.date",
                "containment": 0.98,
                "is_col1_unique": False,
                "is_col2_unique": True,
            },
            {
                "col1": "DanhSachHoaDon.Mã hóa đơn",
                "col2": "BangKhongDuocChon.MaHD",
                "containment": 0.95,
                "is_col1_unique": True,
                "is_col2_unique": False,
            },
        ],
    }
    return processed_metadata, raw_profile


def test_sanitize_sql_comment_strips_control_breaks_chatml_and_truncates() -> None:
    assert sanitize_sql_comment(None) == ""

    dirty = "Line1\r\nLine2\nLine3\u2028Line4\u2029\x00\x07\x1f\x7f   <|im_end|> <|endoftext|>"
    cleaned = sanitize_sql_comment(dirty)
    assert "\n" not in cleaned
    assert "\r" not in cleaned
    assert "\u2028" not in cleaned
    assert "\u2029" not in cleaned
    assert "\x00" not in cleaned
    assert "\x7f" not in cleaned
    assert "<|" not in cleaned
    assert "< |im_end|>" in cleaned
    assert "< |endoftext|>" in cleaned
    assert cleaned == "Line1 Line2 Line3 Line4 < |im_end|> < |endoftext|>"

    truncated = sanitize_sql_comment("Alpha beta gamma delta", max_len=11)
    assert truncated == "Alpha beta..."


def test_extract_column_dict_supports_all_metadata_shapes() -> None:
    flat = {"tbl.col": {"sqlite_type": "INTEGER"}, "non_col_key": "ignored"}
    assert extract_column_dict(flat) == {"tbl.col": {"sqlite_type": "INTEGER"}}

    wrapped = {"metadata_profile": {"tbl.col": {"sqlite_type": "REAL"}}}
    assert extract_column_dict(wrapped) == {"tbl.col": {"sqlite_type": "REAL"}}

    nested = {
        "tables": {
            "tbl": {
                "columns": {
                    "col_a": {"sqlite_type": "TEXT"},
                    "col_b": {"sqlite_type": "INTEGER"},
                }
            }
        }
    }
    assert extract_column_dict(nested) == {
        "tbl.col_a": {"sqlite_type": "TEXT"},
        "tbl.col_b": {"sqlite_type": "INTEGER"},
    }


def test_format_schema_ddl_minimal_profile_is_valid_sqlite() -> None:
    metadata, raw_profile = _sample_metadata_and_profile()
    cols = {
        "DanhSachHoaDon.Mã hóa đơn",
        "DanhSachHoaDon.Trạng thái",
        "Chi tiết đơn hàng.Thành tiền",
    }

    ddl = format_schema_ddl(
        cols,
        profile_type="minimal_profile",
        processed_metadata=metadata,
        raw_profile=raw_profile,
        include_relationships=False,
    )

    _assert_valid_sqlite_ddl(ddl, expected_table_count=2)
    assert 'CREATE TABLE "DanhSachHoaDon" ( -- 12,450 rows | unified from: HoaDon_1, HoaDon_2' in ddl
    assert 'CREATE TABLE "Chi tiết đơn hàng" ( -- 35,200 rows' in ddl
    assert '"Mã hóa đơn" FIXED_CODE,' in ddl
    assert '"Trạng thái" STRING' in ddl
    assert '"Thành tiền" REAL' in ddl
    assert '[FIXED_CODE]' not in ddl
    assert '[STRING]' not in ddl
    assert "  -- Values: 'Hoàn thành', 'Hoàn trả', 'Đã hủy' (đủ 3/3)" in ddl
    assert '-- Top 5:' not in ddl
    assert '-- Relationships:' not in ddl


def test_format_schema_ddl_maximal_profile_values_and_deduplicated_relationships() -> None:
    metadata, raw_profile = _sample_metadata_and_profile()
    cols = {
        "DanhSachHoaDon.Mã hóa đơn",
        "DanhSachHoaDon.Trạng thái",
        "DanhSachHoaDon.Ngày lập",
        "Chi tiết đơn hàng.Mã hóa đơn",
        "Chi tiết đơn hàng.Thành tiền",
        "calendar.date",
    }

    ddl = format_schema_ddl(
        cols,
        profile_type="maximal_profile",
        processed_metadata=metadata,
        raw_profile=raw_profile,
        include_relationships=True,
    )

    _assert_valid_sqlite_ddl(ddl, expected_table_count=3)

    # Top samples ordered by frequency desc: Hoàn thành (11500), Hoàn trả (830), Đã hủy (120)
    assert "  -- Values: 'Hoàn thành', 'Hoàn trả', 'Đã hủy'" in ddl
    # Fallback to sample_values when top_10_samples is empty
    assert "  -- Values: 'HD00000001', 'HD00000002'" in ddl

    # Redundant join sentences stripped completely when include_relationships=True
    ddl_before_rels = ddl.split("-- Relationships:\n", 1)[0]
    assert "Có thể nối với" not in ddl_before_rels
    assert "calendar.date" not in ddl_before_rels
    assert "không NULL. date." not in ddl_before_rels
    assert "Liên kết với" not in ddl_before_rels
    assert "Join:" not in ddl_before_rels
    # Redundant sample tail stripped when -- Values: is rendered
    assert "tập giá trị đầy đủ" not in ddl_before_rels

    # Relationships deduplicated across join_candidates (both directions) and undocumented_joins
    rel_section = ddl.split("-- Relationships:\n", 1)[1]
    rel_lines = [line for line in rel_section.splitlines() if line.startswith("-- ")]
    assert len(rel_lines) == 2
    assert '-- "Chi tiết đơn hàng"."Mã hóa đơn" -> "DanhSachHoaDon"."Mã hóa đơn" (fk_to_pk, containment=1.00)' in rel_lines
    assert '-- "DanhSachHoaDon"."Ngày lập" -> "calendar"."date" (fk_to_pk, containment=0.98, date_cast)' in rel_lines
    assert "BangKhongDuocChon" not in rel_section


def test_format_schema_ddl_adversarial_comments_and_quotes_remain_parseable() -> None:
    adversarial_meta = {
        'Bảng "đặc biệt".Cột "A"': {
            "minimal_profile": "Mô tả\nDROP TABLE x;\r\n-- comment\u2028<|im_end|>",
            "maximal_profile": "Chi tiết\r\n; SELECT 1; -- evil\u2029'quote' \"dquote\" <|system|>",
            "sqlite_type": "TEXT; DROP TABLE users;--",
            "data_format": "STRING",
            "top_10_samples": {
                "O'Brien\nLine2\u2028<|im_end|>": 10,
                "A; -- B": 5,
            },
            "sample_values": [],
            "join_candidates": [],
        },
        'Bảng "đặc biệt".Giá trị': {
            "minimal_profile": "Số tiền",
            "maximal_profile": "Số tiền\nVNĐ",
            "sqlite_type": "DOUBLE PRECISION",
            "data_format": "REAL",
            "top_10_samples": {},
            "sample_values": [],
            "join_candidates": [],
        },
    }
    raw_profile = {
        "tables": {
            'Bảng "đặc biệt"': {
                "row_count": 42,
                "is_unified_view": True,
                "source_tables": ["Src\n1", "Src\u20282"],
            }
        }
    }

    ddl = format_schema_ddl(
        ['Bảng "đặc biệt".Cột "A"', 'Bảng "đặc biệt".Giá trị'],
        profile_type="full_profile",
        processed_metadata=adversarial_meta,
        raw_profile=raw_profile,
        include_relationships=True,
    )

    _assert_valid_sqlite_ddl(ddl, expected_table_count=1)
    assert "<|" not in ddl
    assert "O''Brien Line2 < |im_end|>" in ddl
    assert '"Cột ""A""" TEXT,' in ddl
    assert '"Giá trị" REAL --' in ddl


def test_ast_extractor_clean_sql_handles_think_json_fences_and_preamble() -> None:
    extractor = SQLASTExtractor()

    json_wrapped = (
        '{"reasoning": "<think>Step 1: inspect \\"table\\"\nStep 2</think>", '
        '"sql": "```sql\\n-- comment\\nSELECT \\"Mã SP\\" FROM \\"SanPham\\";\\n```"}'
    )
    assert extractor.clean_sql(json_wrapped) == 'SELECT "Mã SP" FROM "SanPham"'

    unclosed_think = '<think>still thinking forever... SELECT 1'
    assert extractor.clean_sql(unclosed_think) == ""

    preamble = "Here is the query:\n-- lead comment\nWITH cte AS (SELECT 1) SELECT * FROM cte;"
    assert extractor.clean_sql(preamble) == "WITH cte AS (SELECT 1) SELECT * FROM cte"


def test_ast_extractor_filter_searchable_literals() -> None:
    raw = [
        "  %Hoàn thành% ",
        "_Cà phê sữa_",
        "a",
        "% %",
        "12345",
        "-45.67",
        "100,50",
        "2025-03",
        "2025-03-15",
        "2025-03-15 14:30:00",
        "2025-03-15T09:00",
        "SP001",
    ]
    filtered = SQLASTExtractor.filter_searchable_literals(raw)
    assert filtered == {"Hoàn thành", "Cà phê sữa", "SP001"}


def test_ast_extractor_substring_and_string_literal_safety() -> None:
    extractor = SQLASTExtractor()
    known_cols = {
        "SanPham.Mã",
        "SanPham.Mã sản phẩm",
        "SanPham.Tên sản phẩm",
    }
    sql = (
        "SELECT Mã sản phẩm, Mã, Tên sản phẩm "
        'FROM "SanPham" '
        "WHERE Mã sản phẩm = 'Mã sản phẩm' AND Mã != 'Mã' AND 1 = 1"
    )

    fields, lits = extractor.parse_fields_and_literals(sql, known_columns=known_cols)
    assert "SanPham.Mã sản phẩm" in fields
    assert "SanPham.Mã" in fields
    assert "SanPham.Tên sản phẩm" in fields
    # String literals must remain intact (never double-quoted by pre-quoting)
    assert "Mã sản phẩm" in lits
    assert "Mã" in lits
    assert '"Mã sản phẩm"' not in lits
    assert "1" not in lits


def test_ast_extractor_column_literal_pairs_and_fallback() -> None:
    extractor = SQLASTExtractor()
    known_cols = {
        "Chi tiết đơn hàng.Tên sản phẩm",
        "Chi tiết đơn hàng.Trạng thái",
        "Chi tiết đơn hàng.Ngày tạo",
        "Chi tiết đơn hàng.Số lượng",
    }
    sql = (
        'SELECT T1."Tên sản phẩm" '
        'FROM "Chi tiết đơn hàng" AS T1 '
        "WHERE LOWER(T1.\"Tên sản phẩm\") LIKE '%Cà phê%' "
        "AND T1.\"Trạng thái\" IN ('Hoàn thành', 'Đã hủy', '1') "
        "AND 'Đang xử lý' != T1.\"Trạng thái\" "
        "AND T1.\"Ngày tạo\" = '2025-05-01' "
        "AND T1.\"Số lượng\" = 5"
    )

    pairs = extractor.extract_column_literal_pairs(sql, known_columns=known_cols)
    assert ("Chi tiết đơn hàng.Tên sản phẩm", "Cà phê") in pairs
    assert ("Chi tiết đơn hàng.Trạng thái", "Hoàn thành") in pairs
    assert ("Chi tiết đơn hàng.Trạng thái", "Đã hủy") in pairs
    assert ("Chi tiết đơn hàng.Trạng thái", "Đang xử lý") in pairs
    # Pure numbers, single-char tokens, and ISO dates must be excluded
    assert all(lit not in {"1", "5", "2025-05-01"} for _, lit in pairs)

    # Malformed SQL exercises graceful fallback
    malformed = 'SELECT T1."Tên sản phẩm" FROM "Chi tiết đơn hàng" AS T1 WHERE ((( T1."Trạng thái" = \'Hoàn thành\''
    fb_fields, fb_lits = extractor.parse_fields_and_literals(malformed, known_columns=known_cols)
    assert "Chi tiết đơn hàng.Tên sản phẩm" in fb_fields
    assert "Chi tiết đơn hàng.Trạng thái" in fb_fields
    assert "Hoàn thành" in fb_lits

    fb_pairs = extractor.extract_column_literal_pairs(malformed, known_columns=known_cols)
    assert fb_pairs == [(None, "Hoàn thành")]


def test_post_processor_aliases_resolution_and_hallucination_rejection() -> None:
    assert normalize_identifier("Quy ra ĐV lẻ") == "quyradvle"
    assert normalize_identifier("Quy_ra_DV_le") == "quyradvle"
    assert clean_candidate_field('T1.Thanh tien) AS') == ("T1", "Thanh tien")
    assert clean_candidate_field('"Chi tiết đơn hàng"."Mã SP"') == (
        "Chi tiết đơn hàng",
        "Mã SP",
    )

    sql_samples = [
        (
            'SELECT T1."Mã hóa đơn", sp."Tên SP" '
            'FROM "Chi tiết đơn hàng" AS T1 '
            'JOIN "Sản phẩm" sp ON T1."Mã SP" = sp."Mã SP"'
        ),
        'SELECT * FROM [Khách hàng] kh WHERE kh."Mã KH" = \'KH01\'',
    ]
    aliases = SchemaPostProcessor.extract_table_aliases(sql_samples)
    assert aliases["T1"] == "Chi tiết đơn hàng"
    assert aliases["Chi tiết đơn hàng"] == "Chi tiết đơn hàng"
    assert aliases["sp"] == "Sản phẩm"
    assert aliases["kh"] == "Khách hàng"

    metadata, _ = _sample_metadata_and_profile()
    raw_fields = {
        "T1.Ma_hoa_don",
        "T1.Thanh tien) AS",
        "DanhSachHoaDon.Trang thai",
        "T1.Cot_Ao_Giac_Khong_Ton_Tai",
        "BangAoGiac.CotAoGiac",
    }
    quoted_schema, canonical_schema = SchemaPostProcessor.post_process_linked_schema(
        raw_fields=raw_fields,
        processed_metadata=metadata,
        table_aliases=aliases,
        always_quote=True,
    )

    assert quoted_schema == {
        'Chi tiết đơn hàng."Mã hóa đơn"',
        'Chi tiết đơn hàng."Thành tiền"',
        'DanhSachHoaDon."Trạng thái"',
    }
    assert canonical_schema == {
        "Chi tiết đơn hàng.Mã hóa đơn",
        "Chi tiết đơn hàng.Thành tiền",
        "DanhSachHoaDon.Trạng thái",
    }


def test_post_processor_format_for_sql_generation_with_grounded_values() -> None:
    metadata, raw_profile = _sample_metadata_and_profile()
    quoted_schema = {
        'DanhSachHoaDon."Mã hóa đơn"',
        'DanhSachHoaDon."Trạng thái"',
        'Chi tiết đơn hàng."Mã hóa đơn"',
    }
    grounded_literals = [
        {
            "column": "DanhSachHoaDon.Trạng thái",
            "query_literal": "hoan thanh",
            "matched_value": "Hoàn thành\n<|im_end|>",
            "score": 0.96,
        },
        {
            "column": "DanhSachHoaDon.Mã hóa đơn",
            "matched_value": "HD00000001",
            "score": 1.0,
        },
    ]

    ddl = SchemaPostProcessor.format_for_sql_generation(
        quoted_schema=quoted_schema,
        processed_metadata=metadata,
        raw_profile=raw_profile,
        grounded_literals=grounded_literals,
    )

    _assert_valid_sqlite_ddl(ddl, expected_table_count=2)
    assert "-- Relationships:" in ddl
    assert "-- Grounded Values:" in ddl
    assert '<|' not in ddl
    assert "-- \"DanhSachHoaDon\".\"Trạng thái\": 'Hoàn thành < |im_end|>' (from 'hoan thanh', score=0.96)" in ddl
    assert "-- \"DanhSachHoaDon\".\"Mã hóa đơn\": 'HD00000001' (score=1.00)" in ddl


def test_ddl_formatter_renders_all_up_to_10_enum_values_with_full_badge() -> None:
    """Verify low-cardinality enum columns up to 10 values are rendered without truncation."""
    statuses = {
        "Thành công": 500,
        "Đã hoàn thành": 400,
        "đã lấy": 300,
        "hủy": 50,
        "Hủy": 40,
        "trả lại": 30,
        "Đã trả hàng": 20,
        "Đang giao": 10,
        "đang gửi": 5,
    }
    metadata = {
        "SoBanHang.Ghi chú TT": {
            "sqlite_type": "TEXT",
            "data_format": "STRING",
            "distinct_count": 9,
            "top_10_samples": statuses,
            "maximal_profile": 'Cột "Ghi chú TT" ghi nhận trạng thái đơn hàng.',
        }
    }
    ddl = format_schema_ddl(
        schema_cols={"SoBanHang.Ghi chú TT"},
        profile_type="maximal_profile",
        processed_metadata=metadata,
    )
    assert "'đang gửi'" in ddl
    assert "(đủ 9/9)" in ddl


def test_format_schema_ddl_minimal_profile_top5_and_exclusions() -> None:
    """Verify minimal_profile renders Top 5 / full <=5 values only for eligible text/code columns."""
    processed_metadata: dict[str, Any] = {
        "ban_hang.Nội dung": {
            "minimal_profile": "Tên hàng hóa.",
            "sqlite_type": "TEXT",
            "data_format": "STRING",
            "is_unique": False,
            "is_free_text": False,
            "distinct_count": 20,
            "top_10_samples": {
                "Mì Hảo Hảo": 100,
                "Trứng gà": 90,
                "Aquafina": 80,
                "Vinamilk": 70,
                "Sting": 60,
                "Coca Cola": 50,
            },
        },
        "ban_hang.Mã chi nhánh": {
            "minimal_profile": "Mã chi nhánh bán hàng.",
            "sqlite_type": "TEXT",
            "data_format": "FIXED_CODE",
            "is_unique": False,
            "is_free_text": False,
            "distinct_count": 3,
            "top_10_samples": {"CN01": 500, "CN02": 300, "CN03": 200},
        },
        "ban_hang.Danh mục": {
            "minimal_profile": "Danh mục sản phẩm.",
            "sqlite_type": "TEXT",
            "distinct_count": 12,
            "top_10_samples": {"Đồ uống": 50, "Thực phẩm": 40},
        },
        "ban_hang.Ghi chú": {
            "minimal_profile": "Ghi chú tự do.",
            "sqlite_type": "TEXT",
            "data_format": "STRING",
            "top_10_samples": {"Giao buổi sáng": 10, "Khách quen": 5},
        },
        "ban_hang.Đơn vị": {
            "minimal_profile": "Đơn vị mặc định.",
            "sqlite_type": "TEXT",
            "data_format": "STRING",
            "is_unique": False,
            "is_free_text": False,
            "distinct_count": 1,
            "top_10_samples": {"Cái": 1000},
        },
        "ban_hang.Giá bán": {
            "minimal_profile": "Đơn giá bán.",
            "sqlite_type": "INTEGER",
            "data_format": "INTEGER",
            "distinct_count": 50,
            "top_10_samples": {"10000": 200, "20000": 150},
        },
        "ban_hang.Ngày tháng": {
            "minimal_profile": "Ngày bán hàng.",
            "sqlite_type": "TEXT",
            "data_format": "ISO_DATE",
            "distinct_count": 100,
            "top_10_samples": {"2026-01-01": 50, "2026-01-02": 40},
        },
    }
    raw_profile: dict[str, Any] = {
        "tables": {
            "ban_hang": {
                "row_count": 1000,
                "columns": {
                    "Ghi chú": {
                        "is_unique": False,
                        "is_free_text": True,
                        "distinct_count": 500,
                    },
                },
            }
        }
    }

    ddl = format_schema_ddl(
        set(processed_metadata.keys()),
        profile_type="minimal_profile",
        processed_metadata=processed_metadata,
        raw_profile=raw_profile,
        include_relationships=False,
    )

    _assert_valid_sqlite_ddl(ddl, expected_table_count=1)
    assert (
        "  -- Top 5: 'Mì Hảo Hảo', 'Trứng gà', 'Aquafina', 'Vinamilk', 'Sting'"
        in ddl
    )
    assert "'Coca Cola'" not in ddl
    assert "  -- Values: 'CN01', 'CN02', 'CN03' (đủ 3/3)" in ddl
    assert '"Danh mục" TEXT,' in ddl
    assert "  -- Top 5: 'Đồ uống', 'Thực phẩm'" in ddl
    assert '"Ngày tháng" ISO_DATE' in ddl
    # Excluded columns must not render sample lines
    assert "'Giao buổi sáng'" not in ddl
    assert "'Cái'" not in ddl
    assert "'10000'" not in ddl
    assert "'2026-01-01'" not in ddl


def test_format_schema_ddl_minimal_profile_invalid_format_fallback_and_truncation_guard() -> None:
    """Verify non-allowlisted DATA_FORMAT falls back safely and truncation omits full badge."""
    long_prefix = "Trạng thái hoàn thành giao dịch số "
    metadata: dict[str, Any] = {
        "orders.bad_fmt": {
            "minimal_profile": "Keyword format.",
            "sqlite_type": "INTEGER",
            "data_format": "SELECT",
        },
        "orders.injected_fmt": {
            "minimal_profile": "Injected format.",
            "sqlite_type": "TEXT",
            "data_format": "TEXT; DROP TABLE users;--",
        },
        "orders.status": {
            "minimal_profile": "Trạng thái đơn hàng.",
            "sqlite_type": "TEXT",
            "data_format": "STRING",
            "distinct_count": 2,
            "top_10_samples": {
                f"{long_prefix}A1": 100,
                f"{long_prefix}A2": 50,
            },
        },
    }

    ddl = format_schema_ddl(
        set(metadata.keys()),
        profile_type="minimal_profile",
        processed_metadata=metadata,
        include_relationships=False,
        max_sample_chars=20,
    )

    _assert_valid_sqlite_ddl(ddl, expected_table_count=1)
    assert '"bad_fmt" INTEGER,' in ddl
    assert '"injected_fmt" TEXT,' in ddl
    # Both values truncate to identical string -> len(formatted) == 1 != 2 -> no (đủ 2/2) badge
    assert "(đủ 2/2)" not in ddl
    assert "  -- Values: " in ddl


def test_format_schema_ddl_renders_projected_sample_rows_in_maximal_only() -> None:
    """Verify sample rows render as valid SQL comments in maximal_profile and project subsetted columns."""
    metadata: dict[str, Any] = {
        "ban_hang.Nội dung": {
            "minimal_profile": 'Cột "Nội dung" là tên hàng.',
            "maximal_profile": 'Cột "Nội dung" là tên hàng.',
            "sqlite_type": "TEXT",
            "data_format": "STRING",
        },
        "ban_hang.Thanh tien": {
            "minimal_profile": 'Cột "Thanh tien" là thành tiền sau giảm.',
            "maximal_profile": 'Cột "Thanh tien" là thành tiền sau giảm.',
            "sqlite_type": "INTEGER",
            "data_format": "INTEGER",
        },
        "ban_hang.Ghi chu": {
            "minimal_profile": 'Cột "Ghi chu" là ghi chú.',
            "maximal_profile": 'Cột "Ghi chu" là ghi chú.',
            "sqlite_type": "TEXT",
            "data_format": "STRING",
        },
    }
    raw_profile: dict[str, Any] = {
        "tables": {
            "ban_hang": {
                "row_count": 2,
                "sample_rows": [
                    {
                        "Nội dung": "Coca | 330ml",
                        "Thanh tien": 228000,
                        "Ghi chu": "ẩn không render",
                    },
                    {
                        "Nội dung": None,
                        "Thanh tien": 10000,
                        "Ghi chu": "dòng 2",
                    },
                ],
                "columns": {},
            }
        }
    }

    # Subset to 2 columns -> Ghi chu must NOT appear in rendered sample rows
    max_ddl = format_schema_ddl(
        {"ban_hang.Nội dung", "ban_hang.Thanh tien"},
        profile_type="maximal_profile",
        processed_metadata=metadata,
        raw_profile=raw_profile,
        include_relationships=False,
    )
    _assert_valid_sqlite_ddl(max_ddl, expected_table_count=1)
    assert '-- Sample rows ("ban_hang"):' in max_ddl
    assert "-- | Nội dung | Thanh tien |" in max_ddl
    assert "-- | Coca / 330ml | 228000 |" in max_ddl
    assert "-- | NULL | 10000 |" in max_ddl
    assert "ẩn không render" not in max_ddl

    # Minimal profile omits sample rows to stay compact
    min_ddl = format_schema_ddl(
        {"ban_hang.Nội dung", "ban_hang.Thanh tien"},
        profile_type="minimal_profile",
        processed_metadata=metadata,
        raw_profile=raw_profile,
        include_relationships=False,
    )
    _assert_valid_sqlite_ddl(min_ddl, expected_table_count=1)
    assert "-- Sample rows" not in min_ddl


def test_ast_extractor_and_post_processor_handle_deep_nesting_and_recursion_error(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extractor = SQLASTExtractor()
    known_cols = {
        "DanhSachHoaDon.Trạng thái",
        "DanhSachHoaDon.Mã hóa đơn",
    }

    deep_expr = 'T1."Trạng thái"'
    for _ in range(60):
        deep_expr = f"REPLACE({deep_expr}, 'á', 'a')"
    deep_sql = (
        f"SELECT {deep_expr} "
        f'FROM "DanhSachHoaDon" AS T1 '
        f"WHERE T1.\"Trạng thái\" = 'Hoàn thành'"
    )

    with caplog.at_level(logging.WARNING):
        fields, lits = extractor.parse_fields_and_literals(
            deep_sql, known_columns=known_cols
        )
        pairs = extractor.extract_column_literal_pairs(
            deep_sql, known_columns=known_cols
        )
        aliases = SchemaPostProcessor.extract_table_aliases(deep_sql)

    assert "DanhSachHoaDon.Trạng thái" in fields
    assert "Hoàn thành" in lits
    assert (None, "Hoàn thành") in pairs
    assert aliases["T1"] == "DanhSachHoaDon"
    assert aliases["DanhSachHoaDon"] == "DanhSachHoaDon"
    assert any("nesting depth" in rec.message for rec in caplog.records)

    # Simulated RecursionError on shallow SQL must also fall back cleanly
    caplog.clear()
    shallow_sql = (
        'SELECT T1."Trạng thái" FROM "DanhSachHoaDon" AS T1 '
        "WHERE T1.\"Trạng thái\" = 'Hoàn thành'"
    )

    def _raise_recursion(*_args: object, **_kwargs: object) -> object:
        raise RecursionError("simulated sqlglot overflow")

    monkeypatch.setattr(sqlglot, "parse_one", _raise_recursion)
    monkeypatch.setattr(sqlglot, "parse", _raise_recursion)

    with caplog.at_level(logging.WARNING):
        fb_fields, fb_lits = extractor.parse_fields_and_literals(
            shallow_sql, known_columns=known_cols
        )
        fb_pairs = extractor.extract_column_literal_pairs(
            shallow_sql, known_columns=known_cols
        )
        fb_aliases = SchemaPostProcessor.extract_table_aliases(shallow_sql)

    assert "DanhSachHoaDon.Trạng thái" in fb_fields
    assert "Hoàn thành" in fb_lits
    assert (None, "Hoàn thành") in fb_pairs
    assert fb_aliases["T1"] == "DanhSachHoaDon"
    assert sum("RecursionError" in rec.message for rec in caplog.records) == 3

