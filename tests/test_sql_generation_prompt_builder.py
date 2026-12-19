"""Unit tests for 2-tier prompt construction, prefix caching, and repair turns."""

from __future__ import annotations

from zaic_2026_datamate.constants import SQL_GENERATION_SYSTEM_PROMPT
from zaic_2026_datamate.schema_linking.task_aligned_linker import SchemaLinkingResult
from zaic_2026_datamate.sql_generation.prompt_builder import (
    append_repair_turn,
    build_date_anchors_block,
    build_sql_generation_messages,
    build_sql_system_prompt,
    extract_tier2_sample_values,
    format_tier2_remaining_columns,
)


def _sample_metadata() -> dict[str, dict]:
    return {
        "Orders.order_id": {
            "table_name": "Orders",
            "col_name": "order_id",
            "sqlite_type": "TEXT",
            "data_format": "FIXED_CODE",
            "distinct_count": 200,
            "minimal_profile": 'Cột "order_id" là mã đơn hàng.',
            "maximal_profile": 'Cột "order_id" là mã đơn hàng.',
        },
        "Orders.amount": {
            "table_name": "Orders",
            "col_name": "amount",
            "sqlite_type": "INTEGER",
            "data_format": "INTEGER",
            "distinct_count": 150,
            "minimal_profile": 'Cột "amount" là doanh thu đơn.',
            "maximal_profile": 'Cột "amount" là doanh thu đơn.',
        },
        "Orders.status": {
            "table_name": "Orders",
            "col_name": "status",
            "sqlite_type": "TEXT",
            "data_format": "STRING",
            "distinct_count": 4,
            "top_10_samples": {
                "Đã hoàn thành": 80,
                "Đã hủy": 12,
                "Đã trả hàng": 5,
                "Đang giao": 3,
            },
            "minimal_profile": 'Cột "status" là trạng thái đơn.',
            "maximal_profile": 'Cột "status" là trạng thái đơn.',
        },
        "Orders.notes": {
            "table_name": "Orders",
            "col_name": "notes",
            "sqlite_type": "TEXT",
            "data_format": "EMPTY",
            "distinct_count": 0,
            "minimal_profile": 'Cột "notes" trống.',
            "maximal_profile": 'Cột "notes" trống.',
        },
        "Orders.order_date": {
            "table_name": "Orders",
            "col_name": "order_date",
            "sqlite_type": "TEXT",
            "data_format": "ISO_DATE",
            "distinct_count": 90,
            "minimal_profile": 'Cột "order_date" là ngày đặt.',
            "maximal_profile": 'Cột "order_date" là ngày đặt.',
        },
        "Orders.channel": {
            "table_name": "Orders",
            "col_name": "channel",
            "sqlite_type": "TEXT",
            "data_format": "STRING",
            "distinct_count": 8,
            "top_10_samples": {
                "S1": 10,
                "S2": 9,
                "S3": 8,
                "S4": 7,
                "S5": 6,
                "S6": 5,
                "S7": 4,
                "S8": 3,
            },
            "minimal_profile": 'Cột "channel" là kênh bán.',
            "maximal_profile": 'Cột "channel" là kênh bán.',
        },
        "Unlinked.extra": {
            "table_name": "Unlinked",
            "col_name": "extra",
            "sqlite_type": "TEXT",
            "data_format": "STRING",
            "distinct_count": 20,
            "minimal_profile": 'Cột "extra" ở bảng khác.',
            "maximal_profile": 'Cột "extra" ở bảng khác.',
        },
    }


def test_tier2_unquotes_both_canonical_and_quoted_schemas_and_skips_empty() -> None:
    meta = _sample_metadata()
    # Mix quoted and unquoted entries
    tier2 = format_tier2_remaining_columns(
        canonical_schema={'"Orders"."order_id"', "Orders.amount"},
        processed_metadata=meta,
    )

    assert '- Bảng "Orders":' in tier2
    assert '"order_id"' not in tier2
    assert '"amount"' not in tier2
    assert '"notes"' not in tier2
    assert "Unlinked" not in tier2
    assert (
        '"status" (enum: \'Đã hoàn thành\', \'Đã hủy\', \'Đã trả hàng\', \'Đang giao\') — là trạng thái đơn.'
        in tier2
    )
    assert '"order_date" [ISO_DATE] — là ngày đặt.' in tier2
    # Default 10-sample cap renders all 8 distinct values of the enum column
    assert "'S8'" in tier2


def test_extract_tier2_sample_values_escapes_quotes_and_falls_back() -> None:
    samples = extract_tier2_sample_values(
        col_meta={"sample_values": ["A'B", "C", "A'B", None, ""]},
        max_samples=6,
    )
    assert samples == ["'A''B'", "'C'"]


def test_system_prompt_contains_cot_full_rulebook_readme_conventions_and_is_byte_identical() -> None:
    rulebook = "## Quy tắc chung\nDoanh thu tính trên đơn hoàn thành.\n## Kiểu dữ liệu\nPercent giữ thang 0-100."
    readme = (
        "# Giới thiệu doanh nghiệp\n"
        "Cửa hàng bán lẻ.\n\n"
        "## File dữ liệu\n"
        "- Orders.csv: order_id, amount, status\n\n"
        "## Quy Ước\n"
        "- Chỉ tính đơn có status = 'Đã hoàn thành'.\n"
    )

    sys_prompt_1 = build_sql_system_prompt(rulebook_text=rulebook, business_readme=readme)
    sys_prompt_2 = build_sql_system_prompt(rulebook_text=rulebook, business_readme=readme)

    assert sys_prompt_1 == sys_prompt_2
    assert SQL_GENERATION_SYSTEM_PROMPT.strip() in sys_prompt_1
    assert rulebook in sys_prompt_1
    assert "Chỉ tính đơn có status = 'Đã hoàn thành'." in sys_prompt_1
    assert "## File dữ liệu" in sys_prompt_1
    assert "- Orders.csv: order_id, amount, status" in sys_prompt_1


def test_build_sql_generation_messages_four_blocks_and_empty_fallback() -> None:
    meta = _sample_metadata()
    link_res = SchemaLinkingResult(
        final_linked_schema={'"Orders"."order_id"', '"Orders"."amount"'},
        canonical_schema={"Orders.order_id", "Orders.amount"},
    )

    msgs_1 = build_sql_generation_messages(
        question="Tổng doanh thu tháng 3?",
        as_of_date="2026-03-31",
        linking_result=link_res,
        processed_metadata=meta,
        rulebook_text="Rule A",
        business_readme="## Quy Ước\nGhi chú B",
        small_db_max_cols=0,
        tier1_full_table_max_cols=0,
    )
    msgs_2 = build_sql_generation_messages(
        question="Số đơn tháng 4?",
        as_of_date="2026-04-30",
        linking_result=link_res,
        processed_metadata=meta,
        rulebook_text="Rule A",
        business_readme="## Quy Ước\nGhi chú B",
        small_db_max_cols=0,
        tier1_full_table_max_cols=0,
    )

    # Prefix caching invariant: system message is byte-identical across questions
    assert msgs_1[0]["role"] == "system"
    assert msgs_1[0]["content"] == msgs_2[0]["content"]

    user_text = msgs_1[1]["content"]
    idx_date = user_text.index("Ngày tham chiếu (as_of_date): 2026-03-31")
    idx_q = user_text.index("Câu hỏi: Tổng doanh thu tháng 3?")
    idx_t1 = user_text.index("Lược đồ SQLite DDL (đã liên kết):")
    idx_t2 = user_text.index(
        "Các cột khác trong các bảng liên quan (dự phòng nếu cần lọc/nhóm thêm):"
    )
    assert idx_date < idx_q < idx_t1 < idx_t2

    # Fallback when final_linked_schema is empty: Tier 1 gets all active cols, Tier 2 omitted
    empty_link = SchemaLinkingResult(final_linked_schema=set(), canonical_schema=set())
    fallback_msgs = build_sql_generation_messages(
        question="Test fallback",
        as_of_date="2026-03-31",
        linking_result=empty_link,
        processed_metadata=meta,
    )
    fallback_user = fallback_msgs[1]["content"]
    assert "Lược đồ SQLite DDL (đã liên kết):" in fallback_user
    assert '"Orders"' in fallback_user
    assert '"Unlinked"' in fallback_user
    assert "Các cột khác trong các bảng liên quan" not in fallback_user


def test_append_repair_turn_accumulates_history_cleanly_without_think_or_empty_assistant() -> None:
    base = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USER_0"},
    ]
    turn1 = append_repair_turn(
        base,
        failed_type="number",
        failed_sql='SELECT SUM("wrong_col") FROM "Orders"',
        raw_payload_snippet="<think>secret</think>\nTYPE: number\nSELECT ...",
        error_feedback="SQLite OperationalError: no such column: wrong_col",
    )
    assert len(turn1) == 4
    assert turn1[0] == base[0]
    assert turn1[1] == base[1]
    assert turn1[2]["role"] == "assistant"
    assert "<think>" not in turn1[2]["content"]
    assert turn1[2]["content"] == (
        'TYPE: number\n```sql\nSELECT SUM("wrong_col") FROM "Orders"\n```'
    )
    assert "no such column: wrong_col" in turn1[3]["content"]

    # Turn 2 simulates a parse error where raw_payload only had unclosed <think>
    turn2 = append_repair_turn(
        turn1,
        failed_type=None,
        failed_sql="",
        raw_payload_snippet="<think>only reasoning without closing tag",
        error_feedback="Đầu ra bị cắt cụt",
    )
    assert len(turn2) == 6
    assert turn2[:4] == turn1
    assert turn2[4]["role"] == "assistant"
    assert turn2[4]["content"].strip() != ""
    assert "<think>" not in turn2[4]["content"]


def test_append_repair_turn_strips_qwen35_prefilled_thinking_traces() -> None:
    base = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USER_0"},
    ]

    # Case A: Qwen3.5 prefilled <think> (no opening tag, only </think>)
    turn_prefilled = append_repair_turn(
        base,
        failed_type="abstain",
        failed_sql="",
        raw_payload_snippet="Secret internal chain of thought...</think>\nTYPE: abstain\nSELECT 1",
        error_feedback="Kiểu TYPE 'abstain' không hợp lệ.",
    )
    assert "Secret internal chain of thought" not in turn_prefilled[2]["content"]
    assert turn_prefilled[2]["content"] == "TYPE: abstain\nSELECT 1"

    # Case B: Qwen3.5 unclosed prefilled thinking trace (no <think>, no </think>, no TYPE:)
    turn_unclosed = append_repair_turn(
        base,
        failed_type=None,
        failed_sql="",
        raw_payload_snippet="1. Đang phân tích bảng Orders nhưng bị cạn token trước khi đóng thẻ...",
        error_feedback="Đầu ra chưa đóng thẻ </think> và thiếu dòng TYPE: <type>.",
    )
    assert "Đang phân tích bảng Orders" not in turn_unclosed[2]["content"]
    assert turn_unclosed[2]["content"] == "(Đầu ra trước đó không đúng định dạng TYPE + SQL)"


def test_build_date_anchors_block_boundaries_and_invalid() -> None:
    """Verify month-end clamping, Q1 year rollover, and safe fallback on invalid dates."""
    mar31 = build_date_anchors_block("2026-03-31")
    assert "Hôm qua: 2026-03-30" in mar31
    assert "Tuần này: 2026-03-30..2026-03-31" in mar31
    assert "Tuần trước: 2026-03-23..2026-03-29" in mar31
    assert "Tháng trước: 2026-02-01..2026-02-28 (cùng số ngày: 2026-02-01..2026-02-28)" in mar31
    assert "Quý này: 2026-01-01..2026-03-31 | Quý trước: 2025-10-01..2025-12-31" in mar31

    jan15 = build_date_anchors_block("2026-01-15")
    assert "Tháng trước: 2025-12-01..2025-12-31 (cùng số ngày: 2025-12-01..2025-12-15)" in jan15
    assert "Quý trước: 2025-10-01..2025-12-31" in jan15

    assert build_date_anchors_block("") == ""
    assert build_date_anchors_block("not-a-date") == ""


def test_tier1_full_promotion_small_db_and_small_linked_tables_with_enriched_tier2() -> None:
    """Verify small DBs & <=20-col linked tables promote to Tier 1 while wide tables emit enriched Tier 2."""
    # 1. Small DB (<= 25 active cols) promotes ALL active non-EMPTY cols into Tier 1 (omitting Tier 2),
    #    preserving parenthesized and SQL-keyword column names verbatim without truncation.
    small_meta = _sample_metadata()
    small_meta["Orders.Đơn vị (tính)"] = {
        "table_name": "Orders",
        "col_name": "Đơn vị (tính)",
        "sqlite_type": "TEXT",
        "data_format": "STRING",
        "distinct_count": 3,
        "top_10_samples": {"gói": 10, "thùng": 5, "lon": 2},
        "minimal_profile": 'Cột "Đơn vị (tính)" biểu thị đơn vị tính.',
        "maximal_profile": 'Cột "Đơn vị (tính)" biểu thị đơn vị tính.',
    }
    small_meta["Orders.Date order"] = {
        "table_name": "Orders",
        "col_name": "Date order",
        "sqlite_type": "TEXT",
        "data_format": "ISO_DATE",
        "distinct_count": 30,
        "minimal_profile": 'Cột "Date order" là ngày đặt.',
        "maximal_profile": 'Cột "Date order" là ngày đặt.',
    }
    small_raw = {
        "tables": {
            "Orders": {
                "row_count": 2,
                "sample_rows": [
                    {
                        "order_id": "ORD01",
                        "amount": 100000,
                        "status": "Đã hoàn thành",
                        "order_date": "2026-03-01",
                        "channel": "S1",
                        "Đơn vị (tính)": "thùng",
                        "Date order": "2026-03-01",
                    }
                ],
                "columns": {},
            }
        }
    }
    link_res = SchemaLinkingResult(
        final_linked_schema={'"Orders"."order_id"'},
        canonical_schema={"Orders.order_id"},
    )
    small_msgs = build_sql_generation_messages(
        question="Doanh thu tháng 3?",
        as_of_date="2026-03-31",
        linking_result=link_res,
        processed_metadata=small_meta,
        raw_profile=small_raw,
    )
    small_user = small_msgs[1]["content"]
    assert '"amount"' in small_user
    assert '"status"' in small_user
    assert '"Đơn vị (tính)" TEXT' in small_user
    assert '"Đơn vị (tính"' not in small_user
    assert '"Date order" TEXT' in small_user
    assert '"notes"' not in small_user  # EMPTY column excluded
    assert '-- Sample rows ("Orders"):' in small_user
    assert "Các cột khác trong các bảng liên quan" not in small_user

    # 2. Large DB (> 25 active cols): small linked table (<= 20 cols) promoted to Tier 1,
    #    wide linked table (> 20 cols) emits remaining cols in Tier 2 with enum<=25 + descriptions
    large_meta: dict[str, dict] = {}
    for i in range(24):
        large_meta[f"WideTbl.col_{i}"] = {
            "table_name": "WideTbl",
            "col_name": f"col_{i}",
            "sqlite_type": "INTEGER",
            "data_format": "INTEGER",
            "distinct_count": 100,
            "minimal_profile": f'Cột "col_{i}" là chỉ số số học {i}.',
            "maximal_profile": f'Cột "col_{i}" là chỉ số số học {i}.',
        }
    large_meta["WideTbl.unit_col"] = {
        "table_name": "WideTbl",
        "col_name": "unit_col",
        "sqlite_type": "TEXT",
        "data_format": "STRING",
        "distinct_count": 16,
        "top_10_samples": {"gói": 50, "thùng": 20, "lon": 15},
        "minimal_profile": 'Cột "unit_col" biểu thị đơn vị tính bán hàng.',
        "maximal_profile": 'Cột "unit_col" biểu thị đơn vị tính bán hàng.',
    }
    for j in range(5):
        large_meta[f"SmallTbl.s_{j}"] = {
            "table_name": "SmallTbl",
            "col_name": f"s_{j}",
            "sqlite_type": "TEXT",
            "data_format": "STRING",
            "distinct_count": 10,
            "minimal_profile": f'Cột "s_{j}" thuộc bảng nhỏ.',
            "maximal_profile": f'Cột "s_{j}" thuộc bảng nhỏ.',
        }

    large_link = SchemaLinkingResult(
        final_linked_schema={'"WideTbl"."col_0"', '"SmallTbl"."s_0"'},
        canonical_schema={"WideTbl.col_0", "SmallTbl.s_0"},
    )
    large_msgs = build_sql_generation_messages(
        question="Kiểm tra bảng rộng và bảng nhỏ",
        as_of_date="2026-03-31",
        linking_result=large_link,
        processed_metadata=large_meta,
    )
    large_user = large_msgs[1]["content"]
    t1_part, t2_part = large_user.split(
        "Các cột khác trong các bảng liên quan (dự phòng nếu cần lọc/nhóm thêm):"
    )
    # All 5 cols of SmallTbl promoted to Tier 1; none left for Tier 2
    for j in range(5):
        assert f'"s_{j}"' in t1_part
    assert '"SmallTbl"' not in t2_part
    # WideTbl unlinked enum (distinct_count=16 <= 25) rendered in Tier 2 with enum values + desc
    assert '"unit_col" (enum: \'gói\', \'thùng\', \'lon\') — biểu thị đơn vị tính bán hàng.' in t2_part
    assert '"col_1" [INTEGER] — là chỉ số số học 1.' in t2_part


def test_prompt_contracts_date_precedence_and_calendar_rules() -> None:
    """Verify P0 date-before-string precedence, P1 calendar lookup rule, and P2 anti-nesting rule."""
    from zaic_2026_datamate.constants import (
        DEFAULT_CALENDAR_README,
        SCHEMA_LINKING_SYSTEM_PROMPT,
        SQL_GENERATION_SYSTEM_PROMPT,
    )

    date_pos = SQL_GENERATION_SYSTEM_PROMPT.index("- date:")
    string_pos = SQL_GENERATION_SYSTEM_PROMPT.index("- string:")
    assert date_pos < string_pos
    assert "KHÔNG phải ngày/tháng" in SQL_GENERATION_SYSTEM_PROMPT
    assert "tuyệt đối không tự suy đoán ngày Dương lịch thủ công" in SQL_GENERATION_SYSTEM_PROMPT
    assert "tuyệt đối không tự suy đoán ngày Dương lịch thủ công" in SCHEMA_LINKING_SYSTEM_PROMPT
    assert "không lồng hàm quá sâu" in SCHEMA_LINKING_SYSTEM_PROMPT
    assert "lunar_day, lunar_month, lunar_year" in DEFAULT_CALENDAR_README



