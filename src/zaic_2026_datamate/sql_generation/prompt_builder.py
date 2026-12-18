"""Prefix-cache-friendly 2-tier prompt construction and multi-turn repair messaging."""

from __future__ import annotations

import calendar
import re
from collections.abc import Iterable
from datetime import date, timedelta
from typing import Any

from zaic_2026_datamate.constants import (
    DEFAULT_DDL_MAX_SAMPLE_CHARS,
    DEFAULT_MAX_README_CHARS,
    DEFAULT_SMALL_DB_MAX_COLS,
    DEFAULT_TIER1_FULL_TABLE_MAX_COLS,
    DEFAULT_TIER2_DESC_MAX_CHARS,
    DEFAULT_TIER2_ENUM_MAX_DISTINCT,
    DEFAULT_TIER2_ENUM_MAX_SAMPLES,
    SQL_GENERATION_SYSTEM_PROMPT,
    SQL_SELF_CORRECTION_USER_TEMPLATE,
)
from zaic_2026_datamate.ingestion.sql_utils import quote_ident
from zaic_2026_datamate.profiling.profile_summarizer import (
    ChatMessage,
    format_full_readme,
)
from zaic_2026_datamate.schema_linking.context_builder import (
    SchemaContextBuilder,
)
from zaic_2026_datamate.schema_linking.ddl_formatter import (
    extract_column_dict,
    sanitize_sql_comment,
)
from zaic_2026_datamate.schema_linking.post_processor import (
    SchemaPostProcessor,
    clean_candidate_field,
)
from zaic_2026_datamate.schema_linking.task_aligned_linker import SchemaLinkingResult

_THINK_TAG_BLOCK_RE: re.Pattern[str] = re.compile(
    r"<think>.*?</think>",
    re.IGNORECASE | re.DOTALL,
)
_OPEN_THINK_TAG_RE: re.Pattern[str] = re.compile(r"<think>", re.IGNORECASE)
_CLOSE_THINK_TAG_RE: re.Pattern[str] = re.compile(r"</think>", re.IGNORECASE)
_UNCLOSED_THINK_RE: re.Pattern[str] = re.compile(
    r"<think>.*$",
    re.IGNORECASE | re.DOTALL,
)
_TYPE_HEADER_LINE_RE: re.Pattern[str] = re.compile(
    r"^\s*TYPE\s*:\s*.+$",
    re.IGNORECASE | re.MULTILINE,
)
_FALLBACK_ASSISTANT_SNIPPET: str = "(Đầu ra trước đó không đúng định dạng TYPE + SQL)"
_MAX_SNIPPET_CHARS: int = 300


def extract_tier2_sample_values(
    col_meta: dict[str, Any],
    raw_col_meta: dict[str, Any] | None = None,
    max_samples: int = DEFAULT_TIER2_ENUM_MAX_SAMPLES,
    max_sample_chars: int = DEFAULT_DDL_MAX_SAMPLE_CHARS,
) -> list[str]:
    """Extract SQL-quoted sample values for a Tier-2 enum column.

    Prioritizes ``top_10_samples`` sorted by descending frequency before falling back
    to ``sample_values``. Values are sanitized and single-quote escaped.
    """
    raw_values: list[Any] = []
    sources = [src for src in (col_meta, raw_col_meta) if isinstance(src, dict)]

    for src in sources:
        top_samples = src.get("top_10_samples")
        if isinstance(top_samples, dict) and top_samples:
            ordered = sorted(
                top_samples.items(),
                key=lambda kv: (
                    -(kv[1] if isinstance(kv[1], (int, float)) else 0),
                    str(kv[0]),
                ),
            )
            raw_values.extend(k for k, _ in ordered)
            break

    if not raw_values:
        for src in sources:
            sample_list = src.get("sample_values")
            if isinstance(sample_list, list) and sample_list:
                raw_values.extend(sample_list)
                break

    quoted_samples: list[str] = []
    seen: set[str] = set()
    for val in raw_values:
        if val is None:
            continue
        cleaned = sanitize_sql_comment(val, max_len=max_sample_chars)
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        escaped = cleaned.replace("'", "''")
        quoted_samples.append(f"'{escaped}'")
        if len(quoted_samples) >= max_samples:
            break
    return quoted_samples


def _get_raw_tables_map(raw_profile: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Return the raw table-name to column-map lookup from raw_profile if present."""
    if not isinstance(raw_profile, dict):
        return {}
    tables = raw_profile.get("tables")
    if not isinstance(tables, dict):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for tbl_name, tbl_info in tables.items():
        if isinstance(tbl_info, dict) and isinstance(tbl_info.get("columns"), dict):
            result[str(tbl_name)] = tbl_info["columns"]
    return result


def _extract_tier2_compact_desc(
    col_name: str,
    col_meta: dict[str, Any],
    max_chars: int = DEFAULT_TIER2_DESC_MAX_CHARS,
) -> str:
    """Extract a concise sanitized semantic description for a Tier-2 backup column."""
    if max_chars <= 0:
        return ""
    raw = col_meta.get("minimal_profile") or ""
    if not isinstance(raw, str) or not raw.strip():
        return ""
    cleaned = sanitize_sql_comment(raw)
    # Strip redundant leading 'Cột "<col_name>" ' or 'Cột <col_name> ' prefix
    prefix_re = re.compile(
        rf'^Cột\s+"?{re.escape(col_name)}"?\s*',
        re.IGNORECASE,
    )
    cleaned = prefix_re.sub("", cleaned).strip()
    if not cleaned:
        return ""
    if len(cleaned) > max_chars:
        return f"{cleaned[:max_chars].rstrip()}..."
    return cleaned


def _get_active_table_columns(
    processed_metadata: dict[str, Any],
    raw_profile: dict[str, Any] | None = None,
) -> dict[str, set[str]]:
    """Group all active non-EMPTY columns by table as SQL-quoted ``"table"."col"`` strings."""
    all_cols = SchemaContextBuilder().get_all_tables_and_columns(
        processed_metadata,
        raw_profile=raw_profile,
    )
    col_dict = extract_column_dict(processed_metadata)
    raw_tables = _get_raw_tables_map(raw_profile)
    by_table: dict[str, set[str]] = {}
    for col_key in all_cols:
        if "." not in col_key:
            continue
        tbl_name, col_name = col_key.split(".", 1)
        col_meta = col_dict.get(col_key, {})
        raw_col_meta = raw_tables.get(tbl_name, {}).get(col_name, {})
        fmt = str(
            (col_meta.get("data_format") if isinstance(col_meta, dict) else "")
            or (raw_col_meta.get("data_format") if isinstance(raw_col_meta, dict) else "")
            or ""
        ).strip().upper()
        if fmt == "EMPTY":
            continue
        quoted_key = f"{quote_ident(tbl_name)}.{quote_ident(col_name)}"
        by_table.setdefault(tbl_name, set()).add(quoted_key)
    return by_table


def format_tier2_remaining_columns(
    canonical_schema: Iterable[str],
    processed_metadata: dict[str, Any],
    raw_profile: dict[str, Any] | None = None,
    max_enum_distinct: int = DEFAULT_TIER2_ENUM_MAX_DISTINCT,
    max_enum_samples: int = DEFAULT_TIER2_ENUM_MAX_SAMPLES,
    max_desc_chars: int = DEFAULT_TIER2_DESC_MAX_CHARS,
) -> str:
    """Format non-linked remaining columns of linked tables in compact 1-line-per-table form.

    Normalizes every field key through ``clean_candidate_field`` so both quoted
    (``"Table"."Col"``) and unquoted (``Table.Col``) inputs work consistently.
    Skips columns already present in Tier 1 and columns with ``data_format == "EMPTY"``.
    """
    normalized_tier1: set[str] = set()
    linked_tables: set[str] = set()
    for entry in canonical_schema:
        tbl_name, col_name = clean_candidate_field(str(entry))
        if not tbl_name or not col_name:
            continue
        normalized_tier1.add(f"{tbl_name}.{col_name}")
        linked_tables.add(tbl_name)

    if not linked_tables:
        return ""

    col_dict = extract_column_dict(processed_metadata)
    raw_tables = _get_raw_tables_map(raw_profile)

    table_columns: dict[str, dict[str, dict[str, Any]]] = {
        tbl: {} for tbl in linked_tables
    }
    for full_key, meta in col_dict.items():
        if "." not in full_key:
            continue
        tbl_name, col_name = full_key.split(".", 1)
        if tbl_name in table_columns and isinstance(meta, dict):
            table_columns[tbl_name][col_name] = meta

    for tbl_name in linked_tables:
        raw_cols = raw_tables.get(tbl_name, {})
        for col_name, raw_meta in raw_cols.items():
            if col_name not in table_columns[tbl_name] and isinstance(raw_meta, dict):
                table_columns[tbl_name][col_name] = raw_meta

    lines: list[str] = []
    for tbl_name in sorted(linked_tables):
        cols_for_tbl = table_columns.get(tbl_name, {})
        raw_cols_for_tbl = raw_tables.get(tbl_name, {})
        rendered_cols: list[str] = []

        for col_name in sorted(cols_for_tbl.keys()):
            if f"{tbl_name}.{col_name}" in normalized_tier1:
                continue

            col_meta = cols_for_tbl[col_name]
            raw_col_meta = (
                raw_cols_for_tbl.get(col_name)
                if isinstance(raw_cols_for_tbl.get(col_name), dict)
                else None
            )

            data_format = str(
                col_meta.get("data_format")
                or (raw_col_meta.get("data_format") if raw_col_meta else "")
                or ""
            ).strip()
            if data_format.upper() == "EMPTY":
                continue

            distinct_val = col_meta.get("distinct_count")
            if distinct_val is None and raw_col_meta is not None:
                distinct_val = raw_col_meta.get("distinct_count")
            distinct_count = (
                int(distinct_val) if isinstance(distinct_val, (int, float)) else 0
            )

            quoted_col = quote_ident(col_name)
            desc = _extract_tier2_compact_desc(
                col_name=col_name,
                col_meta=col_meta,
                max_chars=max_desc_chars,
            )
            desc_suffix = f" — {desc}" if desc else ""
            if 1 < distinct_count <= max_enum_distinct:
                samples = extract_tier2_sample_values(
                    col_meta,
                    raw_col_meta=raw_col_meta,
                    max_samples=max_enum_samples,
                )
                if samples:
                    rendered_cols.append(
                        f"{quoted_col} (enum: {', '.join(samples)}){desc_suffix}"
                    )
                    continue

            display_format = (
                data_format
                or str(
                    col_meta.get("sqlite_type")
                    or (raw_col_meta.get("sqlite_type") if raw_col_meta else "")
                    or "TEXT"
                ).strip()
            )
            rendered_cols.append(f"{quoted_col} [{display_format}]{desc_suffix}")

        if rendered_cols:
            lines.append(
                f"- Bảng {quote_ident(tbl_name)}: {'; '.join(rendered_cols)}"
            )

    return "\n".join(lines)


def build_date_anchors_block(as_of_date: str) -> str:
    """Compute compact ISO date anchors from ``as_of_date`` for relative time queries."""
    raw = (as_of_date or "").strip()
    if len(raw) < 10:
        return ""
    try:
        ref = date.fromisoformat(raw[:10])
    except ValueError:
        return ""

    yesterday = ref - timedelta(days=1)
    week_start = ref - timedelta(days=ref.weekday())
    prev_week_start = week_start - timedelta(days=7)
    prev_week_end = week_start - timedelta(days=1)

    prev_month_year, prev_month = (
        (ref.year - 1, 12) if ref.month == 1 else (ref.year, ref.month - 1)
    )
    prev_month_last_day = calendar.monthrange(prev_month_year, prev_month)[1]
    prev_month_start = date(prev_month_year, prev_month, 1)
    prev_month_end = date(prev_month_year, prev_month, prev_month_last_day)
    prev_month_same_day = date(
        prev_month_year, prev_month, min(ref.day, prev_month_last_day)
    )

    q_index = (ref.month - 1) // 3
    q_start = date(ref.year, q_index * 3 + 1, 1)
    if q_index == 0:
        prev_q_year, prev_q_start_month = ref.year - 1, 10
    else:
        prev_q_year, prev_q_start_month = ref.year, (q_index - 1) * 3 + 1
    prev_q_end_month = prev_q_start_month + 2
    prev_q_start = date(prev_q_year, prev_q_start_month, 1)
    prev_q_end = date(
        prev_q_year,
        prev_q_end_month,
        calendar.monthrange(prev_q_year, prev_q_end_month)[1],
    )

    return "\n".join(
        [
            "Mốc ngày quy đổi:",
            (
                f"- Hôm qua: {yesterday.isoformat()} | "
                f"Tuần này: {week_start.isoformat()}..{ref.isoformat()} | "
                f"Tuần trước: {prev_week_start.isoformat()}..{prev_week_end.isoformat()}"
            ),
            (
                f"- Tháng trước: {prev_month_start.isoformat()}..{prev_month_end.isoformat()} "
                f"(cùng số ngày: {prev_month_start.isoformat()}..{prev_month_same_day.isoformat()})"
            ),
            (
                f"- Quý này: {q_start.isoformat()}..{ref.isoformat()} | "
                f"Quý trước: {prev_q_start.isoformat()}..{prev_q_end.isoformat()}"
            ),
        ]
    )


def build_sql_system_prompt(
    rulebook_text: str = "",
    business_readme: str = "",
) -> str:
    """Build the static per-business system prompt for vLLM Automatic Prefix Caching.

    Combines:
      1. 5-step CoT + TYPE/SQL output contract (``SQL_GENERATION_SYSTEM_PROMPT``).
      2. Full split ``rulebook.md`` (without top-k truncation).
      3. Full NFC-normalized business ``README.md`` (bounded by ``DEFAULT_MAX_README_CHARS``,
         preserving verbatim table/column definitions and conventions).
    """
    sections: list[str] = [SQL_GENERATION_SYSTEM_PROMPT.strip()]

    cleaned_rulebook = rulebook_text.strip()
    if cleaned_rulebook:
        sections.append(f"Quy tắc nghiệp vụ (Rulebook):\n{cleaned_rulebook}")

    full_readme = format_full_readme(
        business_readme,
        max_chars=DEFAULT_MAX_README_CHARS,
    )
    if full_readme:
        sections.append(
            "Tài liệu mô tả dữ liệu & Quy ước nghiệp vụ doanh nghiệp (nguyên văn README):\n"
            f"{full_readme}"
        )

    return "\n\n".join(sections)


def build_sql_generation_messages(
    question: str,
    as_of_date: str,
    linking_result: SchemaLinkingResult,
    processed_metadata: dict[str, Any],
    raw_profile: dict[str, Any] | None = None,
    *,
    rulebook_text: str = "",
    business_readme: str = "",
    system_prompt: str | None = None,
    max_enum_distinct: int = DEFAULT_TIER2_ENUM_MAX_DISTINCT,
    max_enum_samples: int = DEFAULT_TIER2_ENUM_MAX_SAMPLES,
    max_tier2_desc_chars: int = DEFAULT_TIER2_DESC_MAX_CHARS,
    small_db_max_cols: int = DEFAULT_SMALL_DB_MAX_COLS,
    tier1_full_table_max_cols: int = DEFAULT_TIER1_FULL_TABLE_MAX_COLS,
) -> list[ChatMessage]:
    """Assemble the initial ``[system, user]`` chat messages for SQL generation.

    Uses a 2-tier schema layout inside the user prompt:
      - Tier 1: Maximal SQLite DDL (with sample rows) of linked columns + grounded literals.
        On small databases (``<= small_db_max_cols`` active columns) or ``small_db_fast_path``,
        all active non-EMPTY columns are promoted to Tier 1. On larger databases, any linked
        table with ``<= tier1_full_table_max_cols`` active non-EMPTY columns also has all of
        its active columns promoted to Tier 1 to prevent dropping critical metrics/units.
      - Tier 2: Compact remaining columns (with enum hints and concise descriptions) for
        wide linked tables (``> tier1_full_table_max_cols`` active columns).
    Falls back to all active columns in Tier 1 (omitting Tier 2) if schema linking
    returned an empty schema.
    """
    resolved_system = (
        system_prompt
        if system_prompt is not None
        else build_sql_system_prompt(
            rulebook_text=rulebook_text,
            business_readme=business_readme,
        )
    )

    active_by_table = _get_active_table_columns(
        processed_metadata,
        raw_profile=raw_profile,
    )
    all_active_cols: set[str] = set().union(*active_by_table.values()) if active_by_table else set()

    if linking_result.final_linked_schema:
        if linking_result.small_db_fast_path or (
            small_db_max_cols > 0 and 0 < len(all_active_cols) <= small_db_max_cols
        ):
            tier1_cols = set(all_active_cols) | set(linking_result.final_linked_schema)
        else:
            tier1_cols = set(linking_result.final_linked_schema)
            if tier1_full_table_max_cols > 0:
                linked_tables: set[str] = set()
                for entry in linking_result.canonical_schema or linking_result.final_linked_schema:
                    tbl_name, col_name = clean_candidate_field(str(entry))
                    if tbl_name and col_name:
                        linked_tables.add(tbl_name)
                for tbl_name in linked_tables:
                    tbl_active = active_by_table.get(tbl_name, set())
                    if 0 < len(tbl_active) <= tier1_full_table_max_cols:
                        tier1_cols.update(tbl_active)

        tier1_ddl = SchemaPostProcessor.format_for_sql_generation(
            tier1_cols,
            processed_metadata,
            raw_profile=raw_profile,
            grounded_literals=linking_result.grounded_literals,
        )
        tier2_text = format_tier2_remaining_columns(
            tier1_cols,
            processed_metadata,
            raw_profile=raw_profile,
            max_enum_distinct=max_enum_distinct,
            max_enum_samples=max_enum_samples,
            max_desc_chars=max_tier2_desc_chars,
        )
    else:
        if all_active_cols:
            fallback_cols = all_active_cols
        else:
            raw_all_cols = SchemaContextBuilder().get_all_tables_and_columns(
                processed_metadata,
                raw_profile=raw_profile,
            )
            fallback_cols = {
                f"{quote_ident(k.split('.', 1)[0])}.{quote_ident(k.split('.', 1)[1])}"
                for k in raw_all_cols
                if "." in k
            }
        tier1_ddl = SchemaPostProcessor.format_for_sql_generation(
            fallback_cols,
            processed_metadata,
            raw_profile=raw_profile,
            grounded_literals=linking_result.grounded_literals,
        )
        tier2_text = ""

    date_header = f"Ngày tham chiếu (as_of_date): {as_of_date}"
    anchors_block = build_date_anchors_block(as_of_date)
    if anchors_block:
        date_header = f"{date_header}\n{anchors_block}"

    user_blocks: list[str] = [
        date_header,
        f"Câu hỏi: {question}",
        f"Lược đồ SQLite DDL (đã liên kết):\n{tier1_ddl}",
    ]
    if tier2_text:
        user_blocks.append(
            "Các cột khác trong các bảng liên quan (dự phòng nếu cần lọc/nhóm thêm):\n"
            f"{tier2_text}"
        )

    return [
        {"role": "system", "content": resolved_system},
        {"role": "user", "content": "\n\n".join(user_blocks)},
    ]


def _sanitize_assistant_snippet(text: str) -> str:
    """Strip thinking traces (including Qwen3.5 prefilled <think>) for repair history."""
    raw = (text or "").strip()
    if not raw:
        return _FALLBACK_ASSISTANT_SNIPPET

    close_matches = list(_CLOSE_THINK_TAG_RE.finditer(raw))
    if close_matches:
        cleaned = raw[close_matches[-1].end() :].strip()
    elif _OPEN_THINK_TAG_RE.search(raw):
        cleaned = _UNCLOSED_THINK_RE.sub("", _THINK_TAG_BLOCK_RE.sub("", raw)).strip()
    elif not _TYPE_HEADER_LINE_RE.search(raw):
        # Qwen3.5 chat template prefills <think>; output without </think> or TYPE: is unclosed reasoning
        return _FALLBACK_ASSISTANT_SNIPPET
    else:
        cleaned = raw

    cleaned = _THINK_TAG_BLOCK_RE.sub("", cleaned)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    cleaned = _CLOSE_THINK_TAG_RE.sub("", cleaned).strip()
    if not cleaned:
        return _FALLBACK_ASSISTANT_SNIPPET
    if len(cleaned) > _MAX_SNIPPET_CHARS:
        return f"{cleaned[:_MAX_SNIPPET_CHARS].rstrip()}..."
    return cleaned


def append_repair_turn(
    conversation_messages: list[ChatMessage],
    failed_type: str | None,
    failed_sql: str,
    raw_payload_snippet: str,
    error_feedback: str,
) -> list[ChatMessage]:
    """Append a clean ``(assistant, user)`` self-correction pair to the chat history.

    Preserves all prior turns byte-identically for vLLM Automatic Prefix Caching
    while stripping ``<think>`` traces from assistant turns and ensuring assistant
    content is never empty.
    """
    clean_sql = failed_sql.strip()
    clean_type = (failed_type or "").strip()

    if clean_type and clean_sql:
        assistant_content = f"TYPE: {clean_type}\n```sql\n{clean_sql}\n```"
    elif clean_type == "unanswerable":
        snippet = _sanitize_assistant_snippet(raw_payload_snippet)
        if snippet.upper().startswith("TYPE:"):
            assistant_content = snippet
        else:
            assistant_content = f"TYPE: unanswerable\n{snippet}"
    else:
        assistant_content = _sanitize_assistant_snippet(raw_payload_snippet)

    repair_user_content = SQL_SELF_CORRECTION_USER_TEMPLATE.format(
        error_feedback=error_feedback.strip()
    )

    return [
        *conversation_messages,
        {"role": "assistant", "content": assistant_content},
        {"role": "user", "content": repair_user_content},
    ]


__all__ = [
    "append_repair_turn",
    "build_date_anchors_block",
    "build_sql_generation_messages",
    "build_sql_system_prompt",
    "extract_tier2_sample_values",
    "format_tier2_remaining_columns",
]
