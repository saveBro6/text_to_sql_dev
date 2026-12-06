"""Deterministic Maximal Profile Composer.

Combines minimal semantic profile with cleaned raw profiling statistics,
cleaning provenance, unified view metadata, and Containment + Jaccard
cross-table join candidates without LLM inference or hardcoded column heuristics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from zaic_2026_datamate.constants import (
    DATE_FORMATS,
    MAXIMAL_DOMINANT_RATIO,
    MAXIMAL_ENUM_MAX_DISTINCT,
    MAXIMAL_MAX_JOINS_PER_COLUMN,
    MAXIMAL_MAX_VALUE_CHARS,
    MAXIMAL_TOP_VALUES,
    RANGE_ELIGIBLE_FORMATS,
)
from zaic_2026_datamate.profiling.raw_profiler import (
    ColumnProfile,
    DatabaseProfile,
)

JoinDirection = Literal["fk_to_pk", "pk_to_fk", "peer"]


@dataclass(frozen=True)
class TableContext:
    """Structural metadata for an individual table or view."""

    table_name: str
    row_count: int
    is_view: bool
    is_unified_view: bool
    source_tables: tuple[str, ...]
    note: str | None = None


@dataclass(frozen=True)
class JoinRef:
    """Filtered candidate join target for a column with containment and direction metrics."""

    target_col: str
    containment: float
    jaccard: float
    resemblance: float
    overlap_count: int
    is_target_unique: bool = False
    is_source_unique: bool = False
    direction: JoinDirection = "peer"
    requires_date_cast: bool = False


def _truncate_val(val: Any, max_len: int = MAXIMAL_MAX_VALUE_CHARS) -> str:
    """Format and truncate a sample literal to prevent prompt overflow."""
    text = str(val).replace("\r", " ").replace("\n", " ").strip()
    if len(text) > max_len:
        return f"{text[:max_len]}..."
    return text


def _resolve_direction(src_unique: bool, dst_unique: bool) -> JoinDirection:
    """Resolve structural join cardinality direction from endpoint uniqueness."""
    if not src_unique and dst_unique:
        return "fk_to_pk"
    if src_unique and not dst_unique:
        return "pk_to_fk"
    return "peer"


def _format_type_segment(col_stats: ColumnProfile | dict[str, Any]) -> str:
    """Build the format and cleaning provenance segment for a cleaned column."""
    data_format = str(col_stats.get("data_format") or "STRING")
    is_fixed_length = bool(col_stats.get("is_fixed_length"))
    min_str_len = col_stats.get("min_str_len")
    max_str_len = col_stats.get("max_str_len")
    cleaned_from = col_stats.get("cleaned_from")

    if data_format == "FIXED_CODE" and is_fixed_length and min_str_len is not None:
        base = f"Định dạng: FIXED_CODE (độ dài {min_str_len} ký tự)"
    elif data_format == "ISO_DATE":
        base = "Định dạng: ISO_DATE (YYYY-MM-DD)"
    elif data_format == "ISO_DATETIME":
        base = "Định dạng: ISO_DATETIME (YYYY-MM-DD HH:MM:SS)"
    elif data_format == "FREE_TEXT" and max_str_len is not None:
        base = f"Định dạng: FREE_TEXT (tối đa {int(max_str_len):,} ký tự)"
    elif is_fixed_length and min_str_len is not None and data_format == "STRING":
        base = f"Định dạng: STRING (độ dài {min_str_len} ký tự)"
    else:
        base = f"Định dạng: {data_format}"

    if cleaned_from:
        if base.endswith(")"):
            return f"{base[:-1]}, đã chuẩn hóa từ {cleaned_from})"
        return f"{base} (đã chuẩn hóa từ {cleaned_from})"
    return base


def build_table_context(
    db_profile: DatabaseProfile | dict[str, Any],
) -> dict[str, TableContext]:
    """Extract structural context for all tables and views in the database profile."""
    ctx_map: dict[str, TableContext] = {}
    tables = db_profile.get("tables", {})
    for tbl_name, t_info in tables.items():
        ctx_map[tbl_name] = TableContext(
            table_name=tbl_name,
            row_count=int(t_info.get("row_count", 0) or 0),
            is_view=bool(t_info.get("is_view", False)),
            is_unified_view=bool(t_info.get("is_unified_view", False)),
            source_tables=tuple(t_info.get("source_tables", [])),
            note=t_info.get("note"),
        )
    return ctx_map


def build_join_index(
    db_profile: DatabaseProfile | dict[str, Any],
) -> dict[str, list[JoinRef]]:
    """Index candidate containment/Jaccard join relationships per column.

    Filters and ranks:
      - Suppresses spurious business-to-business date joins while preserving joins
        with the dedicated 'calendar' lookup table.
      - Indexes both directions (col1 -> col2 and col2 -> col1) with structural
        cardinality direction (fk_to_pk, pk_to_fk, peer) and ISO_DATETIME -> ISO_DATE
        date-cast requirement flags.
      - Deduplicates targets and ranks by (is_target_unique, containment, jaccard,
        overlap_count) descending, trimmed to MAXIMAL_MAX_JOINS_PER_COLUMN.
    """
    tables = db_profile.get("tables", {})
    raw_joins = db_profile.get("undocumented_joins", [])

    def _get_col_meta(key: str) -> tuple[str, str, dict[str, Any]]:
        parts = key.split(".", 1)
        t_name = parts[0]
        c_name = parts[1] if len(parts) > 1 else key
        tbl_info = tables.get(t_name, {})
        col_info = tbl_info.get("columns", {}).get(c_name, {})
        return t_name, c_name, col_info

    def _resolve_unique(
        explicit_flag: Any,
        tbl_name: str,
        col_info: dict[str, Any],
    ) -> bool:
        if explicit_flag is not None:
            return bool(explicit_flag)
        if col_info.get("is_unique") is not None:
            return bool(col_info["is_unique"])
        t_rows = int(tables.get(tbl_name, {}).get("row_count", 0) or 0)
        c_null = int(col_info.get("null_count", 0) or 0)
        c_dist = int(col_info.get("distinct_count", 0) or 0)
        return bool(c_dist > 0 and t_rows > 0 and c_dist == (t_rows - c_null))

    directed_joins: dict[str, list[JoinRef]] = {}

    for j in raw_joins:
        col1 = j.get("col1", "")
        col2 = j.get("col2", "")
        if not col1 or not col2:
            continue

        containment_raw = j.get("containment")
        resemblance_raw = j.get("resemblance")
        containment = float(
            containment_raw
            if containment_raw is not None
            else (resemblance_raw if resemblance_raw is not None else 0.0)
        )
        resemblance = float(
            resemblance_raw if resemblance_raw is not None else containment
        )
        jaccard = float(j.get("jaccard", 0.0) or 0.0)
        overlap_count = int(j.get("overlap_count", 0) or 0)

        t1, _, cinfo1 = _get_col_meta(col1)
        t2, _, cinfo2 = _get_col_meta(col2)

        fmt1 = str(cinfo1.get("data_format", "") or "")
        fmt2 = str(cinfo2.get("data_format", "") or "")
        is_date1 = fmt1 in DATE_FORMATS
        is_date2 = fmt2 in DATE_FORMATS
        if (
            is_date1
            and is_date2
            and t1.lower() != "calendar"
            and t2.lower() != "calendar"
        ):
            continue

        requires_date_cast = (fmt1 == "ISO_DATETIME" and fmt2 == "ISO_DATE") or (
            fmt1 == "ISO_DATE" and fmt2 == "ISO_DATETIME"
        )

        is_c1_unique = _resolve_unique(j.get("is_col1_unique"), t1, cinfo1)
        is_c2_unique = _resolve_unique(j.get("is_col2_unique"), t2, cinfo2)

        directed_joins.setdefault(col1, []).append(
            JoinRef(
                target_col=col2,
                containment=containment,
                jaccard=jaccard,
                resemblance=resemblance,
                overlap_count=overlap_count,
                is_target_unique=is_c2_unique,
                is_source_unique=is_c1_unique,
                direction=_resolve_direction(is_c1_unique, is_c2_unique),
                requires_date_cast=requires_date_cast,
            )
        )
        directed_joins.setdefault(col2, []).append(
            JoinRef(
                target_col=col1,
                containment=containment,
                jaccard=jaccard,
                resemblance=resemblance,
                overlap_count=overlap_count,
                is_target_unique=is_c1_unique,
                is_source_unique=is_c2_unique,
                direction=_resolve_direction(is_c2_unique, is_c1_unique),
                requires_date_cast=requires_date_cast,
            )
        )

    final_index: dict[str, list[JoinRef]] = {}
    for col_key, refs in directed_joins.items():
        dedup: dict[str, JoinRef] = {}
        for r in refs:
            prev = dedup.get(r.target_col)
            if prev is None or (r.containment, r.jaccard, r.overlap_count) > (
                prev.containment,
                prev.jaccard,
                prev.overlap_count,
            ):
                dedup[r.target_col] = r
        sorted_refs = sorted(
            dedup.values(),
            key=lambda x: (
                -int(x.is_target_unique),
                -x.containment,
                -x.jaccard,
                -x.overlap_count,
                x.target_col,
            ),
        )
        final_index[col_key] = sorted_refs[:MAXIMAL_MAX_JOINS_PER_COLUMN]

    return final_index


def compose_maximal_profile(
    minimal_profile: str,
    table_name: str,
    col_name: str,
    col_stats: ColumnProfile | dict[str, Any],
    table_ctx: TableContext | None = None,
    joins: list[JoinRef] | None = None,
) -> str:
    """Deterministically assemble a comprehensive metadata profile string.

    Segments are combined in a canonical order:
      1. Minimal semantic summary (lead-in)
      2. Unified VIEW notice (if applicable)
      3. Cleaned format & cleaning provenance
      4. Null distribution, empty status, and unparsed cell warnings
      5. Cardinality, uniqueness, and structural key / repeated-code guidance
      6. Typed numerical / ISO date / fixed-code range bounds
      7. Full enumeration (distinct <= 10) or top frequent values
      8. Dominant value flag (if >= 90% concentration)
      9. Cross-table containment join candidates
    """
    _ = (table_name, col_name)
    segments: list[str] = []

    # 1. Minimal profile lead-in
    clean_min = minimal_profile.strip()
    if clean_min:
        segments.append(clean_min)

    # 2. Unified VIEW notice
    if table_ctx and table_ctx.is_unified_view and table_ctx.source_tables:
        sources_str = ", ".join(table_ctx.source_tables[:5])
        if len(table_ctx.source_tables) > 5:
            sources_str += "..."
        segments.append(
            f"Bảng thuộc VIEW hợp nhất {len(table_ctx.source_tables)} bảng phân vùng "
            f"({sources_str}); ưu tiên truy vấn VIEW này"
        )

    # 3. Cleaned format & provenance
    data_format = str(col_stats.get("data_format") or "STRING")
    cleaned_from = col_stats.get("cleaned_from")
    segments.append(_format_type_segment(col_stats))

    # 4. Null distribution & cleaning unparsed count
    null_count = int(col_stats.get("null_count", 0) or 0)
    unparsed_count = int(col_stats.get("unparsed_count", 0) or 0)
    total_rows = table_ctx.row_count if table_ctx else 0
    non_null_count = max(0, total_rows - null_count)

    is_completely_empty = bool(
        data_format == "EMPTY" or (total_rows > 0 and null_count >= total_rows)
    )

    if is_completely_empty:
        if unparsed_count > 0:
            segments.append(
                f"Cột rỗng 100%, không sử dụng "
                f"({unparsed_count:,} giá trị lỗi định dạng đã chuyển NULL)"
            )
        else:
            segments.append("Cột rỗng 100%, không sử dụng")
    elif total_rows > 0:
        if null_count == 0:
            segments.append(f"Không NULL ({total_rows:,} dòng)")
        else:
            pct = (null_count / total_rows) * 100
            null_seg = f"Chứa {null_count:,}/{total_rows:,} giá trị NULL ({pct:.1f}%)"
            if unparsed_count > 0:
                null_seg += f", gồm {unparsed_count:,} giá trị lỗi định dạng"
            segments.append(null_seg)
    elif unparsed_count > 0:
        segments.append(f"Gồm {unparsed_count:,} giá trị lỗi định dạng đã chuyển NULL")

    # 5. Cardinality & structural key semantics
    distinct_count = int(col_stats.get("distinct_count", 0) or 0)
    top_samples: dict[str, int] = col_stats.get("top_10_samples") or {}
    join_list = joins or []

    raw_is_unique = col_stats.get("is_unique")
    if raw_is_unique is not None:
        is_unique = bool(raw_is_unique)
    else:
        is_unique = bool(
            distinct_count > 0 and total_rows > 0 and distinct_count == non_null_count
        )

    has_fk_join = any(j.direction == "fk_to_pk" for j in join_list)
    has_pk_join = any(j.direction == "pk_to_fk" for j in join_list)

    if not is_completely_empty:
        if distinct_count == 1:
            if top_samples:
                only_val = next(iter(top_samples.keys()))
                segments.append(
                    f"Cột hằng số (giá trị duy nhất: '{_truncate_val(only_val)}'), "
                    "không có ý nghĩa khi lọc/nhóm"
                )
            else:
                segments.append(
                    "Cột hằng số (chỉ 1 giá trị duy nhất), không có ý nghĩa khi lọc/nhóm"
                )
        elif is_unique and distinct_count > 1:
            is_pk_candidate = (null_count == 0) and (
                data_format == "FIXED_CODE"
                or has_pk_join
                or (data_format == "INTEGER" and not cleaned_from)
            )
            if is_pk_candidate:
                segments.append(
                    f"{distinct_count:,} giá trị duy nhất (ứng viên khóa chính)"
                )
            elif null_count > 0:
                segments.append(
                    f"{distinct_count:,} giá trị không NULL đều duy nhất (có chứa NULL)"
                )
            else:
                segments.append(
                    f"{distinct_count:,} giá trị khác nhau (không trùng lặp)"
                )
        elif distinct_count > 1:
            if data_format == "FIXED_CODE" or (
                has_fk_join and data_format not in DATE_FORMATS
            ):
                segments.append(
                    f"{distinct_count:,} giá trị khác nhau; mã lặp lại trên nhiều dòng "
                    "(dùng COUNT(DISTINCT ...) khi đếm)"
                )
            else:
                segments.append(f"{distinct_count:,} giá trị khác nhau")

    # 6. Typed range bounds
    if (
        not is_completely_empty
        and distinct_count > 1
        and data_format in RANGE_ELIGIBLE_FORMATS
    ):
        min_v = col_stats.get("min_val")
        max_v = col_stats.get("max_val")
        if (
            min_v is not None
            and max_v is not None
            and min_v != "N/A"
            and max_v != "N/A"
            and str(min_v) != str(max_v)
        ):
            segments.append(f"Khoảng: {_truncate_val(min_v)} → {_truncate_val(max_v)}")

    # 7. Sample values: full enumeration or top frequent
    if not is_completely_empty and distinct_count > 1 and top_samples:
        if distinct_count <= MAXIMAL_ENUM_MAX_DISTINCT:
            items_str = ", ".join(
                f"'{_truncate_val(k)}' ({int(v):,})" for k, v in top_samples.items()
            )
            segments.append(f"Tập giá trị đầy đủ: {items_str}")
        else:
            top_items = list(top_samples.keys())[:MAXIMAL_TOP_VALUES]
            items_str = ", ".join(f"'{_truncate_val(k)}'" for k in top_items)
            segments.append(f"Giá trị phổ biến: {items_str}")

    # 8. Dominant value flag (>= 90%)
    if not is_completely_empty and distinct_count > 1 and top_samples:
        denom = non_null_count
        if denom == 0 and distinct_count <= MAXIMAL_ENUM_MAX_DISTINCT:
            denom = sum(int(v) for v in top_samples.values())
        if denom > 0:
            dom_val, dom_cnt = max(top_samples.items(), key=lambda kv: int(kv[1]))
            ratio = int(dom_cnt) / denom
            if ratio >= MAXIMAL_DOMINANT_RATIO:
                pct = round(ratio * 100)
                segments.append(
                    f"Giá trị áp đảo: '{_truncate_val(dom_val)}' (chiếm {pct}%)"
                )

    # 9. Cross-table containment join candidates
    if join_list:
        join_strs: list[str] = []
        for j in join_list:
            parts = j.target_col.split(".", 1)
            if len(parts) == 2:
                formatted_target = f'"{parts[0]}"."{parts[1]}"'
            else:
                formatted_target = f'"{j.target_col}"'

            meta_parts = [
                f"bao phủ {j.containment:.2f}",
                f"Jaccard {j.jaccard:.2f}",
            ]
            if j.direction == "fk_to_pk" or (
                j.direction == "peer" and j.is_target_unique
            ):
                meta_parts.append("khóa chính")
            elif j.direction == "pk_to_fk":
                meta_parts.append("khóa ngoại")
            if j.requires_date_cast:
                meta_parts.append("so khớp ngày YYYY-MM-DD")

            join_strs.append(f"{formatted_target} ({', '.join(meta_parts)})")
        segments.append(f"Ứng viên Join: {'; '.join(join_strs)}")

    return " | ".join(segments)


__all__ = [
    "JoinDirection",
    "JoinRef",
    "TableContext",
    "build_join_index",
    "build_table_context",
    "compose_maximal_profile",
]
