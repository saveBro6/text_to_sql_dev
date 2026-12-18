"""SQLite DDL schema formatter with inline comments for Task-Aligned Schema Linking.

Renders selected schema columns as 100% valid, sqlglot-parseable SQLite
CREATE TABLE statements annotated with single-line inline comments, sample
value continuation lines, and deduplicated cross-table relationship blocks.
"""

from __future__ import annotations

import re
from typing import Any

from zaic_2026_datamate.constants import (
    DEFAULT_DDL_MAX_SAMPLE_CHARS,
    DEFAULT_DDL_MAX_SAMPLES,
    DEFAULT_MAXIMAL_DDL_MAX_CHARS,
    DEFAULT_MINIMAL_DDL_MAX_CHARS,
    DEFAULT_MINIMAL_DDL_TOP_VALUES,
    DEFAULT_SAMPLE_ROW_MAX_CELL_CHARS,
    DEFAULT_TABLE_SAMPLE_ROWS,
)
from zaic_2026_datamate.ingestion.sql_utils import quote_ident
from zaic_2026_datamate.schema_linking.column_signals import (
    _extract_distinct_count,
    _extract_ordered_raw_values,
    get_full_distinct_values,
    is_status_column,
)

_C0_CONTROL_RE: re.Pattern[str] = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_AND_BREAKS_RE: re.Pattern[str] = re.compile(r"[\r\n\u2028\u2029\s]+")
_SQL_SAMPLE_TAIL_RE: re.Pattern[str] = re.compile(
    r";\s*(?:tập giá trị đầy đủ|giá trị phổ biến)\s*:.*?(?=\.(?:\s|$)|$)",
    re.IGNORECASE,
)
_SQL_JOIN_SENTENCE_RE: re.Pattern[str] = re.compile(
    r'(?:^|\s)(?:Join:|Có thể nối với\b|Liên kết\b)[^.]*(?:\.(?:"[^"]*"|\w+)[^.]*)*(?:\.|$)',
    re.IGNORECASE,
)
_VALID_SQLITE_AFFINITIES: frozenset[str] = frozenset({
    "INTEGER",
    "REAL",
    "TEXT",
    "NUMERIC",
    "BLOB",
})
_VALID_DATA_FORMATS: frozenset[str] = frozenset({
    "INTEGER",
    "REAL",
    "ISO_DATE",
    "ISO_DATETIME",
    "EMPTY",
    "JSON_STRING",
    "PERCENT_STRING",
    "FREE_TEXT",
    "FIXED_CODE",
    "STRING",
})
_MINIMAL_TOP_VALUE_TYPES: frozenset[str] = frozenset({
    "STRING",
    "FIXED_CODE",
    "TEXT",
})


def sanitize_sql_comment(val: Any, max_len: int | None = None) -> str:
    """Sanitize a value for safe embedding inside a single-line SQL `--` comment.

    Strips C0 control characters, collapses all line breaks (including Unicode
    line/paragraph separators) and consecutive whitespace into a single space,
    defangs ChatML markers, and optionally truncates cleanly.
    """
    if val is None:
        return ""

    text = str(val)
    text = _C0_CONTROL_RE.sub("", text)
    text = _WHITESPACE_AND_BREAKS_RE.sub(" ", text).strip()
    text = text.replace("<|", "< |")

    if max_len is not None and len(text) > max_len:
        return f"{text[:max_len].rstrip()}..."
    return text


def extract_column_dict(
    processed_metadata: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Normalize processed metadata shapes into a flat `'table.col' -> meta` mapping.

    Supports:
      - Flat `{"table.col": {...}}`
      - Wrapped `{"metadata_profile": {"table.col": {...}}}`
      - Nested `{"tables": {"table": {"columns": {"col": {...}}}}}`
    """
    if not isinstance(processed_metadata, dict):
        return {}

    target = processed_metadata.get("metadata_profile", processed_metadata)
    if not isinstance(target, dict):
        return {}

    if isinstance(target.get("tables"), dict):
        flat: dict[str, dict[str, Any]] = {}
        for tbl_name, tbl_info in target["tables"].items():
            if not isinstance(tbl_info, dict):
                continue
            cols = tbl_info.get("columns", {})
            if not isinstance(cols, dict):
                continue
            for col_name, col_meta in cols.items():
                if isinstance(col_meta, dict):
                    flat[f"{tbl_name}.{col_name}"] = col_meta
        return flat

    return {
        key: value
        for key, value in target.items()
        if isinstance(key, str) and "." in key and isinstance(value, dict)
    }


def _unquote_ident(ident: str) -> str:
    """Remove surrounding SQL double quotes and unescape internal doubled quotes."""
    stripped = ident.strip()
    if len(stripped) >= 2 and stripped.startswith('"') and stripped.endswith('"'):
        return stripped[1:-1].replace('""', '"')
    return stripped


def _split_schema_col(col_key: str) -> tuple[str, str] | None:
    """Split a `'table.col'` or `'\"table\".\"col\"'` identifier into `(table, col)`."""
    text = col_key.strip()
    if not text:
        return None

    if text.startswith('"'):
        idx = 1
        n = len(text)
        while idx < n:
            if text[idx] == '"':
                if idx + 1 < n and text[idx + 1] == '"':
                    idx += 2
                    continue
                idx += 1
                break
            idx += 1
        if idx < n and text[idx] == ".":
            tbl = _unquote_ident(text[:idx])
            col = _unquote_ident(text[idx + 1 :])
            return (tbl, col) if tbl and col else None

    if "." not in text:
        return None
    raw_tbl, raw_col = text.split(".", 1)
    tbl = _unquote_ident(raw_tbl)
    col = _unquote_ident(raw_col)
    if not tbl or not col:
        return None
    return tbl, col


def _normalize_sqlite_type(raw_type: Any) -> str:
    """Normalize an arbitrary SQLite type declaration into a valid standard affinity."""
    if not raw_type or not isinstance(raw_type, str):
        return "TEXT"

    cleaned = raw_type.strip().upper()
    if not cleaned:
        return "TEXT"

    if cleaned in _VALID_SQLITE_AFFINITIES:
        return cleaned

    # Guard against malformed or injected type tokens containing non-type syntax
    if any(ch in cleaned for ch in (";", "--", "\n", "\r", "'", '"')):
        return "TEXT"

    if "INT" in cleaned:
        return "INTEGER"
    if any(tok in cleaned for tok in ("CHAR", "CLOB", "TEXT", "STR")):
        return "TEXT"
    if "BLOB" in cleaned:
        return "BLOB"
    if any(tok in cleaned for tok in ("REAL", "FLOA", "DOUB")):
        return "REAL"
    if any(tok in cleaned for tok in ("NUM", "DEC", "BOOL")):
        return "NUMERIC"
    return "TEXT"


def _resolve_minimal_col_type(
    col_meta: dict[str, Any],
    raw_col_meta: dict[str, Any],
) -> str:
    """Resolve DDL column type for minimal_profile using allowlisted DATA_FORMAT with SQLite fallback."""
    raw_fmt = col_meta.get("data_format") or raw_col_meta.get("data_format")
    if isinstance(raw_fmt, str):
        cleaned = raw_fmt.strip().upper()
        if cleaned in _VALID_DATA_FORMATS:
            return cleaned
    return _normalize_sqlite_type(
        col_meta.get("sqlite_type") or raw_col_meta.get("sqlite_type")
    )


def _resolve_bool_flag(
    col_meta: dict[str, Any],
    raw_col_meta: dict[str, Any],
    key: str,
) -> bool:
    """Resolve a boolean metadata flag from col_meta with explicit None fallback to raw_col_meta."""
    val = col_meta.get(key)
    if val is None:
        val = raw_col_meta.get(key)
    return bool(val)


def _format_quoted_values(
    raw_items: list[str],
    max_items: int,
    max_sample_chars: int,
) -> list[str]:
    """Sanitize, deduplicate, and SQL-single-quote a sequence of raw string values."""
    if max_items <= 0 or not raw_items:
        return []

    formatted: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        sanitized = sanitize_sql_comment(item, max_len=max_sample_chars)
        if not sanitized or sanitized in seen:
            continue
        seen.add(sanitized)
        escaped = sanitized.replace("'", "''")
        formatted.append(f"'{escaped}'")
        if len(formatted) >= max_items:
            break
    return formatted


def _extract_sample_values(
    col_meta: dict[str, Any],
    raw_col_meta: dict[str, Any],
    max_samples: int,
    max_sample_chars: int,
) -> list[str]:
    """Extract sanitized, single-quoted sample/enum values for a column."""
    if max_samples <= 0:
        return []
    raw_items = _extract_ordered_raw_values(col_meta, raw_col_meta)
    return _format_quoted_values(
        raw_items,
        max_items=max_samples,
        max_sample_chars=max_sample_chars,
    )


def _build_minimal_values_line(
    col_name: str,
    col_type: str,
    col_meta: dict[str, Any],
    raw_col_meta: dict[str, Any],
    top_n: int,
    max_sample_chars: int,
) -> str:
    """Build the optional value-hint comment line for a minimal_profile column.

    Status columns receive their complete DISTINCT value list when fully covered
    by profiled metadata. Other eligible non-unique, non-free-text STRING,
    FIXED_CODE, or TEXT columns receive either full values (when distinct_count
    is in [2, top_n]) or Top-N frequent values.
    """
    if is_status_column(col_name, col_meta, raw_col_meta):
        full_vals = get_full_distinct_values(col_meta, raw_col_meta)
        if full_vals:
            formatted = _format_quoted_values(
                full_vals,
                max_items=len(full_vals),
                max_sample_chars=max_sample_chars,
            )
            if formatted:
                line = f"  -- Values: {', '.join(formatted)}"
                if len(formatted) == len(full_vals):
                    dc = len(full_vals)
                    line = f"{line} (đủ {dc}/{dc})"
                return line

    if top_n <= 0 or col_type not in _MINIMAL_TOP_VALUE_TYPES:
        return ""
    if _resolve_bool_flag(col_meta, raw_col_meta, "is_unique"):
        return ""
    if _resolve_bool_flag(col_meta, raw_col_meta, "is_free_text"):
        return ""

    distinct_count = _extract_distinct_count(col_meta, raw_col_meta)
    if distinct_count is not None and distinct_count <= 1:
        return ""

    formatted = _extract_sample_values(
        col_meta=col_meta,
        raw_col_meta=raw_col_meta,
        max_samples=top_n,
        max_sample_chars=max_sample_chars,
    )
    if not formatted:
        return ""

    if (
        distinct_count is not None
        and 1 < distinct_count <= top_n
        and len(formatted) == distinct_count
    ):
        return f"  -- Values: {', '.join(formatted)} (đủ {distinct_count}/{distinct_count})"
    return f"  -- Top {top_n}: {', '.join(formatted)}"


def _strip_redundant_maximal_tails(
    desc: str,
    *,
    strip_joins: bool,
    strip_samples: bool,
) -> str:
    """Remove redundant join or sample tails already rendered on dedicated DDL lines."""
    text = desc
    if strip_joins:
        text = _SQL_JOIN_SENTENCE_RE.sub("", text)
    if strip_samples:
        text = _SQL_SAMPLE_TAIL_RE.sub("", text)
    text = re.sub(r"\s+([.,;:])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def _build_table_header(tbl: str, raw_tables: dict[str, Any]) -> str:
    """Build the CREATE TABLE header line with optional single-line metadata comment."""
    quoted_tbl = quote_ident(tbl)
    tbl_info = raw_tables.get(tbl)
    if not isinstance(tbl_info, dict):
        return f"CREATE TABLE {quoted_tbl} ("

    parts: list[str] = []
    row_count = tbl_info.get("row_count")
    if row_count is not None:
        try:
            parts.append(f"{int(row_count):,} rows")
        except (TypeError, ValueError):
            pass

    if tbl_info.get("is_unified_view"):
        source_tables = tbl_info.get("source_tables")
        if isinstance(source_tables, (list, tuple)) and source_tables:
            cleaned_sources = [
                sanitize_sql_comment(src)
                for src in source_tables
                if src is not None and str(src).strip()
            ]
            if cleaned_sources:
                parts.append(f"unified from: {', '.join(cleaned_sources)}")

    if not parts:
        return f"CREATE TABLE {quoted_tbl} ("

    header_comment = sanitize_sql_comment(" | ".join(parts))
    return f"CREATE TABLE {quoted_tbl} ( -- {header_comment}"


def _infer_date_cast(
    col1_key: str,
    col2_key: str,
    col_dict: dict[str, dict[str, Any]],
    raw_tables: dict[str, Any],
) -> bool:
    """Determine whether joining two columns requires casting ISO_DATETIME to ISO_DATE."""
    def _get_fmt(col_key: str) -> str:
        meta = col_dict.get(col_key)
        if isinstance(meta, dict) and meta.get("data_format"):
            return str(meta["data_format"])
        parsed = _split_schema_col(col_key)
        if parsed:
            t_name, c_name = parsed
            t_info = raw_tables.get(t_name)
            if isinstance(t_info, dict):
                c_info = t_info.get("columns", {}).get(c_name)
                if isinstance(c_info, dict) and c_info.get("data_format"):
                    return str(c_info["data_format"])
        return ""

    fmt1 = _get_fmt(col1_key)
    fmt2 = _get_fmt(col2_key)
    return (fmt1 == "ISO_DATETIME" and fmt2 == "ISO_DATE") or (
        fmt1 == "ISO_DATE" and fmt2 == "ISO_DATETIME"
    )


def _collect_relationships(
    rendered_tables: set[str],
    col_dict: dict[str, dict[str, Any]],
    raw_profile: dict[str, Any] | None,
) -> list[str]:
    """Collect and deduplicate cross-table join lines for rendered tables."""
    if len(rendered_tables) < 2:
        return []

    raw_tables = (
        raw_profile.get("tables", {})
        if isinstance(raw_profile, dict) and isinstance(raw_profile.get("tables"), dict)
        else {}
    )

    # Undirected pair -> (src_key, dst_key, direction, containment, requires_date_cast)
    edges: dict[frozenset[str], tuple[str, str, str, float, bool]] = {}

    def _register_edge(
        src_key: str,
        dst_key: str,
        direction: str,
        containment: float,
        requires_date_cast: bool,
    ) -> None:
        src_parsed = _split_schema_col(src_key)
        dst_parsed = _split_schema_col(dst_key)
        if src_parsed is None or dst_parsed is None:
            return
        src_tbl, src_col = src_parsed
        dst_tbl, dst_col = dst_parsed
        if src_tbl == dst_tbl:
            return
        if src_tbl not in rendered_tables or dst_tbl not in rendered_tables:
            return

        canon_src = f"{src_tbl}.{src_col}"
        canon_dst = f"{dst_tbl}.{dst_col}"
        norm_dir = direction if direction in ("fk_to_pk", "pk_to_fk", "peer") else "peer"

        # Canonicalize orientation so fk_to_pk always points from FK -> PK
        if norm_dir == "pk_to_fk":
            canon_src, canon_dst = canon_dst, canon_src
            norm_dir = "fk_to_pk"
        elif norm_dir == "peer" and canon_src > canon_dst:
            canon_src, canon_dst = canon_dst, canon_src

        pair_key = frozenset((canon_src, canon_dst))
        prev = edges.get(pair_key)
        if prev is None:
            edges[pair_key] = (
                canon_src,
                canon_dst,
                norm_dir,
                containment,
                requires_date_cast,
            )
            return

        prev_src, prev_dst, prev_dir, prev_cont, prev_cast = prev
        merged_cast = prev_cast or requires_date_cast
        if norm_dir == "fk_to_pk" and prev_dir != "fk_to_pk":
            edges[pair_key] = (
                canon_src,
                canon_dst,
                norm_dir,
                max(containment, prev_cont),
                merged_cast,
            )
        elif prev_dir == "fk_to_pk" and norm_dir != "fk_to_pk":
            edges[pair_key] = (
                prev_src,
                prev_dst,
                prev_dir,
                max(containment, prev_cont),
                merged_cast,
            )
        elif containment > prev_cont:
            edges[pair_key] = (
                canon_src,
                canon_dst,
                norm_dir,
                containment,
                merged_cast,
            )
        else:
            edges[pair_key] = (
                prev_src,
                prev_dst,
                prev_dir,
                prev_cont,
                merged_cast,
            )

    # Source 1: join_candidates attached to column metadata
    for col_key, col_meta in col_dict.items():
        if not isinstance(col_meta, dict):
            continue
        parsed = _split_schema_col(col_key)
        if parsed is None or parsed[0] not in rendered_tables:
            continue
        candidates = col_meta.get("join_candidates")
        if not isinstance(candidates, list):
            continue
        for cand in candidates:
            if not isinstance(cand, dict):
                continue
            target = cand.get("target")
            if not isinstance(target, str) or not target:
                continue
            try:
                containment = float(cand.get("containment", 0.0) or 0.0)
            except (TypeError, ValueError):
                containment = 0.0
            direction = str(cand.get("direction") or "peer")
            requires_date_cast = bool(cand.get("requires_date_cast", False))
            _register_edge(
                src_key=col_key,
                dst_key=target,
                direction=direction,
                containment=containment,
                requires_date_cast=requires_date_cast,
            )

    # Source 2: undocumented_joins from raw_profile
    if isinstance(raw_profile, dict):
        raw_joins = raw_profile.get("undocumented_joins")
        if isinstance(raw_joins, list):
            for join_entry in raw_joins:
                if not isinstance(join_entry, dict):
                    continue
                col1 = join_entry.get("col1")
                col2 = join_entry.get("col2")
                if not isinstance(col1, str) or not isinstance(col2, str):
                    continue
                try:
                    containment = float(
                        join_entry.get("containment")
                        if join_entry.get("containment") is not None
                        else (join_entry.get("resemblance") or 0.0)
                    )
                except (TypeError, ValueError):
                    containment = 0.0
                is_c1_unique = bool(join_entry.get("is_col1_unique", False))
                is_c2_unique = bool(join_entry.get("is_col2_unique", False))
                if not is_c1_unique and is_c2_unique:
                    direction = "fk_to_pk"
                elif is_c1_unique and not is_c2_unique:
                    direction = "pk_to_fk"
                else:
                    direction = "peer"
                requires_date_cast = _infer_date_cast(col1, col2, col_dict, raw_tables)
                _register_edge(
                    src_key=col1,
                    dst_key=col2,
                    direction=direction,
                    containment=containment,
                    requires_date_cast=requires_date_cast,
                )

    if not edges:
        return []

    sorted_edges = sorted(
        edges.values(),
        key=lambda e: (e[0], e[1]),
    )
    lines = ["-- Relationships:"]
    for src_key, dst_key, direction, containment, requires_date_cast in sorted_edges:
        src_parsed = _split_schema_col(src_key)
        dst_parsed = _split_schema_col(dst_key)
        if src_parsed is None or dst_parsed is None:
            continue
        src_ref = f"{quote_ident(src_parsed[0])}.{quote_ident(src_parsed[1])}"
        dst_ref = f"{quote_ident(dst_parsed[0])}.{quote_ident(dst_parsed[1])}"
        meta_parts = [direction, f"containment={containment:.2f}"]
        if requires_date_cast:
            meta_parts.append("date_cast")
        meta_str = sanitize_sql_comment(", ".join(meta_parts))
        lines.append(f"-- {src_ref} -> {dst_ref} ({meta_str})")
    return lines


def _format_table_sample_rows(
    tbl: str,
    rendered_cols: list[str],
    raw_tables: dict[str, Any],
    max_rows: int,
    max_cell_chars: int = DEFAULT_SAMPLE_ROW_MAX_CELL_CHARS,
) -> list[str]:
    """Render diverse sample rows for a table as valid single-line SQL comments.

    Projects every stored row strictly onto ``rendered_cols`` so subsetted DDLs stay
    compact and aligned with the rendered ``CREATE TABLE`` columns.
    """
    if max_rows <= 0 or not rendered_cols:
        return []
    tbl_info = raw_tables.get(tbl)
    if not isinstance(tbl_info, dict):
        return []
    raw_rows = tbl_info.get("sample_rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        return []

    formatted_data_lines: list[str] = []
    for row in raw_rows[:max_rows]:
        if not isinstance(row, dict):
            continue
        cells: list[str] = []
        for col in rendered_cols:
            val = row.get(col)
            if val is None:
                cells.append("NULL")
            else:
                cell = sanitize_sql_comment(val, max_len=max_cell_chars).replace("|", "/")
                cells.append(cell if cell else "''")
        formatted_data_lines.append(f"-- | {' | '.join(cells)} |")

    if not formatted_data_lines:
        return []

    header_cols = [
        sanitize_sql_comment(col).replace("|", "/")
        for col in rendered_cols
    ]
    return [
        f"-- Sample rows ({quote_ident(tbl)}):",
        f"-- | {' | '.join(header_cols)} |",
        *formatted_data_lines,
    ]


def format_schema_ddl(
    schema_cols: set[str] | list[str],
    profile_type: str,
    processed_metadata: dict[str, Any],
    raw_profile: dict[str, Any] | None = None,
    include_relationships: bool = True,
    max_desc_len: int | None = None,
    max_samples: int = DEFAULT_DDL_MAX_SAMPLES,
    max_sample_chars: int = DEFAULT_DDL_MAX_SAMPLE_CHARS,
    minimal_top_values: int = DEFAULT_MINIMAL_DDL_TOP_VALUES,
    include_sample_rows: bool = True,
    max_sample_rows: int = DEFAULT_TABLE_SAMPLE_ROWS,
) -> str:
    """Format selected schema columns into valid SQLite CREATE TABLE DDL with inline comments.

    Args:
        schema_cols: Collection of `'table.column'` keys to render.
        profile_type: Profile verbosity mode (`'minimal_profile'`, `'maximal_profile'`,
            or `'full_profile'`).
        processed_metadata: Processed column metadata dictionary (flat, wrapped, or nested).
        raw_profile: Optional raw database profile containing table row counts,
            unified view provenance, and undocumented join candidates.
        include_relationships: Whether to append a deduplicated `-- Relationships:` block.
        max_desc_len: Optional maximum inline comment length override.
        max_samples: Maximum sample values rendered per column in maximal/full modes.
        max_sample_chars: Maximum character length per sanitized sample literal.
        minimal_top_values: Maximum Top-N frequent values rendered for eligible
            columns in minimal_profile mode.

    Returns:
        Valid SQLite DDL string parseable by `sqlglot.parse(..., read="sqlite")`.
    """
    if not schema_cols:
        return ""

    col_dict = extract_column_dict(processed_metadata)
    raw_tables = (
        raw_profile.get("tables", {})
        if isinstance(raw_profile, dict) and isinstance(raw_profile.get("tables"), dict)
        else {}
    )

    grouped: dict[str, set[str]] = {}
    for entry in schema_cols:
        if not isinstance(entry, str):
            continue
        parsed = _split_schema_col(entry)
        if parsed is None:
            continue
        tbl, col = parsed
        grouped.setdefault(tbl, set()).add(col)

    if not grouped:
        return ""

    is_maximal = profile_type in ("maximal_profile", "full_profile")
    table_blocks: list[str] = []

    for tbl in sorted(grouped.keys()):
        cols = sorted(grouped[tbl])
        raw_tbl_cols = (
            raw_tables.get(tbl, {}).get("columns", {})
            if isinstance(raw_tables.get(tbl), dict)
            else {}
        )
        lines: list[str] = [_build_table_header(tbl, raw_tables)]

        for idx, col in enumerate(cols):
            is_last = idx == len(cols) - 1
            comma = "" if is_last else ","
            col_key = f"{tbl}.{col}"
            col_meta = col_dict.get(col_key, {})
            raw_col_meta = (
                raw_tbl_cols.get(col, {}) if isinstance(raw_tbl_cols, dict) else {}
            )

            values_line = ""
            if is_maximal:
                col_type = _normalize_sqlite_type(
                    col_meta.get("sqlite_type") or raw_col_meta.get("sqlite_type")
                )
                sample_values = _extract_sample_values(
                    col_meta=col_meta,
                    raw_col_meta=raw_col_meta,
                    max_samples=max_samples,
                    max_sample_chars=max_sample_chars,
                )
                raw_desc = (
                    col_meta.get("maximal_profile")
                    or col_meta.get("minimal_profile")
                    or ""
                )
                cleaned_desc = _strip_redundant_maximal_tails(
                    str(raw_desc),
                    strip_joins=include_relationships,
                    strip_samples=bool(sample_values),
                )
                limit = (
                    max_desc_len
                    if max_desc_len is not None
                    else DEFAULT_MAXIMAL_DDL_MAX_CHARS
                )
                comment = sanitize_sql_comment(cleaned_desc, max_len=limit)
                if sample_values:
                    distinct_val = _extract_distinct_count(col_meta, raw_col_meta)
                    values_line = f"  -- Values: {', '.join(sample_values)}"
                    if (
                        distinct_val is not None
                        and 1 < distinct_val <= max_samples
                        and len(sample_values) == distinct_val
                    ):
                        values_line = f"{values_line} (đủ {distinct_val}/{distinct_val})"
            elif profile_type == "minimal_profile":
                col_type = _resolve_minimal_col_type(col_meta, raw_col_meta)
                raw_desc = (
                    col_meta.get("minimal_profile")
                    or col_meta.get("maximal_profile")
                    or ""
                )
                limit = (
                    max_desc_len
                    if max_desc_len is not None
                    else DEFAULT_MINIMAL_DDL_MAX_CHARS
                )
                comment = sanitize_sql_comment(raw_desc, max_len=limit)
                values_line = _build_minimal_values_line(
                    col_name=col,
                    col_type=col_type,
                    col_meta=col_meta,
                    raw_col_meta=raw_col_meta,
                    top_n=minimal_top_values,
                    max_sample_chars=max_sample_chars,
                )
            else:
                col_type = _normalize_sqlite_type(
                    col_meta.get("sqlite_type") or raw_col_meta.get("sqlite_type")
                )
                raw_desc = (
                    col_meta.get("minimal_profile")
                    or col_meta.get("maximal_profile")
                    or ""
                )
                limit = (
                    max_desc_len
                    if max_desc_len is not None
                    else DEFAULT_MINIMAL_DDL_MAX_CHARS
                )
                comment = sanitize_sql_comment(raw_desc, max_len=limit)

            quoted_col = quote_ident(col)
            if comment:
                lines.append(f"  {quoted_col} {col_type}{comma} -- {comment}")
            else:
                lines.append(f"  {quoted_col} {col_type}{comma}")

            if values_line:
                lines.append(values_line)

        lines.append(");")
        if is_maximal and include_sample_rows:
            sample_row_lines = _format_table_sample_rows(
                tbl=tbl,
                rendered_cols=cols,
                raw_tables=raw_tables,
                max_rows=max_sample_rows,
            )
            lines.extend(sample_row_lines)
        table_blocks.append("\n".join(lines))

    output = "\n\n".join(table_blocks)

    if include_relationships:
        rel_lines = _collect_relationships(
            rendered_tables=set(grouped.keys()),
            col_dict=col_dict,
            raw_profile=raw_profile,
        )
        if rel_lines:
            output = f"{output}\n\n" + "\n".join(rel_lines)

    return output


__all__ = [
    "extract_column_dict",
    "format_schema_ddl",
    "sanitize_sql_comment",
]
