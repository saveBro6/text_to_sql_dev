"""Runtime schema-aware EBNF grammar and JSON schema builders for vLLM structured outputs.

All grammars are generated dynamically from runtime schema metadata so query generation
and schema linking remain 100% data-agnostic without hardcoded dataset rules.
This module is intentionally self-contained with no internal package imports to avoid
circular dependencies between ``schema_linking`` and ``sql_generation``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

ANSWER_SQL_TYPES: tuple[str, ...] = (
    "number",
    "percent",
    "string",
    "date",
    "boolean",
    "list",
    "table",
)


def _unquote_identifier(token: str) -> str:
    """Strip one pair of SQL identifier quotes and unescape doubled double-quotes."""
    cleaned = token.strip()
    if len(cleaned) >= 2:
        if cleaned[0] == '"' and cleaned[-1] == '"':
            return cleaned[1:-1].replace('""', '"').strip()
        if cleaned[0] == "`" and cleaned[-1] == "`":
            return cleaned[1:-1].strip()
        if cleaned[0] == "[" and cleaned[-1] == "]":
            return cleaned[1:-1].strip()
    return cleaned


def _split_table_column(field_str: str) -> tuple[str, str]:
    """Split a canonical or quoted ``Table.Column`` string into ``(table, column)``."""
    cleaned = field_str.strip()
    if not cleaned:
        return "", ""

    if cleaned[0] in ('"', "`", "["):
        open_ch = cleaned[0]
        close_ch = "]" if open_ch == "[" else open_ch
        idx = 1
        n = len(cleaned)
        while idx < n:
            if cleaned[idx] == close_ch:
                if open_ch == '"' and idx + 1 < n and cleaned[idx + 1] == '"':
                    idx += 2
                    continue
                idx += 1
                break
            idx += 1
        if idx < n and cleaned[idx] == ".":
            return (
                _unquote_identifier(cleaned[:idx]),
                _unquote_identifier(cleaned[idx + 1 :]),
            )

    if "." in cleaned:
        tbl_raw, col_raw = cleaned.split(".", 1)
        return _unquote_identifier(tbl_raw), _unquote_identifier(col_raw)

    return "", _unquote_identifier(cleaned)


def _flatten_metadata_columns(
    metadata: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Normalize processed_metadata or raw_profile shapes into ``{'table.col': meta}``."""
    if not isinstance(metadata, dict):
        return {}

    target = metadata.get("metadata_profile", metadata)
    if not isinstance(target, dict):
        return {}

    tables = target.get("tables")
    if isinstance(tables, dict):
        flat: dict[str, dict[str, Any]] = {}
        for tbl_name, tbl_info in tables.items():
            if not isinstance(tbl_info, dict):
                continue
            cols = tbl_info.get("columns")
            if isinstance(cols, dict):
                for col_name, col_meta in cols.items():
                    if isinstance(col_meta, dict):
                        flat[f"{tbl_name}.{col_name}"] = col_meta
        return flat

    flat_direct: dict[str, dict[str, Any]] = {}
    for key, val in target.items():
        if not isinstance(val, dict):
            continue
        if "." in str(key):
            flat_direct[str(key)] = val
        elif isinstance(val.get("columns"), dict):
            for col_name, col_meta in val["columns"].items():
                if isinstance(col_meta, dict):
                    flat_direct[f"{key}.{col_name}"] = col_meta
    return flat_direct


def _escape_ebnf_literal(value: str) -> str:
    """Escape a string for inclusion inside an XGrammar EBNF double-quoted literal."""
    return (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


def _format_quoted_ident_rule(identifiers: Iterable[str]) -> str:
    """Format sorted unique identifiers into an EBNF alternation of SQL double-quoted literals."""
    unique_sorted = sorted(
        {str(ident).strip() for ident in identifiers if str(ident).strip()}
    )
    if not unique_sorted:
        return ""
    alternatives: list[str] = []
    for ident in unique_sorted:
        sql_escaped = ident.replace('"', '""')
        alternatives.append(f'"\\"{_escape_ebnf_literal(sql_escaped)}\\""')
    return " | ".join(alternatives)


def extract_schema_identifiers(
    schema_cols: Iterable[str],
    processed_metadata: dict[str, Any] | None = None,
    *,
    raw_profile: dict[str, Any] | None = None,
    include_remaining_columns: bool = False,
) -> list[str]:
    """Extract sorted unique table and column identifiers from canonical/quoted ``Table.Col`` entries.

    Args:
        schema_cols: Linked or variant schema entries (e.g. ``"Orders"."amount"`` or ``Orders.amount``).
        processed_metadata: Optional business metadata dict (flat, ``metadata_profile``-wrapped,
            or ``tables``-nested). Used when ``include_remaining_columns=True`` to also include
            Tier-2 remaining columns belonging to the linked tables.
        raw_profile: Optional raw profiler dict whose ``tables`` columns supplement Tier-2.
        include_remaining_columns: Whether to include non-empty remaining columns of linked
            tables from ``processed_metadata`` and ``raw_profile``.

    Returns:
        Deterministic sorted list of unique table and column identifier names.
    """
    identifiers: set[str] = set()
    linked_tables: set[str] = set()

    for entry in schema_cols:
        tbl_name, col_name = _split_table_column(str(entry))
        if tbl_name:
            identifiers.add(tbl_name)
            linked_tables.add(tbl_name)
        if col_name:
            identifiers.add(col_name)

    if include_remaining_columns and linked_tables:
        merged_cols = _flatten_metadata_columns(raw_profile)
        merged_cols.update(_flatten_metadata_columns(processed_metadata))
        for full_key, col_meta in merged_cols.items():
            tbl_name, col_name = _split_table_column(full_key)
            if tbl_name not in linked_tables or not col_name:
                continue
            if str(col_meta.get("data_format", "")).upper() == "EMPTY":
                continue
            identifiers.add(col_name)

    return sorted(identifiers)


def _build_sql_rules(
    identifiers: Iterable[str] | None = None,
    *,
    allow_quoted_alias: bool = False,
) -> str:
    """Build reusable EBNF rules for a non-empty SQLite SELECT/WITH query."""
    ident_alt = _format_quoted_ident_rule(identifiers) if identifiers is not None else ""
    if not ident_alt:
        return (
            'sql ::= ("SELECT" | "WITH" | "select" | "with") [ \\t\\n]+ sql_start sql_tail*\n'
            "sql_start ::= [^ \\t\\n\\r`]\n"
            "sql_tail ::= [^`]\n"
        )

    alias_branch = (
        ' | ("AS" | "as") [ \\t]+ "\\"" [^"\\n`]+ "\\""' if allow_quoted_alias else ""
    )
    return (
        'sql ::= ("SELECT" | "WITH" | "select" | "with") [ \\t\\n]+ sql_start sql_tail*\n'
        'sql_start ::= quoted_ident | sql_string | [^ \\t\\n\\r`\'"]\n'
        f'sql_tail ::= quoted_ident | sql_string{alias_branch} | [^`\'"]\n'
        'sql_string ::= "\'" ( "\'\'" | [^\'`] )* "\'"\n'
        f"quoted_ident ::= {ident_alt}\n"
    )


def build_typed_sql_grammar(
    identifiers: Iterable[str] | None = None,
    *,
    allow_quoted_alias: bool = False,
) -> str:
    """Build a post-``</think>`` EBNF grammar for typed SQL generation.

    Enforces either:
      - ``TYPE: <answer_type>\\n```sql\\n<SELECT/WITH sql>\\n``` ``
      - ``TYPE: unanswerable\\nREASON: <non-empty reason>``

    When ``identifiers`` is non-empty, every double-quoted SQL identifier is constrained
    to the runtime schema identifiers to prevent hallucinated table/column names.
    """
    type_alt = " | ".join(f'"{t}"' for t in ANSWER_SQL_TYPES)
    sql_rules = _build_sql_rules(identifiers, allow_quoted_alias=allow_quoted_alias)
    return (
        'root ::= "TYPE: " ( answer_type "\\n```sql\\n" sql "\\n```" '
        '| "unanswerable\\nREASON: " reason_text )\n'
        f"answer_type ::= {type_alt}\n"
        "reason_text ::= [^ \\t\\n\\r] [^\\n]*\n"
        f"{sql_rules}"
    )


def build_draft_sql_grammar(
    identifiers: Iterable[str] | None = None,
    *,
    allow_quoted_alias: bool = False,
) -> str:
    """Build an EBNF grammar for schema-linking draft SQL wrapped in a ``sql`` fence."""
    sql_rules = _build_sql_rules(identifiers, allow_quoted_alias=allow_quoted_alias)
    return f'root ::= "```sql\\n" sql "\\n```"\n{sql_rules}'


def build_column_selection_json_schema(
    canonical_columns: Iterable[str],
) -> dict[str, Any]:
    """Build a strict JSON Schema constraining column selection to runtime canonical columns."""
    sorted_cols = sorted(
        {str(col).strip() for col in canonical_columns if str(col).strip()}
    )
    items_schema: dict[str, Any] = {"type": "string"}
    if sorted_cols:
        items_schema["enum"] = sorted_cols
    return {
        "type": "object",
        "properties": {
            "columns": {
                "type": "array",
                "items": items_schema,
            }
        },
        "required": ["columns"],
        "additionalProperties": False,
    }


__all__ = [
    "ANSWER_SQL_TYPES",
    "build_column_selection_json_schema",
    "build_draft_sql_grammar",
    "build_typed_sql_grammar",
    "extract_schema_identifiers",
]
