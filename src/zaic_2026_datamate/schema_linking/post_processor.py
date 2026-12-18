"""Schema post-processing and canonical grounding module for Task-Aligned Schema Linking.

Cleans table aliases, strips trailing SQL syntax tokens, normalizes Vietnamese
diacritics and naming conventions, validates every field against database metadata,
rejects hallucinations, and renders grounded SQLite DDL with optional grounded
value annotations for downstream SQL generation.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Any

import sqlglot
from sqlglot import exp

from zaic_2026_datamate.constants import DEFAULT_SQL_MAX_PAREN_DEPTH
from zaic_2026_datamate.ingestion.sql_utils import max_sql_paren_depth, quote_ident
from zaic_2026_datamate.schema_linking.ast_parser import SQLASTExtractor
from zaic_2026_datamate.schema_linking.ddl_formatter import (
    extract_column_dict,
    format_schema_ddl,
    sanitize_sql_comment,
)

logger = logging.getLogger(__name__)

_NON_ALNUM_RE: re.Pattern[str] = re.compile(r"[^a-zA-Z0-9]")
_TRAILING_CLAUSE_SPLIT_RE: re.Pattern[str] = re.compile(
    r"\s+(?:LIKE|AS|AND|OR|WHERE|IN|BETWEEN|ORDER|GROUP|HAVING|LIMIT|\=|\>|\<|\!|\))",
    re.IGNORECASE,
)
_STRING_AND_COMMENT_MASK_RE: re.Pattern[str] = re.compile(
    r"'(?:''|\\.|[^'\\])*'|--[^\r\n]*|/\*[\s\S]*?\*/"
)
_IDENT_GROUP = r'(?:"((?:[^"]|"")+)"|`([^`]+)`|\[([^\]]+)\]|([\w\-]+))'
_TABLE_ALIAS_RE: re.Pattern[str] = re.compile(
    rf"\b(?:FROM|JOIN)\s+{_IDENT_GROUP}(?:\s+(?:AS\s+)?{_IDENT_GROUP})?",
    re.IGNORECASE,
)
_RESERVED_ALIAS_WORDS: frozenset[str] = frozenset({
    "AND",
    "AS",
    "CROSS",
    "ELSE",
    "END",
    "EXCEPT",
    "FROM",
    "FULL",
    "GROUP",
    "HAVING",
    "INNER",
    "INTERSECT",
    "JOIN",
    "LEFT",
    "LIMIT",
    "NATURAL",
    "OFFSET",
    "ON",
    "OR",
    "ORDER",
    "OUTER",
    "RIGHT",
    "SELECT",
    "SET",
    "THEN",
    "UNION",
    "USING",
    "VALUES",
    "WHEN",
    "WHERE",
    "WITH",
})


def _extract_ident_from_groups(groups: tuple[str | None, ...], offset: int) -> str:
    """Extract matched identifier text from a 4-branch _IDENT_GROUP capture tuple."""
    double_quoted = groups[offset]
    if double_quoted is not None:
        return double_quoted.replace('""', '"').strip()
    for idx in range(offset + 1, offset + 4):
        val = groups[idx]
        if val is not None:
            return val.strip()
    return ""


def _unquote_identifier(ident: str) -> str:
    """Strip surrounding SQLite identifier quotes (`\"`, `` ` ``, `[]`) and unescape `""`."""
    s = ident.strip()
    if len(s) >= 2:
        if s[0] == '"' and s[-1] == '"':
            return s[1:-1].replace('""', '"').strip()
        if s[0] == "`" and s[-1] == "`":
            return s[1:-1].strip()
        if s[0] == "[" and s[-1] == "]":
            return s[1:-1].strip()
    return s.strip(' "`[]')


def normalize_identifier(name: str) -> str:
    """Normalize an identifier by stripping Vietnamese diacritics, punctuation, and case.

    Maps Vietnamese `đ`/`Đ` to `d`/`D` before Unicode NFD decomposition so accented,
    spaced, and underscore-delimited variants resolve to the same canonical key.
    """
    s = name.replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return _NON_ALNUM_RE.sub("", s).lower()


def clean_candidate_field(field_str: str) -> tuple[str, str]:
    """Split a raw field candidate into `(table_or_alias, cleaned_column_name)`.

    Handles quoted table names containing spaces or dots, strips trailing SQL clause
    tokens from unquoted column candidates, and removes stray punctuation/brackets.
    """
    cleaned = field_str.strip()
    if not cleaned:
        return "", ""

    t_ref = ""
    c_ref = cleaned

    # Support quoted table prefixes such as `"Chi tiết.đơn hàng"."Mã SP"`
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
            t_ref = cleaned[:idx]
            c_ref = cleaned[idx + 1 :]
        elif "." in cleaned:
            t_ref, c_ref = cleaned.split(".", 1)
    elif "." in cleaned:
        t_ref, c_ref = cleaned.split(".", 1)

    t_clean = _unquote_identifier(t_ref) if t_ref else ""

    c_stripped = c_ref.strip()
    if c_stripped and c_stripped[0] in ('"', "`", "["):
        open_ch = c_stripped[0]
        close_ch = "]" if open_ch == "[" else open_ch
        idx = 1
        n = len(c_stripped)
        while idx < n:
            if c_stripped[idx] == close_ch:
                if open_ch == '"' and idx + 1 < n and c_stripped[idx + 1] == '"':
                    idx += 2
                    continue
                idx += 1
                break
            idx += 1
        c_clean = _unquote_identifier(c_stripped[:idx])
    else:
        c_clean = _TRAILING_CLAUSE_SPLIT_RE.split(c_stripped)[0]
        c_clean = c_clean.strip(' "`[](),;')

    return t_clean, c_clean


def _format_grounded_literal_line(entry: dict[str, Any]) -> str | None:
    """Format a single grounded literal metadata dict into a safe SQL comment line."""
    if not isinstance(entry, dict):
        return None

    col_key = (
        entry.get("column")
        or entry.get("col_key")
        or entry.get("table_column")
        or ""
    )
    if not col_key and entry.get("table") and entry.get("col"):
        col_key = f"{entry['table']}.{entry['col']}"

    matched_val = (
        entry.get("canonical_value")
        or entry.get("matched_value")
        or entry.get("db_value")
        or entry.get("raw_val")
        or entry.get("value")
    )
    query_lit = (
        entry.get("mention")
        or entry.get("query_literal")
        or entry.get("literal")
        or entry.get("raw_literal")
    )
    score = entry.get("score")

    clean_matched = sanitize_sql_comment(matched_val) if matched_val is not None else ""
    clean_query = sanitize_sql_comment(query_lit) if query_lit is not None else ""

    if not clean_matched and not clean_query:
        return None

    col_display = ""
    if isinstance(col_key, str) and col_key.strip():
        t_part, c_part = clean_candidate_field(col_key)
        if t_part and c_part:
            col_display = f"{quote_ident(t_part)}.{quote_ident(c_part)}"
        else:
            col_display = sanitize_sql_comment(col_key)

    meta_parts: list[str] = []
    if clean_query and clean_matched and clean_query != clean_matched:
        escaped_q = clean_query.replace("'", "''")
        meta_parts.append(f"from '{escaped_q}'")
    if score is not None:
        try:
            meta_parts.append(f"score={float(score):.2f}")
        except (TypeError, ValueError):
            pass

    val_to_show = clean_matched or clean_query
    escaped_val = val_to_show.replace("'", "''")
    suffix = f" ({', '.join(meta_parts)})" if meta_parts else ""

    if col_display:
        body = sanitize_sql_comment(f"{col_display}: '{escaped_val}'{suffix}")
    else:
        body = sanitize_sql_comment(f"'{escaped_val}'{suffix}")

    return f"-- {body}" if body else None


class SchemaPostProcessor:
    """Grounds harvested fields against database metadata and formats SQLite DDL context."""

    @staticmethod
    def build_table_columns_map(
        processed_metadata: dict[str, Any],
    ) -> dict[str, dict[str, str]]:
        """Build mapping `table_name -> {normalized_column: canonical_column}`."""
        col_dict = extract_column_dict(processed_metadata)
        table_cols: dict[str, dict[str, str]] = {}

        for col_key in col_dict:
            if "." not in col_key:
                continue
            tbl, col = col_key.split(".", 1)
            table_cols.setdefault(tbl, {})[normalize_identifier(col)] = col

        return table_cols

    @staticmethod
    def extract_table_aliases(sql_texts: list[str] | str) -> dict[str, str]:
        """Extract table alias mappings (`alias -> real_table_name`) from SQL statements.

        Parses with `sqlglot` (SQLite dialect) first to support quoted multi-word
        Vietnamese table names accurately, then augments with a quote-aware regex pass
        to recover aliases from partially malformed SQL completions.
        """
        if isinstance(sql_texts, str):
            sql_list = [sql_texts]
        else:
            sql_list = list(sql_texts)

        aliases: dict[str, str] = {}

        for raw_sql in sql_list:
            if not raw_sql or not isinstance(raw_sql, str):
                continue

            cleaned_sql = SQLASTExtractor.clean_sql(raw_sql) or raw_sql.strip()

            # Pass 1: sqlglot AST extraction
            paren_depth = max_sql_paren_depth(cleaned_sql)
            if paren_depth > DEFAULT_SQL_MAX_PAREN_DEPTH:
                logger.warning(
                    "Alias AST parse skipped due to nesting depth "
                    "(max_paren_depth=%d > %d): %s",
                    paren_depth,
                    DEFAULT_SQL_MAX_PAREN_DEPTH,
                    cleaned_sql[:500],
                )
            else:
                try:
                    trees = sqlglot.parse(cleaned_sql, read="sqlite")
                    for tree in trees:
                        if tree is None:
                            continue
                        cte_names = {
                            cte.alias_or_name
                            for cte in tree.find_all(exp.CTE)
                            if cte.alias_or_name
                        }
                        for table in tree.find_all(exp.Table):
                            t_name = table.name.strip() if table.name else ""
                            if not t_name or t_name in cte_names:
                                continue
                            aliases[t_name] = t_name
                            if table.alias:
                                clean_alias = table.alias.strip()
                                if (
                                    clean_alias
                                    and clean_alias.upper() not in _RESERVED_ALIAS_WORDS
                                ):
                                    aliases[clean_alias] = t_name
                except (
                    sqlglot.errors.SqlglotError,
                    RecursionError,
                    ValueError,
                    TypeError,
                    AttributeError,
                ) as exc:
                    if isinstance(exc, RecursionError):
                        logger.warning(
                            "Alias AST parse failed (%s, max_paren_depth=%d): %s",
                            type(exc).__name__,
                            paren_depth,
                            cleaned_sql[:500],
                        )

            # Pass 2: quote-aware regex augmentation on non-literal SQL segments
            masked_sql = _STRING_AND_COMMENT_MASK_RE.sub(" ", cleaned_sql)
            for match in _TABLE_ALIAS_RE.finditer(masked_sql):
                groups = match.groups()
                tbl = _extract_ident_from_groups(groups, 0)
                alias = _extract_ident_from_groups(groups, 4)
                if tbl and tbl.upper() not in _RESERVED_ALIAS_WORDS:
                    aliases.setdefault(tbl, tbl)
                    if alias and alias.upper() not in _RESERVED_ALIAS_WORDS:
                        aliases.setdefault(alias, tbl)

        return aliases

    @classmethod
    def resolve_field(
        cls,
        field_str: str,
        table_cols: dict[str, dict[str, str]],
        aliases: dict[str, str] | None = None,
        always_quote: bool = True,
    ) -> tuple[str, str] | None:
        """Resolve a candidate field to `(quoted_field, canonical_field)` or None if invalid.

        Args:
            field_str: Raw candidate field string (e.g. `'T1.Thanh tien) AS'`).
            table_cols: Mapping produced by `build_table_columns_map`.
            aliases: Optional table alias map from `extract_table_aliases`.
            always_quote: Whether to always double-quote column names in `quoted_field`.

        Returns:
            Tuple `(quoted_field, canonical_field)` if grounded in `table_cols`, else `None`.
        """
        if not field_str or not table_cols:
            return None

        alias_map = aliases or {}
        alias_map_lower = {k.lower(): v for k, v in alias_map.items()}
        t_clean, c_clean = clean_candidate_field(field_str)

        if not c_clean:
            return None

        real_tbl = (
            alias_map.get(t_clean)
            or alias_map_lower.get(t_clean.lower())
            or t_clean
        )

        # Fallback: match table name by normalized identifier when diacritics/spacing differ
        if real_tbl and real_tbl not in table_cols:
            norm_tbl = normalize_identifier(real_tbl)
            matched_tbls = [
                tbl for tbl in table_cols if normalize_identifier(tbl) == norm_tbl
            ]
            if len(matched_tbls) == 1:
                real_tbl = matched_tbls[0]

        if real_tbl not in table_cols:
            if len(table_cols) == 1:
                real_tbl = next(iter(table_cols.keys()))
            else:
                norm_cand = normalize_identifier(c_clean)
                matching_tables = [
                    tbl for tbl, cols in table_cols.items() if norm_cand in cols
                ]
                if len(matching_tables) == 1:
                    real_tbl = matching_tables[0]
                else:
                    return None

        norm_c = normalize_identifier(c_clean)
        if norm_c in table_cols[real_tbl]:
            canonical_col = table_cols[real_tbl][norm_c]
            if (
                always_quote
                or " " in canonical_col
                or any(ord(ch) > 127 for ch in canonical_col)
            ):
                quoted_col = quote_ident(canonical_col)
            else:
                quoted_col = canonical_col

            quoted_field = f"{real_tbl}.{quoted_col}"
            canonical_field = f"{real_tbl}.{canonical_col}"
            return quoted_field, canonical_field

        return None

    @classmethod
    def post_process_linked_schema(
        cls,
        raw_fields: set[str],
        processed_metadata: dict[str, Any],
        table_aliases: dict[str, str] | None = None,
        always_quote: bool = True,
    ) -> tuple[set[str], set[str]]:
        """Validate and canonicalize harvested candidate fields into grounded schema sets.

        Args:
            raw_fields: Set of raw candidate field strings.
            processed_metadata: Processed metadata dictionary.
            table_aliases: Optional table alias mapping.
            always_quote: Whether to wrap column names in SQL double quotes.

        Returns:
            Tuple of `(quoted_schema_set, canonical_schema_set)`.
        """
        table_cols = cls.build_table_columns_map(processed_metadata)
        quoted_schema: set[str] = set()
        canonical_schema: set[str] = set()

        for field_str in raw_fields:
            resolved = cls.resolve_field(
                field_str=field_str,
                table_cols=table_cols,
                aliases=table_aliases,
                always_quote=always_quote,
            )
            if resolved is not None:
                q_field, c_field = resolved
                quoted_schema.add(q_field)
                canonical_schema.add(c_field)

        return quoted_schema, canonical_schema

    @classmethod
    def format_for_sql_generation(
        cls,
        quoted_schema: set[str],
        processed_metadata: dict[str, Any],
        raw_profile: dict[str, Any] | None = None,
        grounded_literals: list[dict[str, Any]] | None = None,
    ) -> str:
        """Format a grounded schema set into valid SQLite DDL for downstream SQL generation.

        Args:
            quoted_schema: Set of `'table."column"'` or `'table.column'` strings.
            processed_metadata: Processed database metadata dictionary.
            raw_profile: Optional raw database profile for table stats and joins.
            grounded_literals: Optional list of grounded value dicts appended as a
                sanitized `-- Grounded Values:` SQL comment block.

        Returns:
            Valid SQLite DDL string parseable by `sqlglot.parse(..., read="sqlite")`.
        """
        canonical_cols: set[str] = set()
        for q_field in quoted_schema:
            if not isinstance(q_field, str) or not q_field.strip():
                continue
            tbl, col = clean_candidate_field(q_field)
            if tbl and col:
                canonical_cols.add(f"{tbl}.{col}")

        ddl = format_schema_ddl(
            canonical_cols,
            profile_type="maximal_profile",
            processed_metadata=processed_metadata,
            raw_profile=raw_profile,
            include_relationships=True,
        )

        if grounded_literals:
            grounded_lines: list[str] = []
            seen_lines: set[str] = set()
            for entry in grounded_literals:
                formatted = _format_grounded_literal_line(entry)
                if formatted and formatted not in seen_lines:
                    seen_lines.add(formatted)
                    grounded_lines.append(formatted)
            if grounded_lines:
                block = "\n".join(["-- Grounded Values:", *grounded_lines])
                ddl = f"{ddl}\n\n{block}" if ddl else block

        return ddl


__all__ = [
    "SchemaPostProcessor",
    "clean_candidate_field",
    "normalize_identifier",
]
