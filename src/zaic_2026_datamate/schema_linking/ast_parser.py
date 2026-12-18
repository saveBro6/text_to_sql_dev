"""SQL AST parser for extracting referenced schema fields and searchable literals.

Uses sqlglot (SQLite dialect) with safe quote-aware pre-processing for unquoted
Vietnamese and multi-word column names, plus a fault-tolerant regex fallback for
malformed LLM trial completions.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

from zaic_2026_datamate.constants import DEFAULT_SQL_MAX_PAREN_DEPTH
from zaic_2026_datamate.ingestion.sql_utils import max_sql_paren_depth, quote_ident

logger = logging.getLogger(__name__)

_CLOSED_THINK_RE: re.Pattern[str] = re.compile(
    r"<think>.*?</think>",
    re.IGNORECASE | re.DOTALL,
)
_UNCLOSED_THINK_RE: re.Pattern[str] = re.compile(
    r"<think>.*$",
    re.IGNORECASE | re.DOTALL,
)
_CODE_FENCE_RE: re.Pattern[str] = re.compile(
    r"```(?:sql|json)?\s*([\s\S]*?)\s*```",
    re.IGNORECASE,
)
_SQL_JSON_KEY_RE: re.Pattern[str] = re.compile(r'"sql"\s*:\s*')
_SELECT_OR_WITH_RE: re.Pattern[str] = re.compile(
    r"\b(SELECT|WITH)\b[\s\S]*",
    re.IGNORECASE,
)
_PURE_NUMBER_RE: re.Pattern[str] = re.compile(r"^-?\d+(?:[.,]\d+)?$")
_ISO_DATE_LIKE_RE: re.Pattern[str] = re.compile(
    r"^\d{4}-\d{2}(?:-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?)?$"
)
_ASCII_IDENT_RE: re.Pattern[str] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Single-pass tokenizer matching SQL strings, quoted identifiers, and comments
_SQL_PROTECTED_TOKEN_RE: re.Pattern[str] = re.compile(
    r"'(?:''|\\.|[^'\\])*'"
    r'|"(?:""|[^"])*"'
    r"|`[^`]*`"
    r"|\[[^\]]*\]"
    r"|--[^\r\n]*"
    r"|/\*[\s\S]*?\*/"
)

_IDENT_GROUP = r'(?:"((?:[^"]|"")+)"|`([^`]+)`|\[([^\]]+)\]|([\w\-]+))'
_FALLBACK_TABLE_ALIAS_RE: re.Pattern[str] = re.compile(
    rf"\b(?:FROM|JOIN)\s+{_IDENT_GROUP}(?:\s+(?:AS\s+)?{_IDENT_GROUP})?",
    re.IGNORECASE,
)
_FALLBACK_COL_DOT_RE: re.Pattern[str] = re.compile(
    rf"{_IDENT_GROUP}\."
    r'(?:"((?:[^"]|"")+)"|`([^`]+)`|\[([^\]]+)\]|([A-Za-z0-9_\u0080-\uffff]+(?:\s+[A-Za-z0-9_\u0080-\uffff]+)*))',
    re.IGNORECASE,
)
_FALLBACK_STR_LITERAL_RE: re.Pattern[str] = re.compile(
    r"'((?:''|\\.|[^'\\])*)'"
)
_TRAILING_CLAUSE_SPLIT_RE: re.Pattern[str] = re.compile(
    r"\s+(?:LIKE|AS|AND|OR|WHERE|IN|BETWEEN|ORDER|GROUP|HAVING|LIMIT|\=|\>|\<|\!|\))",
    re.IGNORECASE,
)

_SQL_RESERVED_WORDS: frozenset[str] = frozenset({
    "ALL",
    "AND",
    "AS",
    "ASC",
    "AVG",
    "BETWEEN",
    "BY",
    "CASE",
    "CAST",
    "COALESCE",
    "COUNT",
    "CROSS",
    "DATE",
    "DATETIME",
    "DELETE",
    "DESC",
    "DISTINCT",
    "ELSE",
    "END",
    "EXCEPT",
    "EXISTS",
    "FROM",
    "FULL",
    "GLOB",
    "GROUP",
    "HAVING",
    "IFNULL",
    "IN",
    "INNER",
    "INSERT",
    "INTERSECT",
    "INTO",
    "IS",
    "JOIN",
    "LEFT",
    "LIKE",
    "LIMIT",
    "LOWER",
    "MAX",
    "MIN",
    "NATURAL",
    "NOT",
    "NULL",
    "NULLIF",
    "OFFSET",
    "ON",
    "OR",
    "ORDER",
    "OUTER",
    "RIGHT",
    "ROUND",
    "SELECT",
    "SET",
    "STRFTIME",
    "SUBSTR",
    "SUM",
    "THEN",
    "TOTAL",
    "TRIM",
    "UNION",
    "UPDATE",
    "UPPER",
    "USING",
    "VALUES",
    "WHEN",
    "WHERE",
    "WITH",
})


@dataclass
class _ASTContext:
    """Resolved table aliases and real table set extracted from a parsed SQL AST."""

    table_aliases: dict[str, str]
    table_aliases_lower: dict[str, str]
    query_tables: set[str]
    cte_names: set[str]


def _unaccent_vietnamese(text: str) -> str:
    """Remove Vietnamese diacritics while mapping đ/Đ to d/D."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", replaced)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _extract_ident_from_groups(groups: tuple[str | None, ...], offset: int) -> str:
    """Return the matched identifier from a 4-alternative _IDENT_GROUP capture tuple."""
    double_quoted = groups[offset]
    if double_quoted is not None:
        return double_quoted.replace('""', '"').strip()
    for idx in range(offset + 1, offset + 4):
        val = groups[idx]
        if val is not None:
            return val.strip()
    return ""


def _extract_sql_from_json(text: str) -> str | None:
    """Extract the `'sql'` field from a JSON object or partial JSON string if present."""
    stripped = text.strip()

    # Unwrap ```json ... ``` fences if present before inspecting JSON
    if "```" in stripped:
        fence_match = _CODE_FENCE_RE.search(stripped)
        if fence_match:
            candidate = fence_match.group(1).strip()
            if candidate.startswith("{"):
                stripped = candidate

    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict) and isinstance(parsed.get("sql"), str):
                return parsed["sql"]
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    # Fallback: decode the JSON string immediately following `"sql":`
    key_match = _SQL_JSON_KEY_RE.search(stripped)
    if key_match:
        tail = stripped[key_match.end() :]
        if tail.startswith('"'):
            decoder = json.JSONDecoder()
            try:
                val, _ = decoder.raw_decode(tail)
                if isinstance(val, str):
                    return val
            except json.JSONDecodeError:
                # Truncated JSON string: unescape basic sequences safely
                inner = tail[1:]
                inner = inner.split('"}', 1)[0]
                return inner.replace('\\"', '"').replace("\\n", "\n").replace("\\t", "\t")

    return None


def _normalize_known_columns(
    known_columns: set[str] | dict[str, list[str]] | None,
) -> tuple[set[str], dict[str, set[str]]]:
    """Normalize known columns into `(known_cols_set, table_to_cols)`."""
    known_cols_set: set[str] = set()
    table_to_cols: dict[str, set[str]] = {}
    if not known_columns:
        return known_cols_set, table_to_cols

    if isinstance(known_columns, dict):
        for tbl, cols in known_columns.items():
            table_to_cols[tbl] = set(cols)
            for col in cols:
                known_cols_set.add(f"{tbl}.{col}")
    else:
        known_cols_set = set(known_columns)
        for item in known_cols_set:
            if "." in item:
                tbl, col = item.split(".", 1)
                table_to_cols.setdefault(tbl, set()).add(col)

    return known_cols_set, table_to_cols


def _prequote_known_columns(sql_text: str, known_cols_set: set[str]) -> str:
    """Safely double-quote unquoted Vietnamese/multi-word column names outside literals.

    Protects single-quoted string literals, already-quoted identifiers, and SQL
    comments, and matches longer column variants before shorter substrings in a
    single regex pass to prevent nested or partial-word corruption.
    """
    if not known_cols_set or not sql_text:
        return sql_text

    # Map variant -> canonical column name; exact column names take priority
    variant_map: dict[str, str] = {}
    exact_cols: set[str] = set()

    for col_key in sorted(known_cols_set):
        col_name = col_key.split(".", 1)[-1]
        if len(col_name) < 2:
            continue
        exact_cols.add(col_name)

        unaccented = _unaccent_vietnamese(col_name)
        slugified = unaccented.replace(" ", "_")
        needs_quoting = not _ASCII_IDENT_RE.fullmatch(col_name)

        candidates = {col_name}
        if needs_quoting:
            candidates.add(unaccented)
            candidates.add(slugified)

        for variant in candidates:
            if len(variant) < 2:
                continue
            if variant.upper() in _SQL_RESERVED_WORDS:
                continue
            # Leave plain single-word ASCII column names untouched unless mapping to a non-ASCII/spaced column
            if _ASCII_IDENT_RE.fullmatch(variant) and variant == col_name:
                continue
            if variant not in variant_map or variant == col_name:
                variant_map[variant] = col_name

    if not variant_map:
        return sql_text

    sorted_variants = sorted(
        variant_map.keys(),
        key=lambda v: (-len(v), v not in exact_cols, v),
    )

    pattern_parts: list[str] = []
    for variant in sorted_variants:
        escaped = re.escape(variant)
        prefix = r"(?<!\w)" if (variant[0].isalnum() or variant[0] == "_") else ""
        suffix = r"(?!\w)" if (variant[-1].isalnum() or variant[-1] == "_") else ""
        pattern_parts.append(f"{prefix}{escaped}{suffix}(?!\\s*\\()")

    combined_re = re.compile("|".join(pattern_parts))

    def _replace_segment(segment: str) -> str:
        if not segment:
            return segment
        return combined_re.sub(
            lambda m: quote_ident(variant_map[m.group(0)]),
            segment,
        )

    out_parts: list[str] = []
    last_end = 0
    for match in _SQL_PROTECTED_TOKEN_RE.finditer(sql_text):
        out_parts.append(_replace_segment(sql_text[last_end : match.start()]))
        out_parts.append(match.group(0))
        last_end = match.end()
    out_parts.append(_replace_segment(sql_text[last_end:]))

    return "".join(out_parts)


def _strip_protected_literals_and_comments(sql_text: str) -> str:
    """Replace string literals and comments with spaces while keeping identifiers."""
    def _mask(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith(("'", "--", "/*")):
            return " "
        return token

    return _SQL_PROTECTED_TOKEN_RE.sub(_mask, sql_text)


def _build_ast_context(tree: exp.Expression) -> _ASTContext:
    """Collect CTE names, real query tables, and table alias mappings from an AST."""
    cte_names: set[str] = set()
    for cte in tree.find_all(exp.CTE):
        cte_alias = cte.alias_or_name
        if cte_alias:
            cte_names.add(cte_alias)

    table_aliases: dict[str, str] = {}
    table_aliases_lower: dict[str, str] = {}
    query_tables: set[str] = set()

    for table in tree.find_all(exp.Table):
        t_name = table.name.strip() if table.name else ""
        if not t_name or t_name in cte_names:
            continue
        query_tables.add(t_name)
        table_aliases[t_name] = t_name
        table_aliases_lower[t_name.lower()] = t_name
        if table.alias:
            clean_alias = table.alias.strip()
            if clean_alias:
                table_aliases[clean_alias] = t_name
                table_aliases_lower[clean_alias.lower()] = t_name

    return _ASTContext(
        table_aliases=table_aliases,
        table_aliases_lower=table_aliases_lower,
        query_tables=query_tables,
        cte_names=cte_names,
    )


def _resolve_ast_column(
    col: exp.Column,
    ctx: _ASTContext,
    table_to_cols: dict[str, set[str]],
    known_cols_set: set[str],
    *,
    allow_unqualified_fallback: bool,
) -> str | None:
    """Resolve an `exp.Column` AST node to `'table.col'` (or bare `'col'` if allowed)."""
    c_name = col.name.strip() if col.name else ""
    if not c_name or c_name == "*":
        return None

    t_ref = col.table.strip() if col.table else None
    if t_ref:
        if t_ref in ctx.cte_names:
            # Resolve CTE-qualified column via real query tables if unique
            matches = [
                tbl
                for tbl in sorted(ctx.query_tables)
                if (tbl in table_to_cols and c_name in table_to_cols[tbl])
                or f"{tbl}.{c_name}" in known_cols_set
            ]
            if len(matches) == 1:
                return f"{matches[0]}.{c_name}"
            return None
        real_table = (
            ctx.table_aliases.get(t_ref)
            or ctx.table_aliases_lower.get(t_ref.lower())
            or t_ref
        )
        return f"{real_table}.{c_name}"

    matching_tables = [
        tbl
        for tbl in sorted(ctx.query_tables)
        if (tbl in table_to_cols and c_name in table_to_cols[tbl])
        or f"{tbl}.{c_name}" in known_cols_set
    ]
    if len(matching_tables) == 1:
        return f"{matching_tables[0]}.{c_name}"
    if matching_tables and allow_unqualified_fallback:
        return f"{matching_tables[0]}.{c_name}"

    if len(ctx.query_tables) == 1:
        single_tbl = next(iter(ctx.query_tables))
        return f"{single_tbl}.{c_name}"

    return c_name if allow_unqualified_fallback else None


def _extract_column_from_expr(node: exp.Expression | None) -> exp.Column | None:
    """Extract the referenced `exp.Column` from a column or single-column scalar expression."""
    if node is None:
        return None
    if isinstance(node, exp.Column):
        return node
    cols = list(node.find_all(exp.Column))
    if len(cols) == 1:
        return cols[0]
    return None


def _extract_string_literal(node: exp.Expression | None) -> str | None:
    """Return the string value when `node` is a string `exp.Literal`, else None."""
    if isinstance(node, exp.Literal) and node.is_string:
        val = str(node.this).strip()
        return val if val else None
    return None


class SQLASTExtractor:
    """Extracts column fields and searchable string literals from SQL queries."""

    @staticmethod
    def clean_sql(sql_text: str) -> str:
        """Strip thinking tags, JSON wrappers, markdown fences, comments, and preambles."""
        if not sql_text:
            return ""

        # Strip closed <think>...</think> blocks before attempting JSON extraction
        text = _CLOSED_THINK_RE.sub("", sql_text).strip()

        # Extract "sql" field when output uses structured JSON (e.g. sql_gen mode)
        extracted_json_sql = _extract_sql_from_json(text)
        if extracted_json_sql is not None:
            text = _CLOSED_THINK_RE.sub("", extracted_json_sql).strip()

        # Strip any trailing unclosed <think>... fragment
        text = _UNCLOSED_THINK_RE.sub("", text).strip()
        if not text:
            return ""

        # Strip markdown code fences like ```sql ... ```
        if "```" in text:
            fence_match = _CODE_FENCE_RE.search(text)
            if fence_match:
                text = fence_match.group(1).strip()
            else:
                text = re.sub(r"```(?:sql|json)?", "", text, flags=re.IGNORECASE).strip()

        # Drop full-line SQL comments
        lines = [
            line
            for line in text.splitlines()
            if not line.strip().startswith("--")
        ]
        cleaned = "\n".join(lines).strip()

        # Strip explanatory preamble before SELECT or WITH
        select_match = _SELECT_OR_WITH_RE.search(cleaned)
        if select_match:
            cleaned = select_match.group(0).strip()

        # Strip trailing semicolons
        cleaned = cleaned.rstrip("; \t\r\n")
        return cleaned

    @staticmethod
    def filter_searchable_literals(literals: set[str] | list[str]) -> set[str]:
        """Clean and filter raw SQL literals to retain only searchable value strings.

        Strips surrounding whitespace and SQL LIKE wildcards (`%`, `_`), and removes
        empty strings, single-character tokens, pure numbers, and ISO dates/datetimes.
        """
        filtered: set[str] = set()
        for raw in literals:
            if not isinstance(raw, str):
                continue
            val = raw.strip().strip("%_").strip()
            if not val or len(val) < 2:
                continue
            if _PURE_NUMBER_RE.fullmatch(val):
                continue
            if _ISO_DATE_LIKE_RE.fullmatch(val):
                continue
            filtered.add(val)
        return filtered

    def parse_fields_and_literals(
        self,
        sql_query: str,
        known_columns: set[str] | dict[str, list[str]] | None = None,
    ) -> tuple[set[str], set[str]]:
        """Parse a SQL query into referenced fields (`table.column`) and string literals.

        Args:
            sql_query: Raw or formatted SQL statement string.
            known_columns: Optional collection of `'table.column'` keys or
                `table -> [cols]` mapping used for quote-safe pre-processing and
                unqualified column resolution.

        Returns:
            Tuple of `(fields_q, lits_q)`.
        """
        cleaned = self.clean_sql(sql_query)
        if not cleaned:
            return set(), set()

        known_cols_set, table_to_cols = _normalize_known_columns(known_columns)
        quoted_sql = _prequote_known_columns(cleaned, known_cols_set)

        paren_depth = max_sql_paren_depth(quoted_sql)
        if paren_depth > DEFAULT_SQL_MAX_PAREN_DEPTH:
            logger.warning(
                "Schema linking AST parse skipped due to nesting depth "
                "(max_paren_depth=%d > %d): %s",
                paren_depth,
                DEFAULT_SQL_MAX_PAREN_DEPTH,
                cleaned[:500],
            )
            return self._parse_with_fallback(cleaned, table_to_cols, known_cols_set)

        try:
            return self._parse_with_sqlglot(quoted_sql, table_to_cols, known_cols_set)
        except (
            sqlglot.errors.SqlglotError,
            RecursionError,
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
        ) as exc:
            if isinstance(exc, RecursionError):
                logger.warning(
                    "Schema linking AST parse failed (%s, max_paren_depth=%d): %s",
                    type(exc).__name__,
                    paren_depth,
                    cleaned[:500],
                )
            return self._parse_with_fallback(cleaned, table_to_cols, known_cols_set)

    def extract_column_literal_pairs(
        self,
        sql_query: str,
        known_columns: set[str] | dict[str, list[str]] | None = None,
    ) -> list[tuple[str | None, str]]:
        """Extract `(resolved_table_col_or_None, cleaned_literal)` pairs from predicates.

        Inspects `EQ`, `NEQ`, `Like`, `ILike`, and `In` AST predicates, filtering each
        literal through `filter_searchable_literals`. Falls back gracefully to
        `[(None, lit) ...]` when AST parsing fails.
        """
        cleaned = self.clean_sql(sql_query)
        if not cleaned:
            return []

        known_cols_set, table_to_cols = _normalize_known_columns(known_columns)
        quoted_sql = _prequote_known_columns(cleaned, known_cols_set)

        paren_depth = max_sql_paren_depth(quoted_sql)
        if paren_depth > DEFAULT_SQL_MAX_PAREN_DEPTH:
            logger.warning(
                "Schema linking predicate AST parse skipped due to nesting depth "
                "(max_paren_depth=%d > %d): %s",
                paren_depth,
                DEFAULT_SQL_MAX_PAREN_DEPTH,
                cleaned[:500],
            )
            _, lits_q = self._parse_with_fallback(
                cleaned, table_to_cols, known_cols_set
            )
            return [(None, lit) for lit in sorted(self.filter_searchable_literals(lits_q))]

        try:
            tree = sqlglot.parse_one(quoted_sql, read="sqlite")
            if tree is None:
                return []

            ctx = _build_ast_context(tree)
            pairs: list[tuple[str | None, str]] = []
            seen: set[tuple[str | None, str]] = set()

            def _record(col_node: exp.Column | None, raw_lit: str | None) -> None:
                if raw_lit is None:
                    return
                cleaned_lits = self.filter_searchable_literals([raw_lit])
                if not cleaned_lits:
                    return
                lit_val = next(iter(cleaned_lits))
                resolved_col = (
                    _resolve_ast_column(
                        col_node,
                        ctx,
                        table_to_cols,
                        known_cols_set,
                        allow_unqualified_fallback=False,
                    )
                    if col_node is not None
                    else None
                )
                if resolved_col is not None and "." not in resolved_col:
                    resolved_col = None
                pair = (resolved_col, lit_val)
                if pair not in seen:
                    seen.add(pair)
                    pairs.append(pair)

            for pred in tree.find_all((exp.EQ, exp.NEQ, exp.Like, exp.ILike)):
                left_col = _extract_column_from_expr(pred.this)
                right_lit = _extract_string_literal(pred.expression)
                if right_lit is not None:
                    _record(left_col, right_lit)
                    continue

                right_col = _extract_column_from_expr(pred.expression)
                left_lit = _extract_string_literal(pred.this)
                if left_lit is not None:
                    _record(right_col, left_lit)

            for in_node in tree.find_all(exp.In):
                col_node = _extract_column_from_expr(in_node.this)
                for expr in in_node.expressions:
                    raw_lit = _extract_string_literal(expr)
                    if raw_lit is not None:
                        _record(col_node, raw_lit)

            return pairs
        except (
            sqlglot.errors.SqlglotError,
            RecursionError,
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
        ) as exc:
            if isinstance(exc, RecursionError):
                logger.warning(
                    "Schema linking predicate AST parse failed (%s, max_paren_depth=%d): %s",
                    type(exc).__name__,
                    paren_depth,
                    cleaned[:500],
                )
            _, lits_q = self._parse_with_fallback(
                cleaned, table_to_cols, known_cols_set
            )
            return [(None, lit) for lit in sorted(self.filter_searchable_literals(lits_q))]

    def _parse_with_sqlglot(
        self,
        sql_text: str,
        table_to_cols: dict[str, set[str]],
        known_cols_set: set[str],
    ) -> tuple[set[str], set[str]]:
        """Parse SQL using sqlglot SQLite dialect AST traversal."""
        tree = sqlglot.parse_one(sql_text, read="sqlite")
        if tree is None:
            return set(), set()

        ctx = _build_ast_context(tree)

        fields_q: set[str] = set()
        for col in tree.find_all(exp.Column):
            resolved = _resolve_ast_column(
                col,
                ctx,
                table_to_cols,
                known_cols_set,
                allow_unqualified_fallback=True,
            )
            if resolved:
                fields_q.add(resolved)

        # Also catch known columns appearing in non-literal SQL segments
        non_literal_sql = _strip_protected_literals_and_comments(sql_text)
        for col_key in known_cols_set:
            if "." not in col_key:
                continue
            tbl_name, col_name = col_key.split(".", 1)
            if not ctx.query_tables or tbl_name in ctx.query_tables:
                prefix = (
                    r"(?:(?<!\w)|(?<=[\"`\[]))"
                    if (col_name and (col_name[0].isalnum() or col_name[0] == "_"))
                    else ""
                )
                suffix = (
                    r"(?:(?!\w)|(?=[\"`\]]))"
                    if (col_name and (col_name[-1].isalnum() or col_name[-1] == "_"))
                    else ""
                )
                col_pattern = re.compile(
                    rf"{prefix}{re.escape(col_name)}{suffix}",
                    re.IGNORECASE,
                )
                if col_pattern.search(non_literal_sql):
                    fields_q.add(col_key)

        lits_q: set[str] = set()
        for lit in tree.find_all(exp.Literal):
            if lit.is_number:
                continue
            val = str(lit.this).strip()
            if val:
                lits_q.add(val)

        return fields_q, lits_q

    def _parse_with_fallback(
        self,
        sql_text: str,
        table_to_cols: dict[str, set[str]],
        known_cols_set: set[str] | None = None,
    ) -> tuple[set[str], set[str]]:
        """Fallback regex extractor when SQLite AST parsing fails on malformed SQL."""
        _ = table_to_cols
        fields_q: set[str] = set()
        lits_q: set[str] = set()

        non_literal_sql = _strip_protected_literals_and_comments(sql_text)

        # Extract table aliases including quoted Vietnamese/spaced table names
        aliases: dict[str, str] = {}
        aliases_lower: dict[str, str] = {}
        for match in _FALLBACK_TABLE_ALIAS_RE.finditer(non_literal_sql):
            groups = match.groups()
            tbl = _extract_ident_from_groups(groups, 0)
            alias = _extract_ident_from_groups(groups, 4)
            if tbl and tbl.upper() not in _SQL_RESERVED_WORDS:
                aliases[tbl] = tbl
                aliases_lower[tbl.lower()] = tbl
                if alias and alias.upper() not in _SQL_RESERVED_WORDS:
                    aliases[alias] = tbl
                    aliases_lower[alias.lower()] = tbl

        # Extract qualified column references: <table_or_alias>.<col>
        for match in _FALLBACK_COL_DOT_RE.finditer(non_literal_sql):
            groups = match.groups()
            t_ref = _extract_ident_from_groups(groups, 0)
            raw_c = _extract_ident_from_groups(groups, 4)
            if not raw_c:
                continue
            # Only strip trailing SQL clauses when column was matched unquoted
            if groups[7] is not None:
                c_name = _TRAILING_CLAUSE_SPLIT_RE.split(raw_c)[0].strip('"`[](),;')
            else:
                c_name = raw_c
            if not c_name:
                continue
            real_tbl = aliases.get(t_ref) or aliases_lower.get(t_ref.lower()) or t_ref
            fields_q.add(f"{real_tbl}.{c_name}")

        # Match known columns against non-literal SQL segments
        if known_cols_set:
            known_tables = set(aliases.values())
            for col_key in known_cols_set:
                if "." not in col_key:
                    continue
                tbl_name, col_name = col_key.split(".", 1)
                if not known_tables or tbl_name in known_tables:
                    col_pattern = re.compile(
                        rf'(?:(?<!\w)|(?<=["`\[])){re.escape(col_name)}(?:(?!\w)|(?=["`\]]))',
                        re.IGNORECASE,
                    )
                    if col_pattern.search(non_literal_sql):
                        fields_q.add(col_key)

        # Extract single-quoted string literals only (exclude bare numeric literals)
        for match in _FALLBACK_STR_LITERAL_RE.finditer(sql_text):
            lit = match.group(1).replace("''", "'").strip()
            if lit:
                lits_q.add(lit)

        return fields_q, lits_q


__all__ = ["SQLASTExtractor"]
