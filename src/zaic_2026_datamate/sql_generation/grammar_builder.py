"""Static structural EBNF grammar for post-</think> typed SQL generation.

Enforces only the output envelope (TYPE + fenced SELECT/WITH SQL, or
TYPE: unanswerable + REASON) using a single constant EBNF string so vLLM's
XGrammar backend compiles it once on the first request and reuses the cached
compiled grammar across the entire run.
"""

from __future__ import annotations

ANSWER_SQL_TYPES: tuple[str, ...] = (
    "number",
    "percent",
    "string",
    "date",
    "boolean",
    "list",
    "table",
)

_ANSWER_TYPE_ALT: str = " | ".join(f'"{t}"' for t in ANSWER_SQL_TYPES)

TYPED_SQL_STRUCTURE_GRAMMAR: str = (
    'root ::= "TYPE: " ( answer_type "\\n```sql\\n" sql "\\n```" '
    '| "unanswerable\\nREASON: " reason_text )\n'
    f"answer_type ::= {_ANSWER_TYPE_ALT}\n"
    "reason_text ::= [^ \\t\\n\\r] [^\\n]*\n"
    'sql ::= ("SELECT" | "WITH" | "select" | "with") [ \\t\\n]+ sql_start sql_tail*\n'
    "sql_start ::= [^ \\t\\n\\r`]\n"
    "sql_tail ::= [^`]\n"
)


def build_typed_sql_grammar() -> str:
    """Return the fixed structural EBNF grammar for post-</think> typed SQL output."""
    return TYPED_SQL_STRUCTURE_GRAMMAR


__all__ = [
    "ANSWER_SQL_TYPES",
    "TYPED_SQL_STRUCTURE_GRAMMAR",
    "build_typed_sql_grammar",
]
