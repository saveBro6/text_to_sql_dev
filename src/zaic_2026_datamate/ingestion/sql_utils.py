"""SQLite identifier quoting and lightweight SQL syntax helpers."""

from __future__ import annotations


def quote_ident(name: str) -> str:
    """Safely double-quote a SQLite identifier by escaping internal double quotes."""
    escaped = name.replace('"', '""')
    return f'"{escaped}"'


def max_sql_paren_depth(sql: str) -> int:
    """Return the maximum structural parenthesis nesting depth in a SQL string.

    Ignores parentheses inside single/double/backtick-quoted strings or identifiers,
    bracket-quoted identifiers, line comments (``--``), and block comments (``/* */``).
    """
    depth = 0
    max_depth = 0
    i = 0
    n = len(sql)

    while i < n:
        ch = sql[i]
        if ch in ("'", '"', "`"):
            quote = ch
            i += 1
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue
        if ch == "[":
            i += 1
            while i < n and sql[i] != "]":
                i += 1
            if i < n:
                i += 1
            continue
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2 if i + 1 < n else 1
            continue
        if ch == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif ch == ")" and depth > 0:
            depth -= 1
        i += 1

    return max_depth


__all__ = ["max_sql_paren_depth", "quote_ident"]
