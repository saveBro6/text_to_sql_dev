"""SQLite identifier quoting utilities."""

from __future__ import annotations


def quote_ident(name: str) -> str:
    """Safely double-quote a SQLite identifier by escaping internal double quotes."""
    escaped = name.replace('"', '""')
    return f'"{escaped}"'
