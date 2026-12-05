"""High-performance SQLite persistence with strict quoting and schema retention."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import polars as pl

from zaic_2026_datamate.ingestion.sql_utils import quote_ident
from zaic_2026_datamate.ingestion.view_builder import generate_unified_views


def polars_type_to_sqlite(dtype: pl.DataType) -> str:
    """Map Polars data type to SQLite column affinity."""
    if dtype.is_integer():
        return "INTEGER"
    if dtype.is_float():
        return "REAL"
    if dtype == pl.Boolean:
        return "INTEGER"
    return "TEXT"


def _normalize_df_for_sqlite(df: pl.DataFrame) -> pl.DataFrame:
    """Cast non-primitive Polars columns so sqlite3.executemany inserts cleanly."""
    exprs: list[pl.Expr] = []
    for col_name, dtype in zip(df.columns, df.dtypes, strict=True):
        if dtype.is_integer() or dtype.is_float() or dtype in (pl.String, pl.Binary, pl.Null):
            continue
        if dtype == pl.Boolean:
            exprs.append(pl.col(col_name).cast(pl.Int8))
        elif isinstance(dtype, (pl.List, pl.Array, pl.Struct)):
            exprs.append(pl.struct(pl.col(col_name)).struct.json_encode().alias(col_name))
        else:
            exprs.append(pl.col(col_name).cast(pl.String))

    if not exprs:
        return df
    return df.with_columns(exprs)


def write_tables_to_sqlite(
    tables: dict[str, pl.DataFrame],
    output_db_path: Path | str,
    create_views: bool = True,
) -> Path:
    """Write DataFrames to SQLite and create unified VIEWs for identical schemas."""
    output_path = Path(output_db_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        output_path.unlink()

    conn = sqlite3.connect(output_path)
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA synchronous = OFF;")
        cur.execute("PRAGMA journal_mode = MEMORY;")
        cur.execute("PRAGMA cache_size = 100000;")

        for tbl_name, df in tables.items():
            if df.is_empty() and len(df.columns) == 0:
                continue

            col_defs = [
                f"{quote_ident(c)} {polars_type_to_sqlite(dt)}"
                for c, dt in zip(df.columns, df.dtypes, strict=True)
            ]
            quoted_tbl = quote_ident(tbl_name)
            create_sql = f"CREATE TABLE {quoted_tbl} ({', '.join(col_defs)});"
            cur.execute(create_sql)

            if df.height > 0:
                normalized_df = _normalize_df_for_sqlite(df)
                placeholders = ", ".join(["?"] * len(normalized_df.columns))
                insert_sql = f"INSERT INTO {quoted_tbl} VALUES ({placeholders})"
                cur.executemany(insert_sql, normalized_df.iter_rows())

        if create_views:
            views = generate_unified_views(tables)
            for _, view_sql in views:
                cur.execute(view_sql)

        conn.commit()
    finally:
        conn.close()

    return output_path
