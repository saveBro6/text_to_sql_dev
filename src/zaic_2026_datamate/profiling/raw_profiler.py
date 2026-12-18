"""Raw database profiling and structural Containment + Jaccard join discovery.

Runs DatabaseCleaner in-place before profiling (configurable via clean_db=True), extracts
deterministic column statistics without LLM hints, and discovers FK-PK join relationships
using exact Polars set containment with MinHash fallback for very large cardinalities.
"""

from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

import polars as pl
from datasketch import MinHash

from zaic_2026_datamate.constants import (
    DATE_FORMATS,
    DEFAULT_CALENDAR_SAMPLE_ROWS,
    DEFAULT_CLEAN_MIN_PARSE_RATIO,
    DEFAULT_EXACT_JOIN_MAX_DISTINCT,
    DEFAULT_JOIN_CONTAINMENT_THRESHOLD,
    DEFAULT_JOIN_MIN_OVERLAP,
    DEFAULT_LOW_CARDINALITY_JOIN_LIMIT,
    DEFAULT_MAX_SAMPLE_VALUES,
    DEFAULT_NUM_PERM,
    DEFAULT_SAMPLE_ROW_CANDIDATE_POOL,
    DEFAULT_SAMPLE_ROW_MAX_CELL_CHARS,
    DEFAULT_TABLE_SAMPLE_ROWS,
    ISO_DATE_REGEX,
    ISO_DATETIME_REGEX,
    MONETARY_MULTIPLE_MODULO,
    MONETARY_MULTIPLE_RATIO_THRESHOLD,
    VIEW_FROM_REGEX,
)
from zaic_2026_datamate.ingestion.sql_utils import quote_ident
from zaic_2026_datamate.ingestion.sqlite_sink import polars_type_to_sqlite
from zaic_2026_datamate.profiling.db_cleaner import (
    ColumnCleanResult,
    DatabaseCleaner,
    DatabaseCleanReport,
    is_json_sample,
    is_percent_sample,
    stratified_unique_sample,
)


class ColumnProfile(TypedDict):
    """Detailed statistical and structural profile for an individual column."""

    sqlite_type: str
    null_count: int
    distinct_count: int
    is_unique: bool
    min_val: str | None
    max_val: str | None
    min_str_len: int | None
    max_str_len: int | None
    data_format: str
    is_json: bool
    is_fixed_length: bool
    is_free_text: bool
    top_10_samples: dict[str, int]
    sample_values: list[str]
    cleaned_from: str | None
    unparsed_count: int


class TableProfile(TypedDict):
    """Profile metrics for an individual database table or view."""

    row_count: int
    is_view: bool
    is_unified_view: bool
    source_tables: list[str]
    columns: dict[str, ColumnProfile]
    note: str | None
    sample_rows: list[dict[str, Any]]


class UndocumentedJoin(TypedDict):
    """Candidate FK-PK relationship discovered via Containment and Jaccard overlap."""

    col1: str
    col2: str
    containment: float
    jaccard: float
    resemblance: float
    overlap_count: int
    is_col1_unique: bool
    is_col2_unique: bool


class DatabaseProfile(TypedDict):
    """Aggregated profile for a full database containing tables, joins, and cleaning report."""

    tables: dict[str, TableProfile]
    undocumented_joins: list[UndocumentedJoin]
    cleaning_report: DatabaseCleanReport | None


@dataclass(frozen=True)
class _JoinColumnEntry:
    """Internal representation of a column eligible for cross-table join discovery."""

    col_key: str
    table_name: str
    col_name: str
    family: Literal["date", "value"]
    is_integer: bool
    distinct_count: int
    is_unique: bool
    unique_series: pl.Series | None
    minhash: MinHash | None


_SAMPLE_ROW_WHITESPACE_RE: re.Pattern[str] = re.compile(r"\s+")
_MAX_DIVERSITY_STR_COLS: int = 6
_MAX_DIVERSITY_NUM_COLS: int = 6
_MAX_DIVERSITY_PATTERNS: int = 8


def _sanitize_sample_cell(value: Any, max_chars: int) -> Any:
    """Convert a Polars cell value into a bounded, JSON-safe primitive."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return str(value)
    if isinstance(value, bytes):
        text = value.hex()
    else:
        text = _SAMPLE_ROW_WHITESPACE_RE.sub(" ", str(value)).strip()
    if max_chars > 0 and len(text) > max_chars:
        return f"{text[:max_chars].rstrip()}..."
    return text


def _discover_numeric_divergence_patterns(
    pool_df: pl.DataFrame,
    numeric_cols: list[str],
) -> list[list[bool]]:
    """Detect data-agnostic cross-column numeric divergence patterns in the candidate pool.

    Finds column pairs that are equal on some rows yet diverge on others (e.g., base vs
    converted quantities) and triples where ``c_prod == c_a * c_b`` holds on most rows
    yet diverges on a subset (e.g., discounted line totals), without any column-name hints.
    """
    if len(numeric_cols) < 2 or pool_df.height < 2:
        return []

    float_cols: dict[str, pl.Series] = {}
    for col in numeric_cols[:_MAX_DIVERSITY_NUM_COLS]:
        try:
            float_cols[col] = pool_df[col].cast(pl.Float64, strict=False)
        except pl.exceptions.PolarsError:
            continue

    cols = list(float_cols.keys())
    if len(cols) < 2:
        return []

    patterns: list[list[bool]] = []
    seen_masks: set[tuple[bool, ...]] = set()

    def _register_mask(mask_series: pl.Series) -> None:
        if len(patterns) >= _MAX_DIVERSITY_PATTERNS:
            return
        mask = [bool(v) for v in mask_series.fill_null(False).to_list()]
        key = tuple(mask)
        if key not in seen_masks and any(mask):
            seen_masks.add(key)
            patterns.append(mask)

    # 1. Pairwise equality/inequality divergence (e.g. raw quantity vs base-unit quantity)
    for idx_a in range(len(cols)):
        if len(patterns) >= _MAX_DIVERSITY_PATTERNS:
            break
        s_a = float_cols[cols[idx_a]]
        for idx_b in range(idx_a + 1, len(cols)):
            if len(patterns) >= _MAX_DIVERSITY_PATTERNS:
                break
            s_b = float_cols[cols[idx_b]]
            both_valid = s_a.is_not_null() & s_b.is_not_null()
            valid_count = int(both_valid.sum() or 0)
            if valid_count < 2:
                continue
            diff = (s_a - s_b).abs()
            eq_mask = both_valid & (diff <= 1e-9)
            neq_mask = both_valid & (diff > 1e-9)
            eq_cnt = int(eq_mask.sum() or 0)
            neq_cnt = int(neq_mask.sum() or 0)
            if eq_cnt > 0 and neq_cnt > 0:
                _register_mask(neq_mask)

    # 2. Multiplicative divergence (e.g. line total < unit_price * qty on discounted rows)
    if len(cols) >= 3 and len(patterns) < _MAX_DIVERSITY_PATTERNS:
        for idx_a in range(len(cols)):
            if len(patterns) >= _MAX_DIVERSITY_PATTERNS:
                break
            s_a = float_cols[cols[idx_a]]
            for idx_b in range(idx_a + 1, len(cols)):
                if len(patterns) >= _MAX_DIVERSITY_PATTERNS:
                    break
                s_b = float_cols[cols[idx_b]]
                prod = s_a * s_b
                for idx_c in range(len(cols)):
                    if idx_c == idx_a or idx_c == idx_b:
                        continue
                    if len(patterns) >= _MAX_DIVERSITY_PATTERNS:
                        break
                    s_c = float_cols[cols[idx_c]]
                    all_valid = (
                        s_a.is_not_null()
                        & s_b.is_not_null()
                        & s_c.is_not_null()
                        & (prod != 0.0)
                    )
                    valid_count = int(all_valid.sum() or 0)
                    if valid_count < 3:
                        continue
                    rel_tol = prod.abs() * 1e-6 + 1e-6
                    diff = (s_c - prod).abs()
                    eq_mask = all_valid & (diff <= rel_tol)
                    neq_mask = all_valid & (diff > rel_tol)
                    eq_cnt = int(eq_mask.sum() or 0)
                    neq_cnt = int(neq_mask.sum() or 0)
                    if eq_cnt / valid_count >= 0.50 and neq_cnt > 0:
                        _register_mask(neq_mask)

    return patterns


def _extract_diverse_sample_rows(
    df: pl.DataFrame,
    columns_meta: dict[str, ColumnProfile],
    *,
    max_rows: int = DEFAULT_TABLE_SAMPLE_ROWS,
    candidate_pool: int = DEFAULT_SAMPLE_ROW_CANDIDATE_POOL,
    max_cell_chars: int = DEFAULT_SAMPLE_ROW_MAX_CELL_CHARS,
) -> list[dict[str, Any]]:
    """Select deterministic, diverse representative rows from a table without column-name hints.

    Prioritizes complete rows that maximize coverage across low-cardinality categorical
    columns and cross-column numeric divergence patterns.
    """
    if df.height == 0 or max_rows <= 0 or not df.columns:
        return []

    pool_df = df.head(max(1, int(candidate_pool)))
    n_rows = pool_df.height
    target_k = min(int(max_rows), n_rows)

    low_card_str_cols = sorted(
        [
            col
            for col in pool_df.columns
            if col in columns_meta
            and columns_meta[col].get("data_format") in ("STRING", "FIXED_CODE")
            and 2 <= int(columns_meta[col].get("distinct_count", 0) or 0) <= 30
            and not bool(columns_meta[col].get("is_unique", False))
        ],
        key=lambda c: (
            int(columns_meta[c].get("distinct_count", 0) or 0),
            pool_df.columns.index(c),
        ),
    )[:_MAX_DIVERSITY_STR_COLS]

    numeric_cols = [
        col
        for col in pool_df.columns
        if col in columns_meta
        and columns_meta[col].get("data_format") in ("INTEGER", "REAL")
        and int(columns_meta[col].get("distinct_count", 0) or 0) >= 2
    ][:_MAX_DIVERSITY_NUM_COLS]

    div_patterns = _discover_numeric_divergence_patterns(pool_df, numeric_cols)

    non_null_counts: list[int] = [
        int(v)
        for v in pool_df.select(
            pl.sum_horizontal(
                [pl.col(c).is_not_null().cast(pl.Int32) for c in pool_df.columns]
            ).alias("_nn")
        )["_nn"].to_list()
    ]
    max_nn = max(non_null_counts) if non_null_counts else 0

    str_col_vals: dict[str, list[str | None]] = {
        col: [
            str(v) if v is not None else None
            for v in pool_df[col].cast(pl.String).to_list()
        ]
        for col in low_card_str_cols
    }

    selected_indices: list[int] = []
    selected_set: set[int] = set()
    seen_vals: dict[str, set[str]] = {col: set() for col in low_card_str_cols}
    covered_patterns: set[int] = set()

    # Row 0: earliest row with maximum non-null completeness
    first_idx = max(range(n_rows), key=lambda r: (non_null_counts[r], -r))
    selected_indices.append(first_idx)
    selected_set.add(first_idx)
    for col in low_card_str_cols:
        val = str_col_vals[col][first_idx]
        if val is not None:
            seen_vals[col].add(val)
    for p_idx, mask in enumerate(div_patterns):
        if mask[first_idx]:
            covered_patterns.add(p_idx)

    # Subsequent rows: greedy max novelty across divergence patterns and categorical values
    while len(selected_indices) < target_k:
        best_idx: int | None = None
        best_key: tuple[int, int, int] = (-1, -1, -n_rows - 1)
        best_novelty = 0

        for r in range(n_rows):
            if r in selected_set:
                continue
            new_div = sum(
                1
                for p_idx, mask in enumerate(div_patterns)
                if p_idx not in covered_patterns and mask[r]
            )
            new_str = sum(
                1
                for col in low_card_str_cols
                if (val := str_col_vals[col][r]) is not None
                and val not in seen_vals[col]
            )
            novelty = 3 * new_div + 2 * new_str
            complete_bonus = 1 if non_null_counts[r] == max_nn else 0
            cand_key = (novelty + complete_bonus, non_null_counts[r], -r)
            if cand_key > best_key:
                best_key = cand_key
                best_idx = r
                best_novelty = novelty

        if best_idx is None:
            break

        # When no categorical/divergence novelty remains, spread picks deterministically across pool
        if best_novelty == 0 and n_rows > target_k:
            step = max(1, n_rows // target_k)
            slot = len(selected_indices)
            spread_target = min(n_rows - 1, slot * step)
            for offset in range(n_rows):
                cand = (spread_target + offset) % n_rows
                if cand not in selected_set and non_null_counts[cand] == max_nn:
                    best_idx = cand
                    break

        selected_indices.append(best_idx)
        selected_set.add(best_idx)
        for col in low_card_str_cols:
            val = str_col_vals[col][best_idx]
            if val is not None:
                seen_vals[col].add(val)
        for p_idx, mask in enumerate(div_patterns):
            if mask[best_idx]:
                covered_patterns.add(p_idx)

    rows_dicts = pool_df[selected_indices].to_dicts()
    return [
        {
            col: _sanitize_sample_cell(row.get(col), max_cell_chars)
            for col in pool_df.columns
        }
        for row in rows_dicts
    ]


def _is_monetary_multiple_integer(non_null_int: pl.Series) -> bool:
    """Return True if >= 80% of non-zero unique integer values are multiples of 500."""
    uniq_int = non_null_int.unique()
    non_zero = uniq_int.filter(uniq_int != 0)
    if non_zero.len() == 0:
        return False
    ratio = float(((non_zero % MONETARY_MULTIPLE_MODULO) == 0).mean() or 0.0)
    return ratio >= MONETARY_MULTIPLE_RATIO_THRESHOLD


def _build_minhash_from_series(unique_str: pl.Series, num_perm: int) -> MinHash:
    """Build a MinHash sketch over all non-empty unique strings in a Polars Series."""
    mh = MinHash(num_perm=num_perm)
    for val in unique_str.to_list():
        if val:
            mh.update(val.encode("utf-8"))
    return mh


class RawDatabaseProfiler:
    """Extracts deterministic statistics and structural FK-PK joins from cleaned SQLite databases."""

    def __init__(
        self,
        db_path: str | Path,
        clean_db: bool = True,
        clean_min_parse_ratio: float = DEFAULT_CLEAN_MIN_PARSE_RATIO,
        num_perm: int = DEFAULT_NUM_PERM,
        include_views: bool = True,
        skip_partition_tables_if_view_exists: bool = True,
        cross_table_only: bool = True,
        join_containment_threshold: float = DEFAULT_JOIN_CONTAINMENT_THRESHOLD,
        join_min_overlap: int = DEFAULT_JOIN_MIN_OVERLAP,
        exact_join_max_distinct: int = DEFAULT_EXACT_JOIN_MAX_DISTINCT,
        max_sample_values: int = DEFAULT_MAX_SAMPLE_VALUES,
        skip_calendar_table: bool = False,
        calendar_path: str | Path | None = None,
        rulebook_path: str | Path | None = None,
    ) -> None:
        """Initialize the profiler with cleaning and join discovery configuration.

        Args:
            db_path: Path to the SQLite database file (typically in tmp/).
            clean_db: If True, cleans and normalizes base tables in-place before profiling.
            clean_min_parse_ratio: Minimum parse coverage gate passed to DatabaseCleaner.
            num_perm: Number of permutations for fallback MinHash sketches on very large columns.
            include_views: Whether to profile SQLite VIEWs.
            skip_partition_tables_if_view_exists: If True, skips partition tables covered by a
                unified VIEW.
            cross_table_only: If True, only detects joins across distinct tables.
            join_containment_threshold: Minimum asymmetric containment |A & B| / min(|A|, |B|).
            join_min_overlap: Minimum overlapping unique values to accept a join candidate.
            exact_join_max_distinct: Maximum distinct values for exact Polars intersection before
                falling back to MinHash.
            max_sample_values: Maximum deterministic sample values retained per column.
            skip_calendar_table: Whether to skip table 'calendar' if present in the database.
            calendar_path: Optional path to calendar.csv if not already ingested into SQLite.
            rulebook_path: Optional split rulebook.md path passed to DatabaseCleaner for
                canonical status label resolution.
        """
        self.db_path = Path(db_path) if db_path else Path("")
        self.clean_db = clean_db
        self.clean_min_parse_ratio = clean_min_parse_ratio
        self.num_perm = num_perm
        self.include_views = include_views
        self.skip_partition_tables_if_view_exists = skip_partition_tables_if_view_exists
        self.cross_table_only = cross_table_only
        self.join_containment_threshold = join_containment_threshold
        self.join_min_overlap = join_min_overlap
        self.exact_join_max_distinct = exact_join_max_distinct
        self.max_sample_values = max_sample_values
        self.skip_calendar_table = skip_calendar_table
        self.calendar_path = Path(calendar_path).resolve() if calendar_path else None
        self.rulebook_path = Path(rulebook_path).resolve() if rulebook_path else None

    def profile_database(self) -> DatabaseProfile:
        """Clean (optional) and profile all tables, views, and join candidates in the database."""
        if self.db_path and self.db_path.is_file():
            cleaning_report: DatabaseCleanReport | None = None
            if self.clean_db:
                cleaner = DatabaseCleaner(
                    db_path=self.db_path,
                    min_parse_ratio=self.clean_min_parse_ratio,
                    rulebook_path=self.rulebook_path,
                )
                cleaning_report = cleaner.clean()

            conn = sqlite3.connect(self.db_path)
            try:
                return self._profile_with_connection(conn, cleaning_report)
            finally:
                conn.close()

        if self.calendar_path and self.calendar_path.is_file():
            cal_table, _ = self._profile_calendar_csv_file(self.calendar_path)
            return {
                "tables": {"calendar": cal_table},
                "undocumented_joins": [],
                "cleaning_report": None,
            }

        raise FileNotFoundError(f"Database file not found: {self.db_path}")

    def _profile_with_connection(
        self,
        conn: sqlite3.Connection,
        cleaning_report: DatabaseCleanReport | None,
    ) -> DatabaseProfile:
        """Execute profiling against an active SQLite connection."""
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name, type, sql FROM sqlite_master "
            "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
            "ORDER BY type DESC, name ASC;"
        )
        entities = cursor.fetchall()

        table_name_set = {name for name, typ, _ in entities if typ == "table"}
        view_info: dict[str, list[str]] = {}

        for name, typ, sql in entities:
            if typ == "view" and sql:
                matches = VIEW_FROM_REGEX.findall(sql)
                sources: list[str] = []
                for m in matches:
                    raw_match = m[0].replace('""', '"') if m[0] else (m[1] or m[2] or m[3])
                    if raw_match and raw_match in table_name_set and raw_match not in sources:
                        sources.append(raw_match)
                view_info[name] = sources

        partition_tables_to_skip: set[str] = set()
        if self.skip_partition_tables_if_view_exists and self.include_views:
            for sources in view_info.values():
                if len(sources) >= 2:
                    partition_tables_to_skip.update(sources)

        targets_to_profile: list[tuple[str, str, bool, list[str]]] = []
        has_calendar_entity = False
        for name, typ, _ in entities:
            if typ == "view":
                if not self.include_views:
                    continue
                sources = view_info.get(name, [])
                is_unified = len(sources) >= 2
                targets_to_profile.append((name, typ, is_unified, sources))
            elif typ == "table":
                if self.skip_calendar_table and name.lower() == "calendar":
                    continue
                if name.lower() == "calendar":
                    has_calendar_entity = True
                if name in partition_tables_to_skip:
                    continue
                targets_to_profile.append((name, typ, False, []))

        db_profile: DatabaseProfile = {
            "tables": {},
            "undocumented_joins": [],
            "cleaning_report": cleaning_report,
        }
        join_entries: list[_JoinColumnEntry] = []

        for entity_name, entity_type, is_unified, sources in targets_to_profile:
            table_profile, table_join_entries = self._profile_single_entity(
                conn=conn,
                entity_name=entity_name,
                entity_type=entity_type,
                is_unified=is_unified,
                sources=sources,
                cleaning_report=cleaning_report,
            )
            db_profile["tables"][entity_name] = table_profile
            join_entries.extend(table_join_entries)

        if (
            not has_calendar_entity
            and not self.skip_calendar_table
            and self.calendar_path
            and self.calendar_path.is_file()
        ):
            cal_table_profile, cal_join_entries = self._profile_calendar_csv_file(
                self.calendar_path
            )
            db_profile["tables"]["calendar"] = cal_table_profile
            join_entries.extend(cal_join_entries)

        db_profile["undocumented_joins"] = self._detect_undocumented_joins(join_entries)
        return db_profile

    def _profile_calendar_csv_file(
        self, path: Path
    ) -> tuple[TableProfile, list[_JoinColumnEntry]]:
        """Profile split-level calendar.csv directly using Polars lazy evaluation."""
        df = pl.scan_csv(str(path)).collect()
        row_count = df.height

        table_profile: TableProfile = {
            "row_count": row_count,
            "is_view": False,
            "is_unified_view": False,
            "source_tables": [],
            "columns": {},
            "note": "Split-level shared Solar-Lunar calendar lookup table.",
            "sample_rows": [],
        }
        join_entries: list[_JoinColumnEntry] = []

        for col in df.columns:
            sql_type = polars_type_to_sqlite(df[col].dtype)
            col_prof, j_entry = self._profile_single_column(
                series_raw=df[col],
                col_name=col,
                entity_name="calendar",
                sqlite_type=sql_type,
                cleaned_from=None,
                unparsed_count=0,
            )
            table_profile["columns"][col] = col_prof
            if j_entry is not None:
                join_entries.append(j_entry)

        table_profile["sample_rows"] = _extract_diverse_sample_rows(
            df,
            table_profile["columns"],
            max_rows=DEFAULT_CALENDAR_SAMPLE_ROWS,
        )
        return table_profile, join_entries

    def _resolve_cleaning_provenance(
        self,
        entity_name: str,
        col_name: str,
        sources: list[str],
        cleaning_report: DatabaseCleanReport | None,
    ) -> tuple[str | None, int]:
        """Resolve (cleaned_from, unparsed_count) for a table or unified VIEW column."""
        if cleaning_report is None:
            return None, 0

        tables_rep = cleaning_report.get("tables", {})
        if entity_name in tables_rep:
            col_rep: ColumnCleanResult | None = tables_rep[entity_name]["columns"].get(col_name)
            if col_rep is not None:
                return col_rep["cleaned_from"], col_rep["unparsed_count"]
            return None, 0

        if not sources:
            return None, 0

        cleaned_tags: list[str] = []
        total_unparsed = 0
        for src in sources:
            src_tbl = tables_rep.get(src)
            if not src_tbl:
                continue
            col_rep = src_tbl["columns"].get(col_name)
            if col_rep is None:
                continue
            total_unparsed += col_rep["unparsed_count"]
            tag = col_rep["cleaned_from"]
            if tag and tag not in cleaned_tags:
                cleaned_tags.append(tag)

        if not cleaned_tags:
            return None, total_unparsed
        if len(cleaned_tags) == 1:
            return cleaned_tags[0], total_unparsed
        return ", ".join(cleaned_tags), total_unparsed

    def _profile_single_entity(
        self,
        conn: sqlite3.Connection,
        entity_name: str,
        entity_type: str,
        is_unified: bool,
        sources: list[str],
        cleaning_report: DatabaseCleanReport | None,
    ) -> tuple[TableProfile, list[_JoinColumnEntry]]:
        """Profile an individual table or view using Polars."""
        query = f"SELECT * FROM {quote_ident(entity_name)}"
        try:
            df = pl.read_database(query, conn, infer_schema_length=None)
        except (sqlite3.Error, pl.exceptions.PolarsError, TypeError, ValueError):
            cur = conn.cursor()
            cur.execute(query)
            col_names = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchall()
            df = pl.DataFrame(
                [[str(v) if v is not None else None for v in r] for r in rows],
                schema={c: pl.String for c in col_names},
                orient="row",
            )

        cur = conn.cursor()
        cur.execute(f"PRAGMA table_info({quote_ident(entity_name)});")
        declared_types = {row[1]: (row[2] or "").upper() for row in cur.fetchall()}

        row_count = df.height
        is_view = entity_type == "view"

        note = None
        if is_unified and sources:
            note = (
                f"Unified VIEW consolidating {len(sources)} partition tables: "
                f"{', '.join(sources[:5])}{'...' if len(sources) > 5 else ''}. "
                "Prioritize querying this consolidated view."
            )

        table_profile: TableProfile = {
            "row_count": row_count,
            "is_view": is_view,
            "is_unified_view": is_unified,
            "source_tables": sources,
            "columns": {},
            "note": note,
            "sample_rows": [],
        }
        join_entries: list[_JoinColumnEntry] = []

        for col in df.columns:
            sql_type = declared_types.get(col) or polars_type_to_sqlite(df[col].dtype)
            cleaned_from, unparsed_count = self._resolve_cleaning_provenance(
                entity_name=entity_name,
                col_name=col,
                sources=sources,
                cleaning_report=cleaning_report,
            )
            col_prof, j_entry = self._profile_single_column(
                series_raw=df[col],
                col_name=col,
                entity_name=entity_name,
                sqlite_type=sql_type,
                cleaned_from=cleaned_from,
                unparsed_count=unparsed_count,
            )
            table_profile["columns"][col] = col_prof
            if j_entry is not None:
                join_entries.append(j_entry)

        sample_limit = (
            DEFAULT_CALENDAR_SAMPLE_ROWS
            if entity_name.lower() == "calendar"
            else DEFAULT_TABLE_SAMPLE_ROWS
        )
        table_profile["sample_rows"] = _extract_diverse_sample_rows(
            df,
            table_profile["columns"],
            max_rows=sample_limit,
        )
        return table_profile, join_entries

    def _profile_single_column(
        self,
        series_raw: pl.Series,
        col_name: str,
        entity_name: str,
        sqlite_type: str,
        cleaned_from: str | None,
        unparsed_count: int,
    ) -> tuple[ColumnProfile, _JoinColumnEntry | None]:
        """Compute deterministic column metrics and optional join candidate entry."""
        null_count = int(series_raw.null_count())
        non_null_raw = series_raw.drop_nulls()
        non_null_len = non_null_raw.len()

        if non_null_len == 0:
            empty_profile: ColumnProfile = {
                "sqlite_type": sqlite_type,
                "null_count": null_count,
                "distinct_count": 0,
                "is_unique": False,
                "min_val": None,
                "max_val": None,
                "min_str_len": None,
                "max_str_len": None,
                "data_format": "EMPTY",
                "is_json": False,
                "is_fixed_length": False,
                "is_free_text": False,
                "top_10_samples": {},
                "sample_values": [],
                "cleaned_from": cleaned_from,
                "unparsed_count": unparsed_count,
            }
            return empty_profile, None

        series_str = non_null_raw.cast(pl.String)
        unique_str_ordered = series_str.unique(maintain_order=True)
        distinct_count = unique_str_ordered.len()
        is_unique = bool(distinct_count > 0 and distinct_count == non_null_len)

        char_lens = series_str.str.len_chars()
        min_str_len = int(char_lens.min()) if char_lens.len() > 0 else None
        max_str_len = int(char_lens.max()) if char_lens.len() > 0 else None
        is_fixed_length = bool(
            min_str_len is not None and min_str_len == max_str_len and min_str_len > 0
        )
        is_free_text = bool(max_str_len is not None and max_str_len > 255)

        # Deterministic top-10 frequency counts (secondary sort by value breaks ties cleanly)
        vc_df = (
            series_str.alias("_raw_val")
            .value_counts(name="_frequency")
            .sort(["_frequency", "_raw_val"], descending=[True, False])
            .head(10)
        )
        vc_keys = [str(k) for k in vc_df["_raw_val"].to_list()]
        vc_counts = [int(c) for c in vc_df["_frequency"].to_list()]
        top_10 = dict(zip(vc_keys, vc_counts, strict=True))

        # Deterministic representative sample_values: top frequent values first, then ordered uniques
        sample_values: list[str] = list(vc_keys)
        seen_samples = set(vc_keys)
        if len(sample_values) < self.max_sample_values:
            remaining_needed = self.max_sample_values - len(sample_values)
            for val in unique_str_ordered.head(self.max_sample_values).to_list():
                if val not in seen_samples:
                    sample_values.append(val)
                    seen_samples.add(val)
                    remaining_needed -= 1
                    if remaining_needed <= 0:
                        break
        sample_values = sample_values[: self.max_sample_values]

        data_format, is_json = self._classify_format(
            dtype=series_raw.dtype,
            unique_str=unique_str_ordered,
            is_fixed_length=is_fixed_length,
            is_free_text=is_free_text,
        )

        # Exact min/max directly on cleaned native types or sortable ISO strings
        if non_null_raw.dtype.is_numeric() or non_null_raw.dtype in (
            pl.Date,
            pl.Datetime,
            pl.Time,
            pl.Duration,
        ):
            min_val: str | None = str(non_null_raw.min())
            max_val: str | None = str(non_null_raw.max())
        else:
            min_val = str(series_str.min())
            max_val = str(series_str.max())

        col_profile: ColumnProfile = {
            "sqlite_type": sqlite_type,
            "null_count": null_count,
            "distinct_count": distinct_count,
            "is_unique": is_unique,
            "min_val": min_val,
            "max_val": max_val,
            "min_str_len": min_str_len,
            "max_str_len": max_str_len,
            "data_format": data_format,
            "is_json": is_json,
            "is_fixed_length": is_fixed_length,
            "is_free_text": is_free_text,
            "top_10_samples": top_10,
            "sample_values": sample_values,
            "cleaned_from": cleaned_from,
            "unparsed_count": unparsed_count,
        }

        join_entry = self._build_join_entry(
            entity_name=entity_name,
            col_name=col_name,
            non_null_raw=non_null_raw,
            unique_str=unique_str_ordered,
            data_format=data_format,
            distinct_count=distinct_count,
            is_unique=is_unique,
        )

        return col_profile, join_entry

    @staticmethod
    def _classify_format(
        dtype: pl.DataType,
        unique_str: pl.Series,
        is_fixed_length: bool,
        is_free_text: bool,
    ) -> tuple[str, bool]:
        """Classify column format on cleaned values using stratified sampling (zero LLM hints)."""
        if dtype.is_integer():
            return "INTEGER", False
        if dtype.is_float():
            return "REAL", False
        if dtype == pl.Datetime:
            return "ISO_DATETIME", False
        if dtype == pl.Date:
            return "ISO_DATE", False

        samples = stratified_unique_sample(unique_str)
        if not samples:
            return "EMPTY", False

        if is_json_sample(samples):
            return "JSON_STRING", True

        if is_percent_sample(samples):
            return "PERCENT_STRING", False

        iso_dt_hits = sum(1 for s in samples if ISO_DATETIME_REGEX.match(s))
        iso_d_hits = sum(1 for s in samples if ISO_DATE_REGEX.match(s))
        if (iso_dt_hits + iso_d_hits) / len(samples) >= 0.90:
            return ("ISO_DATETIME" if iso_dt_hits > 0 else "ISO_DATE"), False

        if is_free_text:
            return "FREE_TEXT", False

        if is_fixed_length and not any(" " in s for s in samples) and len(samples[0]) <= 32:
            return "FIXED_CODE", False

        return "STRING", False

    def _build_join_entry(
        self,
        entity_name: str,
        col_name: str,
        non_null_raw: pl.Series,
        unique_str: pl.Series,
        data_format: str,
        distinct_count: int,
        is_unique: bool,
    ) -> _JoinColumnEntry | None:
        """Build a join discovery entry if the column passes structural eligibility guards."""
        if distinct_count < self.join_min_overlap:
            return None

        if data_format in ("EMPTY", "REAL", "FREE_TEXT", "JSON_STRING", "PERCENT_STRING"):
            return None

        is_integer = data_format == "INTEGER"
        if is_integer and _is_monetary_multiple_integer(non_null_raw.cast(pl.Int64)):
            return None

        family: Literal["date", "value"] = (
            "date" if data_format in DATE_FORMATS else "value"
        )

        # Calendar table only joins to business tables via its ISO date key (not day/month/year ints)
        if entity_name.lower() == "calendar" and family != "date":
            return None

        # Normalize ISO_DATETIME values to YYYY-MM-DD so they match calendar.date seamlessly
        if data_format == "ISO_DATETIME":
            compare_series = unique_str.str.slice(0, 10).unique(maintain_order=True)
            compare_distinct = compare_series.len()
            if compare_distinct < self.join_min_overlap:
                return None
            compare_is_unique = bool(compare_distinct == non_null_raw.len())
        else:
            compare_series = unique_str
            compare_distinct = distinct_count
            compare_is_unique = is_unique

        if compare_distinct <= self.exact_join_max_distinct:
            return _JoinColumnEntry(
                col_key=f"{entity_name}.{col_name}",
                table_name=entity_name,
                col_name=col_name,
                family=family,
                is_integer=is_integer,
                distinct_count=compare_distinct,
                is_unique=compare_is_unique,
                unique_series=compare_series,
                minhash=None,
            )

        return _JoinColumnEntry(
            col_key=f"{entity_name}.{col_name}",
            table_name=entity_name,
            col_name=col_name,
            family=family,
            is_integer=is_integer,
            distinct_count=compare_distinct,
            is_unique=compare_is_unique,
            unique_series=None,
            minhash=_build_minhash_from_series(compare_series, self.num_perm),
        )

    def _detect_undocumented_joins(
        self,
        entries: list[_JoinColumnEntry],
    ) -> list[UndocumentedJoin]:
        """Detect FK-PK join relationships via structural guards and exact Containment + Jaccard."""
        joins: list[UndocumentedJoin] = []
        n = len(entries)

        for i in range(n):
            e1 = entries[i]
            for j in range(i + 1, n):
                e2 = entries[j]

                if self.cross_table_only and e1.table_name == e2.table_name:
                    continue

                if e1.family != e2.family:
                    continue

                # Suppress business-to-business date joins; retain calendar lookup joins
                if (
                    e1.family == "date"
                    and e1.table_name.lower() != "calendar"
                    and e2.table_name.lower() != "calendar"
                ):
                    continue

                d1, d2 = e1.distinct_count, e2.distinct_count
                min_d = min(d1, d2)

                # Reject trivial boolean/binary pairs
                if d1 <= 2 and d2 <= 2:
                    continue

                # Structural relational constraint (zero column-name token hardcoding):
                # - INTEGER candidates require at least one unique PK side
                # - TEXT/date candidates require at least one unique PK side OR high cardinality (> 10)
                if e1.is_integer or e2.is_integer:
                    if not (e1.is_unique or e2.is_unique):
                        continue
                elif not (e1.is_unique or e2.is_unique) and min_d <= DEFAULT_LOW_CARDINALITY_JOIN_LIMIT:
                    continue

                # Compute exact overlap via Polars Rust set membership, or MinHash fallback
                if e1.unique_series is not None and e2.unique_series is not None:
                    if d1 <= d2:
                        overlap = int(e1.unique_series.is_in(e2.unique_series.implode()).sum())
                    else:
                        overlap = int(e2.unique_series.is_in(e1.unique_series.implode()).sum())
                    union_size = d1 + d2 - overlap
                    containment = overlap / min_d if min_d > 0 else 0.0
                    jaccard = overlap / union_size if union_size > 0 else 0.0
                else:
                    mh1 = e1.minhash or _build_minhash_from_series(
                        e1.unique_series if e1.unique_series is not None else pl.Series([], dtype=pl.String),
                        self.num_perm,
                    )
                    mh2 = e2.minhash or _build_minhash_from_series(
                        e2.unique_series if e2.unique_series is not None else pl.Series([], dtype=pl.String),
                        self.num_perm,
                    )
                    jaccard = float(mh1.jaccard(mh2))
                    overlap = round(jaccard * (d1 + d2) / (1.0 + jaccard)) if jaccard > 0 else 0
                    containment = min(1.0, overlap / min_d) if min_d > 0 else 0.0

                if overlap < self.join_min_overlap or containment < self.join_containment_threshold:
                    continue

                # Canonical FK -> PK ordering: non-unique or smaller subset first
                if e1.is_unique and not e2.is_unique:
                    fk, pk = e2, e1
                elif (e2.is_unique and not e1.is_unique) or d1 <= d2:
                    fk, pk = e1, e2
                else:
                    fk, pk = e2, e1

                joins.append(
                    {
                        "col1": fk.col_key,
                        "col2": pk.col_key,
                        "containment": round(containment, 4),
                        "jaccard": round(jaccard, 4),
                        "resemblance": round(containment, 4),
                        "overlap_count": overlap,
                        "is_col1_unique": fk.is_unique,
                        "is_col2_unique": pk.is_unique,
                    }
                )

        joins.sort(
            key=lambda x: (x["containment"], x["jaccard"], x["overlap_count"]),
            reverse=True,
        )
        return joins

    @classmethod
    def profile_calendar(
        cls,
        calendar_path: str | Path,
        num_perm: int = DEFAULT_NUM_PERM,
        max_sample_values: int = DEFAULT_MAX_SAMPLE_VALUES,
    ) -> DatabaseProfile:
        """Profile split-level calendar.csv directly using Polars lazy evaluation."""
        return profile_calendar_csv(
            calendar_path=calendar_path,
            num_perm=num_perm,
            max_sample_values=max_sample_values,
        )


def profile_calendar_csv(
    calendar_path: str | Path,
    num_perm: int = DEFAULT_NUM_PERM,
    max_sample_values: int = DEFAULT_MAX_SAMPLE_VALUES,
) -> DatabaseProfile:
    """Profile split-level calendar.csv directly using Polars lazy evaluation."""
    path = Path(calendar_path)
    if not path.is_file():
        raise FileNotFoundError(f"Calendar file not found: {path}")

    profiler = RawDatabaseProfiler(
        db_path="",
        clean_db=False,
        num_perm=num_perm,
        max_sample_values=max_sample_values,
        calendar_path=path,
    )
    cal_table, _ = profiler._profile_calendar_csv_file(path)
    return {
        "tables": {"calendar": cal_table},
        "undocumented_joins": [],
        "cleaning_report": None,
    }
