"""Hybrid 2-stage value literal indexer for Vietnamese SMB SQLite databases.

Combines O(1) exact normalized/compact lookup, SQLite FTS5 BM25 retrieval,
character-trigram inverted index recall, and multi-signal fuzzy reranking
(WRatio, token set ratio, Jaro-Winkler, Damerau-Levenshtein, trigram Jaccard,
prefix/initialism bonus, and numeric/short-variant conflict penalties).
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from rapidfuzz import fuzz
from rapidfuzz.distance import DamerauLevenshtein, JaroWinkler

from zaic_2026_datamate.constants import (
    DEFAULT_MAX_SAMPLE_VALUES,
    DEFAULT_VALUE_LOOKUP_THRESHOLD,
    DEFAULT_VALUE_MAX_CHARS,
    DEFAULT_VALUE_MAX_TRIGRAM_POSTINGS,
    DEFAULT_VALUE_STAGE1_LIMIT,
    VALUE_INDEX_SKIP_FORMATS,
    VALUE_INDEX_SKIP_SQLITE_TYPES,
)

_INDEX_FORMAT_VERSION: int = 1
_NON_ALNUM_RE: re.Pattern[str] = re.compile(r"[^a-z0-9]+")
_LETTER_DIGIT_RE: re.Pattern[str] = re.compile(r"([a-z])([0-9])")
_DIGIT_LETTER_RE: re.Pattern[str] = re.compile(r"([0-9])([a-z])")
_WHITESPACE_RE: re.Pattern[str] = re.compile(r"\s+")
_DIGITS_RE: re.Pattern[str] = re.compile(r"\d+")


def normalize_text(text: str) -> str:
    """Normalize Vietnamese/Latin text for matching and tokenization.

    Maps đ/Đ to d, strips combining marks via NFKD, applies casefold, replaces
    non-alphanumeric runs with spaces, splits letter-digit and digit-letter
    boundaries, and collapses whitespace.
    """
    cleaned = text.replace("đ", "d").replace("Đ", "d")
    decomposed = unicodedata.normalize("NFKD", cleaned)
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = ascii_text.casefold()
    spaced = _NON_ALNUM_RE.sub(" ", lowered)
    spaced = _LETTER_DIGIT_RE.sub(r"\1 \2", spaced)
    spaced = _DIGIT_LETTER_RE.sub(r"\1 \2", spaced)
    return _WHITESPACE_RE.sub(" ", spaced).strip()


def normalize_compact(norm_text: str) -> str:
    """Remove all spaces from a normalized text string."""
    return norm_text.replace(" ", "")


def extract_numbers(text: str) -> tuple[str, ...]:
    """Extract all contiguous digit sequences in order."""
    return tuple(_DIGITS_RE.findall(text))


def char_trigrams(text: str) -> frozenset[str]:
    """Return the padded 3-character shingle set for a string."""
    if not text:
        return frozenset()
    padded = f" {text} "
    if len(padded) < 3:
        return frozenset((padded,))
    return frozenset(padded[i : i + 3] for i in range(len(padded) - 2))


def char_trigram_jaccard(left: str, right: str) -> float:
    """Compute Jaccard similarity between character trigram sets."""
    left_set = char_trigrams(left)
    right_set = char_trigrams(right)
    if not left_set or not right_set:
        return 0.0
    union = len(left_set | right_set)
    return (len(left_set & right_set) / union) if union else 0.0


def token_prefix_bonus(
    query_tokens: tuple[str, ...],
    target_tokens: tuple[str, ...],
    query_compact: str,
    target_compact: str,
) -> float:
    """Compute additive bonus for compact prefixes, token prefixes, or initialisms."""
    if not query_tokens or not target_tokens:
        return 0.0
    if target_compact.startswith(query_compact) and len(query_compact) >= 3:
        ratio = len(query_compact) / max(len(target_compact), 1)
        return 4.0 + 4.0 * ratio
    if len(query_tokens) <= len(target_tokens) and all(
        t_tok.startswith(q_tok) for q_tok, t_tok in zip(query_tokens, target_tokens)
    ):
        return 5.0
    initials = "".join(tok[0] for tok in target_tokens if tok)
    if len(query_compact) >= 3 and initials.startswith(query_compact):
        return 4.0
    return 0.0


def hybrid_string_score(
    query_norm: str,
    query_compact: str,
    target_norm: str,
    target_compact: str,
) -> float:
    """Compute a domain-agnostic multi-signal similarity score in [0.0, 100.0].

    Returns 100.0 for exact normalized or compact matches; otherwise combines
    WRatio, token set ratio, Jaro-Winkler, Damerau-Levenshtein, character
    trigram Jaccard, prefix/initialism bonus, and conflict penalties for
    differing numeric identifiers or short single/two-char variant tokens,
    clamped to [0.0, 99.5].
    """
    if not query_norm or not target_norm:
        return 0.0
    if query_norm == target_norm or query_compact == target_compact:
        return 100.0

    q_tokens = tuple(query_norm.split())
    t_tokens = tuple(target_norm.split())
    if not q_tokens or not t_tokens:
        return 0.0
    sorted_q = " ".join(sorted(q_tokens))
    sorted_t = " ".join(sorted(t_tokens))

    wratio = float(fuzz.WRatio(query_norm, target_norm))
    token_set = float(fuzz.token_set_ratio(query_norm, target_norm))
    token_sort = float(fuzz.token_sort_ratio(query_norm, target_norm))
    jw = (
        max(
            JaroWinkler.normalized_similarity(query_norm, target_norm),
            JaroWinkler.normalized_similarity(query_compact, target_compact),
            JaroWinkler.normalized_similarity(sorted_q, sorted_t),
        )
        * 100.0
    )
    dl = (
        max(
            DamerauLevenshtein.normalized_similarity(query_norm, target_norm),
            DamerauLevenshtein.normalized_similarity(query_compact, target_compact),
            DamerauLevenshtein.normalized_similarity(sorted_q, sorted_t),
        )
        * 100.0
    )
    trigram = (
        max(
            char_trigram_jaccard(query_norm, target_norm),
            char_trigram_jaccard(query_compact, target_compact),
            char_trigram_jaccard(sorted_q, sorted_t),
        )
        * 100.0
    )

    if len(query_compact) > len(target_compact) and not any(
        q_tok.startswith(t_tokens[0][:3]) for q_tok in q_tokens if len(t_tokens[0]) >= 3
    ):
        wratio = min(wratio, token_sort)
        token_set = min(token_set, token_sort)

    score = 0.25 * wratio + 0.18 * token_set + 0.25 * jw + 0.22 * dl + 0.10 * trigram
    score += token_prefix_bonus(q_tokens, t_tokens, query_compact, target_compact)

    q_nums = extract_numbers(query_norm)
    t_nums = extract_numbers(target_norm)
    if q_nums and t_nums and q_nums != t_nums:
        score -= 12.0

    q_set = set(q_tokens)
    t_set = set(t_tokens)
    sym_diff = q_set ^ t_set
    if len(q_tokens) >= 2 and len(q_tokens) == len(t_tokens) and len(sym_diff) == 2:
        diff_q = q_set - t_set
        diff_t = t_set - q_set
        if all(len(tok) <= 2 for tok in diff_q | diff_t):
            score -= 8.0

    return max(0.0, min(99.5, score))


@dataclass(frozen=True)
class ValueMatch:
    """Structured value match returned by HybridValueIndexer queries."""

    col_key: str
    col_keys: tuple[str, ...]
    raw_val: str
    score: float


def _flatten_column_metadata(
    processed_metadata: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Flatten supported metadata structures into a col_key -> column_meta mapping."""
    if not isinstance(processed_metadata, dict) or not processed_metadata:
        return {}

    source: Any = processed_metadata
    if isinstance(source.get("metadata_profile"), dict):
        source = source["metadata_profile"]
    elif isinstance(source.get("raw_profile"), dict):
        source = source["raw_profile"]

    if not isinstance(source, dict):
        return {}

    tables = source.get("tables")
    if isinstance(tables, dict) and (
        not tables
        or any(
            isinstance(t_meta, dict) and isinstance(t_meta.get("columns"), dict)
            for t_meta in tables.values()
        )
    ):
        flattened: dict[str, dict[str, Any]] = {}
        for table_name, table_meta in tables.items():
            if not isinstance(table_meta, dict):
                continue
            columns = table_meta.get("columns")
            if not isinstance(columns, dict):
                continue
            for col_name, col_meta in columns.items():
                if isinstance(col_meta, dict):
                    flattened[f"{table_name}.{col_name}"] = col_meta
        return flattened

    return {
        col_key: col_meta
        for col_key, col_meta in source.items()
        if isinstance(col_key, str) and isinstance(col_meta, dict)
    }


def _should_skip_column(meta: dict[str, Any]) -> bool:
    """Return True when column metadata marks a non-text or JSON column."""
    data_format = meta.get("data_format")
    if isinstance(data_format, str) and data_format.upper() in VALUE_INDEX_SKIP_FORMATS:
        return True
    sqlite_type = str(meta.get("sqlite_type") or "").upper()
    if sqlite_type in VALUE_INDEX_SKIP_SQLITE_TYPES:
        return True
    return bool(meta.get("is_json", False))


class HybridValueIndexer:
    """Hybrid 2-stage value literal indexer backed by in-memory SQLite FTS5."""

    def __init__(
        self,
        max_sample_values: int = DEFAULT_MAX_SAMPLE_VALUES,
        stage1_limit: int = DEFAULT_VALUE_STAGE1_LIMIT,
        max_trigram_postings: int = DEFAULT_VALUE_MAX_TRIGRAM_POSTINGS,
        max_value_chars: int = DEFAULT_VALUE_MAX_CHARS,
    ) -> None:
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._create_fts_schema(conn)
        self._init_state(
            conn=conn,
            max_sample_values=max_sample_values,
            stage1_limit=stage1_limit,
            max_trigram_postings=max_trigram_postings,
            max_value_chars=max_value_chars,
        )

    def _init_state(
        self,
        conn: sqlite3.Connection,
        max_sample_values: int,
        stage1_limit: int,
        max_trigram_postings: int,
        max_value_chars: int,
    ) -> None:
        self.conn: sqlite3.Connection = conn
        self._closed: bool = False
        self.max_sample_values: int = max_sample_values
        self.stage1_limit: int = stage1_limit
        self.max_trigram_postings: int = max_trigram_postings
        self.max_value_chars: int = max_value_chars
        self.values: list[tuple[str, str, str, tuple[str, ...]]] = []
        self.raw_val_to_id: dict[str, int] = {}
        self.exact_norm: dict[str, list[int]] = defaultdict(list)
        self.exact_compact: dict[str, list[int]] = defaultdict(list)
        self.trigram_inv: dict[str, list[int]] = defaultdict(list)
        self.indexed_count: int = 0

    @staticmethod
    def _create_fts_schema(conn: sqlite3.Connection) -> None:
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS val_fts "
            "USING fts5(val_id UNINDEXED, norm_text, tokenize='unicode61')"
        )
        conn.commit()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("HybridValueIndexer connection is closed.")

    def _reset_index(self) -> None:
        self._ensure_open()
        self.conn.execute("DROP TABLE IF EXISTS val_fts")
        self._create_fts_schema(self.conn)
        self.values = []
        self.raw_val_to_id = {}
        self.exact_norm = defaultdict(list)
        self.exact_compact = defaultdict(list)
        self.trigram_inv = defaultdict(list)
        self.indexed_count = 0

    def close(self) -> None:
        """Close the underlying in-memory SQLite connection."""
        if not self._closed:
            self.conn.close()
            self._closed = True

    def __enter__(self) -> Self:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def build_index(self, processed_metadata: dict[str, Any]) -> int:
        """Build the value index from column metadata, replacing any prior entries.

        Supports flat ProcessedColumnMetadata dicts, wrapper dicts containing
        'metadata_profile' or 'raw_profile', and DatabaseProfile dicts with 'tables'.
        Returns the count of unique indexed values.
        """
        self._reset_index()
        flattened = _flatten_column_metadata(processed_metadata)

        val_to_cols: dict[str, dict[str, None]] = defaultdict(dict)
        for col_key, meta in flattened.items():
            if _should_skip_column(meta):
                continue
            raw_samples = meta.get("sample_values") or meta.get("raw_samples") or ()
            if not isinstance(raw_samples, (list, tuple)):
                continue
            for raw_val in raw_samples[: self.max_sample_values]:
                if raw_val is None:
                    continue
                val_str = str(raw_val).strip()
                if not val_str or len(val_str) < 2 or len(val_str) > self.max_value_chars:
                    continue
                val_to_cols[val_str][col_key] = None

        fts_rows: list[tuple[int, str]] = []
        for raw_val, col_key_map in val_to_cols.items():
            norm = normalize_text(raw_val)
            if not norm:
                continue
            compact = normalize_compact(norm)
            col_keys = tuple(col_key_map.keys())
            val_id = len(self.values)
            self.values.append((raw_val, norm, compact, col_keys))
            self.raw_val_to_id[raw_val] = val_id
            self.exact_norm[norm].append(val_id)
            self.exact_compact[compact].append(val_id)
            fts_rows.append((val_id, norm))
            for tg in char_trigrams(compact):
                self.trigram_inv[tg].append(val_id)

        if fts_rows:
            self.conn.executemany(
                "INSERT INTO val_fts (val_id, norm_text) VALUES (?, ?)",
                fts_rows,
            )
            self.conn.commit()

        self.indexed_count = len(self.values)
        return self.indexed_count

    def query_matches(
        self,
        literal_text: str,
        top_k: int = 5,
        stage1_limit: int | None = None,
    ) -> list[ValueMatch]:
        """Retrieve and rerank top matching indexed values for a literal query."""
        self._ensure_open()
        if top_k <= 0 or self.indexed_count == 0 or not literal_text:
            return []

        norm_q = normalize_text(literal_text)
        if not norm_q:
            return []
        compact_q = normalize_compact(norm_q)
        tokens = norm_q.split()
        limit = self.stage1_limit if stage1_limit is None else stage1_limit

        # Stage 0: O(1) exact normalized and compact lookup
        exact_ids: set[int] = set()
        for vid in self.exact_norm.get(norm_q, ()):
            exact_ids.add(vid)
        for vid in self.exact_compact.get(compact_q, ()):
            exact_ids.add(vid)

        # Stage 1a: SQLite FTS5 BM25 retrieval (AND first, OR fallback)
        bm25_ranks: dict[int, int] = {}
        candidate_ids: set[int] = set(exact_ids)
        if tokens and limit > 0:
            if len(tokens) == 1:
                exprs = [f'"{tokens[0]}"']
            else:
                exprs = [
                    " AND ".join(f'"{tok}"' for tok in tokens),
                    " OR ".join(f'"{tok}"' for tok in tokens),
                ]
            rank = 0
            for expr in exprs:
                for (vid,) in self.conn.execute(
                    "SELECT val_id FROM val_fts WHERE val_fts MATCH ? "
                    "ORDER BY bm25(val_fts) LIMIT ?",
                    (expr, limit),
                ):
                    if vid not in bm25_ranks:
                        bm25_ranks[vid] = rank
                        rank += 1
                    candidate_ids.add(vid)
                if len(bm25_ranks) >= limit:
                    break

        # Stage 1b: Character-trigram inverted index recall
        q_tgs = char_trigrams(compact_q)
        if q_tgs and limit > 0:
            tg_counts: dict[int, int] = defaultdict(int)
            for tg in q_tgs:
                postings = self.trigram_inv.get(tg)
                if postings and len(postings) <= self.max_trigram_postings:
                    for vid in postings:
                        tg_counts[vid] += 1
            if tg_counts:
                top_tg = sorted(tg_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
                for vid, _ in top_tg:
                    candidate_ids.add(vid)

        if not candidate_ids:
            return []

        # Stage 2: Precision rerank with BM25 tie-breaker normalized to [0.0, 1.0]
        matches: list[ValueMatch] = []
        for vid in candidate_ids:
            raw_val, target_norm, target_compact, col_keys = self.values[vid]
            if vid in exact_ids:
                raw_score = 100.0
            else:
                raw_score = hybrid_string_score(norm_q, compact_q, target_norm, target_compact)
                if vid in bm25_ranks:
                    raw_score = min(99.9, raw_score + 1.5 / (bm25_ranks[vid] + 1))
            matches.append(
                ValueMatch(
                    col_key=col_keys[0],
                    col_keys=col_keys,
                    raw_val=raw_val,
                    score=round(raw_score / 100.0, 4),
                )
            )

        matches.sort(key=lambda m: (-m.score, len(m.raw_val), m.raw_val.casefold()))
        return matches[:top_k]

    def query_literal_with_scores(
        self,
        literal_text: str,
        top_k: int = 5,
    ) -> list[tuple[str, str, float]]:
        """Return top-k (primary_col_key, raw_val, score) matches."""
        return [
            (match.col_key, match.raw_val, match.score)
            for match in self.query_matches(literal_text, top_k=top_k)
        ]

    def query_literal(self, literal_text: str, top_k: int = 5) -> list[tuple[str, str]]:
        """Return top-k (primary_col_key, raw_val) matches."""
        return [
            (match.col_key, match.raw_val)
            for match in self.query_matches(literal_text, top_k=top_k)
        ]

    def lookup_value(
        self,
        literal_text: str,
        threshold: float = DEFAULT_VALUE_LOOKUP_THRESHOLD,
        top_k: int = 10,
    ) -> set[str]:
        """Return all unique table.column keys across matches scoring at least threshold."""
        matched_cols: set[str] = set()
        for match in self.query_matches(literal_text, top_k=top_k):
            if match.score >= threshold:
                matched_cols.update(match.col_keys)
        return matched_cols

    def merge(self, other: HybridValueIndexer) -> int:
        """Merge another HybridValueIndexer into this one without duplicating FTS5 rows.

        Existing values receive any newly observed column keys; brand-new values
        are appended to all lookup structures and batch-inserted into FTS5.
        Returns the number of newly added unique values.
        """
        self._ensure_open()
        other._ensure_open()
        if other is self or not other.values:
            return 0

        fts_rows: list[tuple[int, str]] = []
        added_count = 0

        for raw_val, norm, compact, other_col_keys in other.values:
            existing_id = self.raw_val_to_id.get(raw_val)
            if existing_id is not None:
                cur_raw, cur_norm, cur_compact, cur_col_keys = self.values[existing_id]
                existing_set = set(cur_col_keys)
                new_cols = tuple(c for c in other_col_keys if c not in existing_set)
                if new_cols:
                    self.values[existing_id] = (
                        cur_raw,
                        cur_norm,
                        cur_compact,
                        cur_col_keys + new_cols,
                    )
                continue

            val_id = len(self.values)
            self.values.append((raw_val, norm, compact, tuple(other_col_keys)))
            self.raw_val_to_id[raw_val] = val_id
            self.exact_norm[norm].append(val_id)
            self.exact_compact[compact].append(val_id)
            fts_rows.append((val_id, norm))
            for tg in char_trigrams(compact):
                self.trigram_inv[tg].append(val_id)
            added_count += 1

        if fts_rows:
            self.conn.executemany(
                "INSERT INTO val_fts (val_id, norm_text) VALUES (?, ?)",
                fts_rows,
            )
            self.conn.commit()

        self.indexed_count = len(self.values)
        return added_count

    def save(self, path: str | Path) -> None:
        """Persist this indexer to a single self-contained SQLite file atomically."""
        self._ensure_open()
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        fd, tmp_name = tempfile.mkstemp(
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        disk_conn: sqlite3.Connection | None = None
        try:
            disk_conn = sqlite3.connect(tmp_path)
            self.conn.backup(disk_conn)
            disk_conn.execute("DROP TABLE IF EXISTS value_index_meta")
            disk_conn.execute("DROP TABLE IF EXISTS value_entries")
            disk_conn.execute(
                "CREATE TABLE value_index_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            disk_conn.execute(
                "CREATE TABLE value_entries ("
                "val_id INTEGER PRIMARY KEY, "
                "raw_val TEXT NOT NULL, "
                "norm_text TEXT NOT NULL, "
                "compact_text TEXT NOT NULL, "
                "col_keys_json TEXT NOT NULL)"
            )
            meta_rows = [
                ("format_version", str(_INDEX_FORMAT_VERSION)),
                ("max_sample_values", str(self.max_sample_values)),
                ("stage1_limit", str(self.stage1_limit)),
                ("max_trigram_postings", str(self.max_trigram_postings)),
                ("max_value_chars", str(self.max_value_chars)),
            ]
            disk_conn.executemany(
                "INSERT INTO value_index_meta (key, value) VALUES (?, ?)",
                meta_rows,
            )
            if self.values:
                entry_rows = [
                    (
                        val_id,
                        raw_val,
                        norm,
                        compact,
                        json.dumps(list(col_keys), ensure_ascii=False),
                    )
                    for val_id, (raw_val, norm, compact, col_keys) in enumerate(self.values)
                ]
                disk_conn.executemany(
                    "INSERT INTO value_entries "
                    "(val_id, raw_val, norm_text, compact_text, col_keys_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    entry_rows,
                )
            disk_conn.commit()
            disk_conn.close()
            disk_conn = None
            os.replace(tmp_path, target_path)
        except Exception:
            if disk_conn is not None:
                disk_conn.close()
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    @classmethod
    def load(cls, path: str | Path) -> HybridValueIndexer:
        """Load a previously saved HybridValueIndexer from a SQLite file."""
        source_path = Path(path)
        if not source_path.is_file():
            raise FileNotFoundError(f"Value index file not found: {source_path}")

        disk_conn = sqlite3.connect(source_path)
        mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
        try:
            try:
                disk_conn.backup(mem_conn)
            finally:
                disk_conn.close()

            has_fts = mem_conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='val_fts'"
            ).fetchone()
            if has_fts is None:
                raise ValueError(
                    f"Corrupted value index file missing val_fts table: {source_path}"
                )

            meta_map = dict(
                mem_conn.execute("SELECT key, value FROM value_index_meta").fetchall()
            )
            version = int(meta_map.get("format_version", str(_INDEX_FORMAT_VERSION)))
            if version != _INDEX_FORMAT_VERSION:
                raise ValueError(
                    f"Unsupported value index format_version={version}; "
                    f"expected {_INDEX_FORMAT_VERSION}."
                )

            rows = mem_conn.execute(
                "SELECT val_id, raw_val, norm_text, compact_text, col_keys_json "
                "FROM value_entries ORDER BY val_id ASC"
            ).fetchall()

            mem_conn.execute("DROP TABLE IF EXISTS value_index_meta")
            mem_conn.execute("DROP TABLE IF EXISTS value_entries")
            mem_conn.commit()

            indexer = cls.__new__(cls)
            indexer._init_state(
                conn=mem_conn,
                max_sample_values=int(
                    meta_map.get("max_sample_values", str(DEFAULT_MAX_SAMPLE_VALUES))
                ),
                stage1_limit=int(
                    meta_map.get("stage1_limit", str(DEFAULT_VALUE_STAGE1_LIMIT))
                ),
                max_trigram_postings=int(
                    meta_map.get(
                        "max_trigram_postings", str(DEFAULT_VALUE_MAX_TRIGRAM_POSTINGS)
                    )
                ),
                max_value_chars=int(
                    meta_map.get("max_value_chars", str(DEFAULT_VALUE_MAX_CHARS))
                ),
            )

            for expected_id, (val_id, raw_val, norm, compact, col_keys_json) in enumerate(rows):
                if val_id != expected_id:
                    raise ValueError(
                        f"Corrupted value_entries sequence in {source_path}: "
                        f"expected val_id={expected_id}, found {val_id}."
                    )
                col_keys = tuple(str(k) for k in json.loads(col_keys_json))
                indexer.values.append((raw_val, norm, compact, col_keys))
                indexer.raw_val_to_id[raw_val] = val_id
                indexer.exact_norm[norm].append(val_id)
                indexer.exact_compact[compact].append(val_id)
                for tg in char_trigrams(compact):
                    indexer.trigram_inv[tg].append(val_id)

            indexer.indexed_count = len(indexer.values)
            return indexer
        except Exception:
            mem_conn.close()
            raise


__all__ = [
    "HybridValueIndexer",
    "ValueMatch",
    "char_trigram_jaccard",
    "char_trigrams",
    "extract_numbers",
    "hybrid_string_score",
    "normalize_compact",
    "normalize_text",
    "token_prefix_bonus",
]
