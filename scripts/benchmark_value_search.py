"""Benchmark comparing BM25 (SQLite FTS5), LSH (VietnameseLSHIndexer), and Hybrid 2-Stage Value Search."""

from __future__ import annotations

import re
import sqlite3
import sys
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz
from rapidfuzz.distance import DamerauLevenshtein, JaroWinkler
from unidecode import unidecode

# Load exact VietnameseLSHIndexer directly without triggering profiling/__init__.py (faiss)
import importlib.util
import types

_pkg = types.ModuleType("zaic_2026_4")
sys.modules["zaic_2026_4"] = _pkg
_const_spec = importlib.util.spec_from_file_location(
    "zaic_2026_4.constants", "/home/hungmtp/ZAIC_2026_4/src/zaic_2026_4/constants.py"
)
assert _const_spec and _const_spec.loader
_const_mod = importlib.util.module_from_spec(_const_spec)
sys.modules["zaic_2026_4.constants"] = _const_mod
_const_spec.loader.exec_module(_const_mod)

_lsh_spec = importlib.util.spec_from_file_location(
    "lsh_indexer_exact", "/home/hungmtp/ZAIC_2026_4/src/zaic_2026_4/profiling/lsh_indexer.py"
)
assert _lsh_spec and _lsh_spec.loader
_lsh_mod = importlib.util.module_from_spec(_lsh_spec)
_lsh_spec.loader.exec_module(_lsh_mod)
VietnameseLSHIndexer = _lsh_mod.VietnameseLSHIndexer

DB_DIR = Path("/home/hungmtp/ZAIC_2026_DataMate/tmp")

# ---------------------------------------------------------------------------
# 20 verbatim entity mentions extracted from dataset/train_sub/questions.jsonl
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EvalCase:
    case_id: int
    business_id: str
    question_id: str
    query: str
    category: str
    expected_values: tuple[str, ...]  # Exact valid string values present in the DB


VERBATIM_CASES: tuple[EvalCase, ...] = (
    EvalCase(1, "biz_101", "q_15fd3e0d0363", "Thuoc la Vinataba", "unaccented_product", ("Thuốc lá Vinataba",)),
    EvalCase(2, "biz_101", "q_62a9a454f35b", "Coca Cola 330ml", "unit_and_dirty_space", ("Coca Cola 330ml", "Coca  Cola 330ml")),
    EvalCase(3, "biz_102", "q_0e8470f64962", "Bột ngọt Ajinomoto 400g", "accented_unit", ("Bột ngọt Ajinomoto 400g",)),
    EvalCase(4, "biz_103", "q_1ae34ce74d14", "nhang quảng trí", "partial_product", ("Nhang Quảng Trí bó",)),
    EvalCase(5, "biz_103", "q_226d3b203118", "Nếp cái hoa vàng", "accented_product", ("Nếp cái hoa vàng",)),
    EvalCase(6, "biz_104", "q_01a252a82858", "Cà phê muối (L)", "size_variant", ("Cà phê muối (L)",)),
    EvalCase(7, "biz_105", "q_03cf8b6c4b16", "nuoc ep dua hau (l)", "unaccented_size_variant", ("Nước ép dưa hấu (L)",)),
    EvalCase(8, "biz_106", "q_0d5667212f41", "tra sua o long (m)", "unaccented_size_case", ("Trà sữa ô long (M)", "TRÀ SỮA Ô LONG (M)")),
    EvalCase(9, "biz_106", "q_b710460c01da", "cao thu hanh", "unaccented_customer", ("Cao Thu Hạnh",)),
    EvalCase(10, "biz_107", "q_2e6869364adf", "sua tam lifebuoy 850g", "unaccented_brand_unit", ("Sữa tắm Lifebuoy 850g",)),
    EvalCase(11, "biz_108", "q_058e9b27fb45", "mi hao hao tom chua cay", "unaccented_long", ("Mì Hảo Hảo tôm chua cay",)),
    EvalCase(12, "biz_108", "q_14ea21a5b6a1", "Zalo OA", "underscore_channel", ("zalo_oa",)),
    EvalCase(13, "biz_108", "q_16a0a8ef25c5", "NV001", "short_code", ("NV001",)),
    EvalCase(14, "biz_108", "q_13fc08e94004", "thuc pham", "unaccented_category", ("thực phẩm",)),
    EvalCase(15, "biz_111", "q_0279f675859e", "than thiet", "unaccented_segment", ("thân thiết",)),
    EvalCase(16, "biz_115", "q_02f8f6235ddb", "thep cuon phi 6 hoa phat", "numeric_conflict", ("Thép cuộn phi 6 Hòa Phát",)),
    EvalCase(17, "biz_116", "q_0cad040011d1", "Tôn lạnh Hoa Sen 0.4mm", "decimal_unit", ("Tôn lạnh Hoa Sen 0.4mm",)),
    EvalCase(18, "biz_120", "q_2b2a3485b81b", "berocca performance vien sui tuyp 10 vien", "very_long_uppercase", ("BEROCCA PERFORMANCE VIÊN SỦI TUÝP 10 VIÊN", "Berocca Performance viên sủi tuýp 10 viên")),
    EvalCase(19, "biz_123", "q_11d72b8e4f6a", "Vương Hạnh Chi", "accented_customer", ("Vương Hạnh Chi",)),
    EvalCase(20, "biz_124", "q_0f6233b739e9", "natri clorid", "short_active_ingredient", ("Natri clorid",)),
)

# Secondary stress-test: realistic typos, concatenated units, abbreviations derived from the same businesses
NOISY_CASES: tuple[EvalCase, ...] = (
    EvalCase(101, "biz_101", "stress_typo_1", "Thuoc la Vinatba", "typo_missing_char", ("Thuốc lá Vinataba",)),
    EvalCase(102, "biz_102", "stress_typo_2", "Bot ngot Ajinomto 400 g", "typo_plus_split_unit", ("Bột ngọt Ajinomoto 400g",)),
    EvalCase(103, "biz_107", "stress_typo_3", "sua tam lifeboy 850g", "typo_brand", ("Sữa tắm Lifebuoy 850g",)),
    EvalCase(104, "biz_115", "stress_concat_4", "thep cuon phi6 hoa phat", "concat_letter_digit", ("Thép cuộn phi 6 Hòa Phát",)),
    EvalCase(105, "biz_108", "stress_code_5", "NV-001", "code_with_dash", ("NV001",)),
    EvalCase(106, "biz_116", "stress_typo_6", "ton lanh hoa sen 0.4 mm", "unaccented_split_decimal", ("Tôn lạnh Hoa Sen 0.4mm",)),
    EvalCase(107, "biz_101", "stress_typo_7", "coca-cola 330 ml", "dash_and_space_unit", ("Coca Cola 330ml", "Coca  Cola 330ml")),
    EvalCase(108, "biz_120", "stress_typo_8", "beroca performace 10 vien", "typo_partial_drug", ("BEROCCA PERFORMANCE VIÊN SỦI TUÝP 10 VIÊN", "Berocca Performance viên sủi tuýp 10 viên")),
)


# ---------------------------------------------------------------------------
# Shared text normalization utilities (adapted cleanly from catalog.py)
# ---------------------------------------------------------------------------
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_LETTER_DIGIT_RE = re.compile(r"([a-z])([0-9])")
_DIGIT_LETTER_RE = re.compile(r"([0-9])([a-z])")
_WHITESPACE_RE = re.compile(r"\s+")
_DIGITS_RE = re.compile(r"\d+")


def normalize_text(text: str) -> str:
    """Normalize Vietnamese/Latin text: đ->d, strip accents, lowercase, split letter-digit boundaries."""
    cleaned = text.replace("đ", "d").replace("Đ", "d")
    decomposed = unicodedata.normalize("NFKD", cleaned)
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = ascii_text.casefold()
    spaced = _NON_ALNUM_RE.sub(" ", lowered)
    spaced = _LETTER_DIGIT_RE.sub(r"\1 \2", spaced)
    spaced = _DIGIT_LETTER_RE.sub(r"\1 \2", spaced)
    return _WHITESPACE_RE.sub(" ", spaced).strip()


def normalize_simple_bm25(text: str) -> str:
    """Standard Vietnamese unaccented normalization for BM25 baseline (without letter-digit splitting)."""
    cleaned = unicodedata.normalize("NFC", text).strip().lower()
    no_accent = unidecode(cleaned)
    return _WHITESPACE_RE.sub(" ", _NON_ALNUM_RE.sub(" ", no_accent)).strip()


def normalize_compact(norm_text: str) -> str:
    return norm_text.replace(" ", "")


def extract_numbers(text: str) -> tuple[str, ...]:
    return tuple(_DIGITS_RE.findall(text))


def char_trigrams(text: str) -> frozenset[str]:
    if not text:
        return frozenset()
    padded = f" {text} "
    if len(padded) < 3:
        return frozenset((padded,))
    return frozenset(padded[i : i + 3] for i in range(len(padded) - 2))


def char_trigram_jaccard(left: str, right: str) -> float:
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
    """Domain-agnostic multi-signal fuzzy scorer adapted from catalog.py."""
    if not query_norm or not target_norm:
        return 0.0
    if query_norm == target_norm or query_compact == target_compact:
        return 100.0

    q_tokens = tuple(query_norm.split())
    t_tokens = tuple(target_norm.split())
    sorted_q = " ".join(sorted(q_tokens))
    sorted_t = " ".join(sorted(t_tokens))

    wratio = float(fuzz.WRatio(query_norm, target_norm))
    token_set = float(fuzz.token_set_ratio(query_norm, target_norm))
    token_sort = float(fuzz.token_sort_ratio(query_norm, target_norm))
    jw = max(
        JaroWinkler.normalized_similarity(query_norm, target_norm),
        JaroWinkler.normalized_similarity(query_compact, target_compact),
        JaroWinkler.normalized_similarity(sorted_q, sorted_t),
    ) * 100.0
    dl = max(
        DamerauLevenshtein.normalized_similarity(query_norm, target_norm),
        DamerauLevenshtein.normalized_similarity(query_compact, target_compact),
        DamerauLevenshtein.normalized_similarity(sorted_q, sorted_t),
    ) * 100.0
    trigram = max(
        char_trigram_jaccard(query_norm, target_norm),
        char_trigram_jaccard(query_compact, target_compact),
        char_trigram_jaccard(sorted_q, sorted_t),
    ) * 100.0

    if len(query_compact) > len(target_compact) and not any(
        q_tok.startswith(t_tokens[0][:3]) for q_tok in q_tokens if len(t_tokens[0]) >= 3
    ):
        wratio = min(wratio, token_sort)
        token_set = min(token_set, token_sort)

    score = 0.25 * wratio + 0.18 * token_set + 0.25 * jw + 0.22 * dl + 0.10 * trigram
    score += token_prefix_bonus(q_tokens, t_tokens, query_compact, target_compact)

    # Penalize conflicting numeric identifiers (e.g., "phi 6" vs "phi 8", "330" vs "500")
    q_nums = extract_numbers(query_norm)
    t_nums = extract_numbers(target_norm)
    if q_nums and t_nums and q_nums != t_nums:
        score -= 12.0

    # Penalize conflicting short variant tokens like (l) vs (m) when all other tokens match
    q_set = set(q_tokens)
    t_set = set(t_tokens)
    sym_diff = q_set ^ t_set
    if len(q_tokens) >= 2 and len(q_tokens) == len(t_tokens) and len(sym_diff) == 2:
        diff_q = q_set - t_set
        diff_t = t_set - q_set
        if all(len(tok) <= 2 for tok in diff_q | diff_t):
            score -= 8.0

    return max(0.0, min(99.5, score))


# ---------------------------------------------------------------------------
# Corpus loader (identical input for all 3 methods)
# ---------------------------------------------------------------------------
_VIEW_FROM_RE = re.compile(
    r'FROM\s+(?:"([^"]+)"|`([^`]+)`|\[([^\]]+)\]|([^\s,;]+))',
    re.IGNORECASE,
)


def extract_business_metadata(db_path: Path, max_per_col: int = 10000) -> dict[str, dict[str, list[str]]]:
    """Extract distinct TEXT string values (len >= 2) per table.column, skipping partition tables covered by a VIEW."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    views = cur.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='view' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    covered_tables: set[str] = set()
    view_names: list[str] = []
    for vname, vsql in views:
        view_names.append(vname)
        if vsql:
            for m in _VIEW_FROM_RE.finditer(vsql):
                tbl = next(g for g in m.groups() if g is not None)
                covered_tables.add(tbl)

    base_tables = [
        r[0]
        for r in cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        if r[0] != "calendar" and r[0] not in covered_tables
    ]
    target_relations = view_names + base_tables

    metadata: dict[str, dict[str, list[str]]] = {}
    for tbl in target_relations:
        cols = cur.execute(f'PRAGMA table_info("{tbl}")').fetchall()
        for _, col_name, col_type, *_ in cols:
            if col_type.upper() in ("INTEGER", "REAL"):
                continue
            rows = cur.execute(
                f'SELECT DISTINCT "{col_name}" FROM "{tbl}" WHERE "{col_name}" IS NOT NULL LIMIT ?',
                (max_per_col,),
            ).fetchall()
            vals = []
            for (v,) in rows:
                if isinstance(v, str):
                    s = v.strip()
                    if len(s) >= 2:
                        vals.append(s)
            if vals:
                metadata[f"{tbl}.{col_name}"] = {"sample_values": vals}
    conn.close()
    return metadata


# ---------------------------------------------------------------------------
# Method 1: BM25 Baseline (SQLite FTS5)
# ---------------------------------------------------------------------------
class BM25BaselineIndexer:
    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            "CREATE VIRTUAL TABLE val_idx USING fts5(col_key UNINDEXED, raw_val UNINDEXED, norm_text, tokenize='unicode61')"
        )
        self.indexed_count = 0

    def build_index(self, metadata: dict[str, dict[str, list[str]]]) -> int:
        rows: list[tuple[str, str, str]] = []
        for col_key, meta in metadata.items():
            seen: set[str] = set()
            for v in meta["sample_values"]:
                if v in seen:
                    continue
                seen.add(v)
                norm = normalize_simple_bm25(v)
                if norm:
                    rows.append((col_key, v, norm))
        self.conn.executemany(
            "INSERT INTO val_idx (col_key, raw_val, norm_text) VALUES (?, ?, ?)", rows
        )
        self.conn.commit()
        self.indexed_count = len(rows)
        return self.indexed_count

    def query(self, literal_text: str, top_k: int = 5) -> list[tuple[str, str, float]]:
        norm = normalize_simple_bm25(literal_text)
        tokens = [t for t in norm.split() if t]
        if not tokens:
            return []

        results: list[tuple[str, str, float]] = []
        seen_vals: set[str] = set()

        # Pass 1: AND query (all tokens present)
        and_expr = " AND ".join(f'"{t}"' for t in tokens)
        for col_key, raw_val, score in self.conn.execute(
            "SELECT col_key, raw_val, -bm25(val_idx) FROM val_idx WHERE val_idx MATCH ? ORDER BY bm25(val_idx) LIMIT ?",
            (and_expr, top_k * 10),
        ):
            if raw_val not in seen_vals:
                seen_vals.add(raw_val)
                results.append((col_key, raw_val, float(score)))
                if len(results) >= top_k:
                    return results

        # Pass 2: OR fallback if fewer than top_k
        if len(tokens) > 1:
            or_expr = " OR ".join(f'"{t}"' for t in tokens)
            for col_key, raw_val, score in self.conn.execute(
                "SELECT col_key, raw_val, -bm25(val_idx) FROM val_idx WHERE val_idx MATCH ? ORDER BY bm25(val_idx) LIMIT ?",
                (or_expr, top_k * 10),
            ):
                if raw_val not in seen_vals:
                    seen_vals.add(raw_val)
                    results.append((col_key, raw_val, float(score)))
                    if len(results) >= top_k:
                        break

        return results


# ---------------------------------------------------------------------------
# Method 3: Hybrid 2-Stage Value Search (Exact + BM25 + Trigram -> Fuzzy Rerank)
# ---------------------------------------------------------------------------
class Hybrid2StageIndexer:
    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            "CREATE VIRTUAL TABLE val_fts USING fts5(val_id UNINDEXED, norm_text, tokenize='unicode61')"
        )
        self.values: list[tuple[str, str, str, list[str]]] = []  # (raw_val, norm, compact, col_keys)
        self.exact_norm: dict[str, list[int]] = defaultdict(list)
        self.exact_compact: dict[str, list[int]] = defaultdict(list)
        self.trigram_inv: dict[str, list[int]] = defaultdict(list)
        self.indexed_count = 0

    def build_index(self, metadata: dict[str, dict[str, list[str]]]) -> int:
        # Group identical raw_val across columns so repeated monthly tables never flood Top-K
        val_to_cols: dict[str, list[str]] = defaultdict(list)
        for col_key, meta in metadata.items():
            for v in meta["sample_values"]:
                val_to_cols[v].append(col_key)

        fts_rows: list[tuple[int, str]] = []
        for val_id, (raw_val, col_keys) in enumerate(val_to_cols.items()):
            norm = normalize_text(raw_val)
            if not norm:
                continue
            compact = normalize_compact(norm)
            self.values.append((raw_val, norm, compact, col_keys))
            idx = len(self.values) - 1
            self.exact_norm[norm].append(idx)
            self.exact_compact[compact].append(idx)
            fts_rows.append((idx, norm))
            for tg in char_trigrams(compact):
                self.trigram_inv[tg].append(idx)

        self.conn.executemany("INSERT INTO val_fts (val_id, norm_text) VALUES (?, ?)", fts_rows)
        self.conn.commit()
        self.indexed_count = len(self.values)
        return self.indexed_count

    def query(self, literal_text: str, top_k: int = 5, stage1_limit: int = 80) -> list[tuple[str, str, float]]:
        norm_q = normalize_text(literal_text)
        if not norm_q:
            return []
        compact_q = normalize_compact(norm_q)
        tokens = norm_q.split()

        # Stage 0: O(1) exact normalized or compact code lookup
        exact_ids: list[int] = []
        seen_ids: set[int] = set()
        for vid in self.exact_norm.get(norm_q, ()):
            if vid not in seen_ids:
                seen_ids.add(vid)
                exact_ids.append(vid)
        for vid in self.exact_compact.get(compact_q, ()):
            if vid not in seen_ids:
                seen_ids.add(vid)
                exact_ids.append(vid)

        # Stage 1a: BM25 candidate retrieval (FTS5)
        bm25_ranks: dict[int, int] = {}
        candidate_ids: set[int] = set(exact_ids)
        if tokens:
            if len(tokens) == 1:
                exprs = [f'"{tokens[0]}"']
            else:
                exprs = [
                    " AND ".join(f'"{t}"' for t in tokens),
                    " OR ".join(f'"{t}"' for t in tokens),
                ]
            rank = 0
            for expr in exprs:
                for (vid,) in self.conn.execute(
                    "SELECT val_id FROM val_fts WHERE val_fts MATCH ? ORDER BY bm25(val_fts) LIMIT ?",
                    (expr, stage1_limit),
                ):
                    if vid not in bm25_ranks:
                        bm25_ranks[vid] = rank
                        rank += 1
                    candidate_ids.add(vid)
                if len(bm25_ranks) >= stage1_limit:
                    break

        # Stage 1b: Char-trigram inverted index recall (rescues typos & concatenated tokens)
        q_tgs = char_trigrams(compact_q)
        if q_tgs:
            tg_counts: dict[int, int] = defaultdict(int)
            for tg in q_tgs:
                postings = self.trigram_inv.get(tg)
                if postings and len(postings) <= 3000:
                    for vid in postings:
                        tg_counts[vid] += 1
            if tg_counts:
                top_tg = sorted(tg_counts.items(), key=lambda kv: kv[1], reverse=True)[:stage1_limit]
                for vid, _ in top_tg:
                    candidate_ids.add(vid)

        if not candidate_ids:
            return []

        # Stage 2: Precision Reranking using catalog.py multi-signal hybrid scorer
        scored: list[tuple[str, str, float]] = []
        for vid in candidate_ids:
            raw_val, target_norm, target_compact, col_keys = self.values[vid]
            if vid in seen_ids:
                score = 100.0
            else:
                score = hybrid_string_score(norm_q, compact_q, target_norm, target_compact)
                # Tiny BM25 IDF tie-breaker (up to +1.5 pts)
                if vid in bm25_ranks:
                    score = min(99.9, score + 1.5 / (bm25_ranks[vid] + 1))
            scored.append((col_keys[0], raw_val, round(score, 2)))

        scored.sort(key=lambda x: (-x[2], len(x[1]), x[1].casefold()))
        return scored[:top_k]


# ---------------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------------
def is_hit(returned_val: str, expected_values: tuple[str, ...]) -> bool:
    ret_clean = unicodedata.normalize("NFC", returned_val).strip().casefold()
    exp_clean = {unicodedata.normalize("NFC", e).strip().casefold() for e in expected_values}
    return ret_clean in exp_clean


def eval_case_list(
    cases: tuple[EvalCase, ...],
    bm25_map: dict[str, BM25BaselineIndexer],
    lsh_map: dict[str, VietnameseLSHIndexer],
    hybrid_map: dict[str, Hybrid2StageIndexer],
    label: str,
) -> None:
    print(f"\n==================== {label} ({len(cases)} queries) ====================")
    stats: dict[str, dict[str, Any]] = {
        name: {"hit1": 0, "hit3": 0, "hit5": 0, "mrr": 0.0, "lat_ms": [], "misses": []}
        for name in ("BM25", "LSH", "Hybrid2Stage")
    }

    for c in cases:
        # BM25
        t0 = time.perf_counter()
        res_bm25 = bm25_map[c.business_id].query(c.query, top_k=5)
        t_bm25 = (time.perf_counter() - t0) * 1000.0

        # LSH (note: original query_literal_with_scores deduplicates by (col_key, val_str);
        # we fetch top_k=25 and deduplicate by raw_val to avoid unfair monthly-table flooding,
        # AND we also log raw top-5 rank if different)
        t0 = time.perf_counter()
        raw_lsh = lsh_map[c.business_id].query_literal_with_scores(c.query, top_k=25)
        t_lsh = (time.perf_counter() - t0) * 1000.0
        res_lsh: list[tuple[str, str, float]] = []
        seen_lsh: set[str] = set()
        for col_k, r_val, sc in raw_lsh:
            if r_val not in seen_lsh:
                seen_lsh.add(r_val)
                res_lsh.append((col_k, r_val, sc))
                if len(res_lsh) >= 5:
                    break

        # Hybrid 2-Stage
        t0 = time.perf_counter()
        res_hyb = hybrid_map[c.business_id].query(c.query, top_k=5)
        t_hyb = (time.perf_counter() - t0) * 1000.0

        for name, res, lat in (
            ("BM25", res_bm25, t_bm25),
            ("LSH", res_lsh, t_lsh),
            ("Hybrid2Stage", res_hyb, t_hyb),
        ):
            stats[name]["lat_ms"].append(lat)
            rank_found = None
            for idx, (_, val, _) in enumerate(res, start=1):
                if is_hit(val, c.expected_values):
                    rank_found = idx
                    break
            if rank_found is not None:
                if rank_found == 1:
                    stats[name]["hit1"] += 1
                if rank_found <= 3:
                    stats[name]["hit3"] += 1
                if rank_found <= 5:
                    stats[name]["hit5"] += 1
                stats[name]["mrr"] += 1.0 / rank_found
            else:
                top_preview = [(v, round(s, 2)) for _, v, s in res[:3]]
                stats[name]["misses"].append((c.case_id, c.business_id, c.query, c.expected_values[0], top_preview))

    n = len(cases)
    print(f"{'Method':<15} | {'Hit@1':>10} | {'Hit@3':>10} | {'Hit@5':>10} | {'MRR@5':>8} | {'Avg ms':>8} | {'P95 ms':>8}")
    print("-" * 82)
    for name in ("BM25", "LSH", "Hybrid2Stage"):
        st = stats[name]
        lats = sorted(st["lat_ms"])
        avg_lat = sum(lats) / len(lats)
        p95_lat = lats[min(len(lats) - 1, int(0.95 * len(lats)))]
        print(
            f"{name:<15} | "
            f"{st['hit1']:>2}/{n} ({st['hit1']/n*100:5.1f}%) | "
            f"{st['hit3']:>2}/{n} ({st['hit3']/n*100:5.1f}%) | "
            f"{st['hit5']:>2}/{n} ({st['hit5']/n*100:5.1f}%) | "
            f"{st['mrr']/n:8.4f} | "
            f"{avg_lat:8.2f} | "
            f"{p95_lat:8.2f}"
        )

    for name in ("BM25", "LSH", "Hybrid2Stage"):
        misses = stats[name]["misses"]
        if misses:
            print(f"\n[{name} Misses (not in Top-5)]:")
            for cid, biz, q, exp, top3 in misses:
                print(f"  #{cid} ({biz}) query={q!r} | expected={exp!r} | got={top3}")

    # Also print Hit@1 errors (found in Top-5 but not Rank 1)
    print("\n[Detail per case where Rank != 1]:")
    for c in cases:
        row_issues = []
        for name, fn in (
            ("BM25", lambda q=c.query, b=c.business_id: bm25_map[b].query(q, top_k=5)),
            ("LSH", lambda q=c.query, b=c.business_id: _dedup_lsh(lsh_map[b].query_literal_with_scores(q, top_k=25))),
            ("Hybrid", lambda q=c.query, b=c.business_id: hybrid_map[b].query(q, top_k=5)),
        ):
            res = fn()
            if not res or not is_hit(res[0][1], c.expected_values):
                top1 = (res[0][1], round(res[0][2], 2)) if res else None
                row_issues.append(f"{name}->top1={top1}")
        if row_issues:
            print(f"  #{c.case_id} ({c.business_id}) q={c.query!r} exp={c.expected_values[0]!r} :: " + " | ".join(row_issues))


def _dedup_lsh(raw: list[tuple[str, str, float]]) -> list[tuple[str, str, float]]:
    out, seen = [], set()
    for col_k, r_val, sc in raw:
        if r_val not in seen:
            seen.add(r_val)
            out.append((col_k, r_val, sc))
            if len(out) >= 5:
                break
    return out


def main() -> None:
    all_biz = sorted({c.business_id for c in VERBATIM_CASES + NOISY_CASES})
    print(f"Building indexes for {len(all_biz)} businesses: {all_biz}")

    bm25_map: dict[str, BM25BaselineIndexer] = {}
    lsh_map: dict[str, VietnameseLSHIndexer] = {}
    hybrid_map: dict[str, Hybrid2StageIndexer] = {}

    build_times = {"BM25": 0.0, "LSH": 0.0, "Hybrid2Stage": 0.0}
    total_pairs = 0
    total_unique_vals = 0

    for biz in all_biz:
        meta = extract_business_metadata(DB_DIR / f"{biz}.db")
        n_pairs = sum(len(m["sample_values"]) for m in meta.values())
        total_pairs += n_pairs

        t0 = time.perf_counter()
        b_idx = BM25BaselineIndexer()
        b_idx.build_index(meta)
        dt_b = (time.perf_counter() - t0) * 1000.0
        build_times["BM25"] += dt_b
        bm25_map[biz] = b_idx

        t0 = time.perf_counter()
        l_idx = VietnameseLSHIndexer()  # Exact defaults: threshold=0.4, num_perm=128, shingle_k=3
        l_idx.build_index(meta)
        dt_l = (time.perf_counter() - t0) * 1000.0
        build_times["LSH"] += dt_l
        lsh_map[biz] = l_idx

        t0 = time.perf_counter()
        h_idx = Hybrid2StageIndexer()
        n_uniq = h_idx.build_index(meta)
        dt_h = (time.perf_counter() - t0) * 1000.0
        build_times["Hybrid2Stage"] += dt_h
        hybrid_map[biz] = h_idx
        total_unique_vals += n_uniq
        print(f"  {biz}: pairs={n_pairs:>6,} uniq={n_uniq:>6,} | build ms: BM25={dt_b:6.1f}  LSH={dt_l:7.1f}  Hybrid={dt_h:6.1f}", flush=True)

    print(f"\nCorpus summary across {len(all_biz)} businesses:")
    print(f"  Total (table.col, value) pairs indexed: {total_pairs:,}")
    print(f"  Total unique values (dedup across cols): {total_unique_vals:,}")
    print("  Total Index Build Time (ms):")
    for k, v in build_times.items():
        print(f"    {k:<15}: {v:8.1f} ms (avg {v/len(all_biz):6.1f} ms/business)")

    eval_case_list(VERBATIM_CASES, bm25_map, lsh_map, hybrid_map, "MAIN BENCHMARK: Verbatim train_sub/questions.jsonl")
    eval_case_list(NOISY_CASES, bm25_map, lsh_map, hybrid_map, "STRESS TEST: Typos / Split Units / Dash Codes")


if __name__ == "__main__":
    main()
