"""Auto-extract 50 diverse verbatim entity queries from dataset/train_sub/questions.jsonl and run 3-method benchmark."""

from __future__ import annotations

import importlib.util
import json
import random
import re
import sqlite3
import sys
import time
import types
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz
from rapidfuzz.distance import DamerauLevenshtein, JaroWinkler
from unidecode import unidecode

# Load exact VietnameseLSHIndexer directly without triggering profiling/__init__.py (faiss)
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
QUESTIONS_PATH = Path("/home/hungmtp/ZAIC_2026_DataMate/dataset/train_sub/questions.jsonl")

_VIEW_FROM_RE = re.compile(
    r'FROM\s+(?:"([^"]+)"|`([^`]+)`|\[([^\]]+)\]|([^\s,;]+))',
    re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_LETTER_DIGIT_RE = re.compile(r"([a-z])([0-9])")
_DIGIT_LETTER_RE = re.compile(r"([0-9])([a-z])")
_WHITESPACE_RE = re.compile(r"\s+")
_DIGITS_RE = re.compile(r"\d+")

# Generic words to avoid picking as "entities" during auto-extraction
_GENERIC_STOP = frozenset({
    "thang", "ngay", "nam", "quy", "tuan", "hom nay", "hom qua", "don hang",
    "doanh thu", "cua hang", "khach hang", "mat hang", "nhom hang", "so luong",
    "bao nhieu", "tong cong", "trung binh", "binh quan", "hoan thanh", "da huy",
    "bi huy", "tien mat", "chuyen khoan", "tai quay", "nhap hang", "ban hang",
    "co", "khong", "nam", "nu", "cai", "hop", "goi", "chai", "lon", "thung",
    "vien", "vi", "ly", "dia", "bo", "kg", "ml", "l", "m", "s", "xl", "ca nhan",
})


@dataclass(frozen=True)
class EvalCase:
    case_id: int
    business_id: str
    question_id: str
    query: str
    category: str
    expected_values: tuple[str, ...]


def normalize_text(text: str) -> str:
    cleaned = text.replace("đ", "d").replace("Đ", "d")
    decomposed = unicodedata.normalize("NFKD", cleaned)
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = ascii_text.casefold()
    spaced = _NON_ALNUM_RE.sub(" ", lowered)
    spaced = _LETTER_DIGIT_RE.sub(r"\1 \2", spaced)
    spaced = _DIGIT_LETTER_RE.sub(r"\1 \2", spaced)
    return _WHITESPACE_RE.sub(" ", spaced).strip()


def normalize_simple_bm25(text: str) -> str:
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


def extract_business_metadata(db_path: Path, max_per_col: int = 10000) -> dict[str, dict[str, list[str]]]:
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


def _find_verbatim_span_in_question(question: str, db_val: str) -> str | None:
    """Locate the exact verbatim substring in `question` matching `db_val` (accent/case/underscore-insensitive)."""
    val_norm = normalize_simple_bm25(db_val)
    if not val_norm or val_norm in _GENERIC_STOP:
        return None
    # Skip pure numbers / dates / phone numbers
    if not any(ch.isalpha() for ch in val_norm):
        return None
    if len(val_norm) < 5:
        # Allow short alphanumeric codes like NV001
        if not (re.match(r"^[a-z]{2,3}\d{2,4}$", val_norm)):
            return None

    # Build character index mapping from normalized question back to original question
    # Use word-level sliding match for clean verbatim slice
    q_tokens = list(re.finditer(r"[^\s,.;:!?\"'“”]+", question))
    if not q_tokens:
        return None
    val_words = val_norm.split()
    if not val_words:
        return None

    # Pre-normalize each question token (preserving inner punctuation like (L) or 0.4mm)
    q_norm_tokens = [normalize_simple_bm25(m.group(0)) for m in q_tokens]
    # Flatten with token span pointers
    flat_words: list[tuple[str, int, int]] = []
    for m, nt in zip(q_tokens, q_norm_tokens):
        for w in nt.split():
            flat_words.append((w, m.start(), m.end()))

    w_len = len(val_words)
    for i in range(len(flat_words) - w_len + 1):
        if all(flat_words[i + j][0] == val_words[j] for j in range(w_len)):
            start_pos = flat_words[i][1]
            end_pos = flat_words[i + w_len - 1][2]
            span = question[start_pos:end_pos].strip(" ,.;:!?\"'“”")
            if len(span) >= 4:
                return span
    return None


def auto_extract_50_verbatim_cases(seed: int = 42, target_n: int = 50) -> tuple[list[EvalCase], dict[str, dict[str, list[str]]]]:
    """Automatically extract 50 diverse verbatim entity mentions from dataset/train_sub/questions.jsonl."""
    rng = random.Random(seed)
    by_biz: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            by_biz[r["business_id"]].append(r)

    businesses = sorted(by_biz.keys())
    meta_cache: dict[str, dict[str, list[str]]] = {}
    candidates_per_biz: dict[str, list[EvalCase]] = defaultdict(list)

    for biz in businesses:
        meta = extract_business_metadata(DB_DIR / f"{biz}.db")
        meta_cache[biz] = meta

        # Collect unique candidate entity values from DB (length 4..60, not pure date/number)
        uniq_vals: dict[str, list[str]] = defaultdict(list)  # norm -> list of exact DB variants
        for col_key, m in meta.items():
            for v in m["sample_values"]:
                if 4 <= len(v) <= 60:
                    vn = normalize_simple_bm25(v)
                    if vn and vn not in _GENERIC_STOP and any(ch.isalpha() for ch in vn):
                        if v not in uniq_vals[vn]:
                            uniq_vals[vn].append(v)

        # Sort longer values first so we match full product names (e.g. 'Cà phê muối (L)') before sub-phrases
        sorted_vals = sorted(uniq_vals.items(), key=lambda kv: -len(kv[0]))

        qs = list(by_biz[biz])
        rng.shuffle(qs)
        seen_norms: set[str] = set()
        for qrow in qs:
            q_text = qrow["question"]
            q_norm = normalize_simple_bm25(q_text)
            for vn, exact_variants in sorted_vals:
                if vn in seen_norms:
                    continue
                if vn not in q_norm:
                    continue
                span = _find_verbatim_span_in_question(q_text, exact_variants[0])
                if span is None:
                    continue
                seen_norms.add(vn)
                candidates_per_biz[biz].append(
                    EvalCase(
                        case_id=0,
                        business_id=biz,
                        question_id=qrow["id"],
                        query=span,
                        category="verbatim_auto",
                        expected_values=tuple(exact_variants),
                    )
                )
                break
            if len(candidates_per_biz[biz]) >= 6:
                break

    # Round-robin pick 50 cases across all businesses for maximum diversity
    selected: list[EvalCase] = []
    idx = 0
    while len(selected) < target_n:
        progressed = False
        for biz in businesses:
            if idx < len(candidates_per_biz[biz]):
                c = candidates_per_biz[biz][idx]
                selected.append(
                    EvalCase(
                        case_id=len(selected) + 1,
                        business_id=c.business_id,
                        question_id=c.question_id,
                        query=c.query,
                        category=c.category,
                        expected_values=c.expected_values,
                    )
                )
                progressed = True
                if len(selected) >= target_n:
                    break
        if not progressed:
            break
        idx += 1

    # Keep only metadata for businesses present in selected
    used_biz = {c.business_id for c in selected}
    used_meta = {b: meta_cache[b] for b in sorted(used_biz)}
    return selected, used_meta


def make_stress_query(query: str, bucket: int, rng: random.Random) -> tuple[str, str]:
    """Deterministically perturb a verbatim query across 5 balanced realistic noise categories."""
    words = query.split()
    if bucket == 0:
        # 1. Single-char typo (delete or transpose in longest alpha word >= 4 chars)
        long_idxs = [i for i, w in enumerate(words) if sum(c.isalpha() for c in w) >= 4]
        if long_idxs:
            wi = max(long_idxs, key=lambda i: len(words[i]))
            w = words[wi]
            pos = max(1, len(w) // 2)
            w_mut = w[:pos] + w[pos + 1 :] if rng.random() < 0.5 else w[: pos - 1] + w[pos] + w[pos - 1] + w[pos + 1 :]
            words[wi] = w_mut
            return " ".join(words), "1_typo_1char"
        return query[:-1] if len(query) > 3 else query + "x", "1_typo_1char"

    if bucket == 1:
        # 2. Double-char / Telex-like typo (unaccent + 2 edits on longest word or 2 words)
        q_na = unidecode(query)
        ws = q_na.split()
        long_idxs = [i for i, w in enumerate(ws) if len(w) >= 4 and w.isalpha()]
        if len(long_idxs) >= 2:
            for wi in long_idxs[:2]:
                w = ws[wi]
                ws[wi] = w[: len(w) // 2] + w[len(w) // 2 + 1 :]
            return " ".join(ws), "2_typo_2char"
        if long_idxs:
            wi = long_idxs[0]
            w = ws[wi]
            ws[wi] = w[0] + w[2:-1] + w[-1] if len(w) >= 5 else w + "s"
            return " ".join(ws), "2_typo_2char"
        return q_na + "s", "2_typo_2char"

    if bucket == 2:
        # 3. Delimiter / unit split-concat noise (330ml <-> 330 ml, NV001 <-> NV-001, space <-> hyphen)
        q_na = unidecode(query)
        if re.search(r"[a-zA-Z]\d|\d[a-zA-Z]", q_na):
            mut = re.sub(r"([a-zA-Z])(\d)", r"\1-\2", q_na)
            mut = re.sub(r"(\d)([a-zA-Z])", r"\1 \2", mut)
            return mut, "3_unit_delim_noise"
        if len(words) >= 2:
            # Join first two words with hyphen or remove space
            mut = f"{unidecode(words[0])}-{unidecode(words[1])}" + (" " + " ".join(unidecode(w) for w in words[2:]) if len(words) > 2 else "")
            return mut, "3_unit_delim_noise"
        return q_na.replace("_", " "), "3_unit_delim_noise"

    if bucket == 3:
        # 4. Partial mention (drop 1 word from start or end if >= 3 words; else drop last 2 chars)
        q_na = unidecode(query)
        ws = q_na.split()
        if len(ws) >= 4:
            return " ".join(ws[1:]), "4_partial_drop_word"
        if len(ws) == 3:
            return " ".join(ws[:2]), "4_partial_drop_word"
        if len(ws) == 2:
            return ws[0] + " " + ws[1][: max(2, len(ws[1]) - 2)], "4_partial_drop_word"
        return q_na[: max(3, len(q_na) - 1)], "4_partial_drop_word"

    # 5. Hard colloquial abbreviation (abbreviate first 2 words to initials, e.g. "Cà phê sữa (L)" -> "cp sua (L)")
    q_na = unidecode(query).lower()
    ws = q_na.split()
    if len(ws) >= 3:
        abbrev = ws[0][0] + ws[1][0]
        return abbrev + " " + " ".join(ws[2:]), "5_abbrev_hard"
    if len(ws) == 2:
        return ws[0][0] + " " + ws[1], "5_abbrev_hard"
    return q_na[:3], "5_abbrev_hard"


class BM25BaselineIndexer:
    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            "CREATE VIRTUAL TABLE val_idx USING fts5(col_key UNINDEXED, raw_val UNINDEXED, norm_text, tokenize='unicode61')"
        )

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
        return len(rows)

    def query(self, literal_text: str, top_k: int = 5) -> list[tuple[str, str, float]]:
        norm = normalize_simple_bm25(literal_text)
        tokens = [t for t in norm.split() if t]
        if not tokens:
            return []

        results: list[tuple[str, str, float]] = []
        seen_vals: set[str] = set()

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


class Hybrid2StageIndexer:
    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            "CREATE VIRTUAL TABLE val_fts USING fts5(val_id UNINDEXED, norm_text, tokenize='unicode61')"
        )
        self.values: list[tuple[str, str, str, list[str]]] = []
        self.exact_norm: dict[str, list[int]] = defaultdict(list)
        self.exact_compact: dict[str, list[int]] = defaultdict(list)
        self.trigram_inv: dict[str, list[int]] = defaultdict(list)

    def build_index(self, metadata: dict[str, dict[str, list[str]]]) -> int:
        val_to_cols: dict[str, list[str]] = defaultdict(list)
        for col_key, meta in metadata.items():
            for v in meta["sample_values"]:
                val_to_cols[v].append(col_key)

        fts_rows: list[tuple[int, str]] = []
        for raw_val, col_keys in val_to_cols.items():
            norm = normalize_text(raw_val)
            if not norm:
                continue
            compact = normalize_compact(norm)
            idx = len(self.values)
            self.values.append((raw_val, norm, compact, col_keys))
            self.exact_norm[norm].append(idx)
            self.exact_compact[compact].append(idx)
            fts_rows.append((idx, norm))
            for tg in char_trigrams(compact):
                self.trigram_inv[tg].append(idx)

        self.conn.executemany("INSERT INTO val_fts (val_id, norm_text) VALUES (?, ?)", fts_rows)
        self.conn.commit()
        return len(self.values)

    def query(self, literal_text: str, top_k: int = 5, stage1_limit: int = 80) -> list[tuple[str, str, float]]:
        norm_q = normalize_text(literal_text)
        if not norm_q:
            return []
        compact_q = normalize_compact(norm_q)
        tokens = norm_q.split()

        seen_exact: set[int] = set()
        for vid in self.exact_norm.get(norm_q, ()):
            seen_exact.add(vid)
        for vid in self.exact_compact.get(compact_q, ()):
            seen_exact.add(vid)

        bm25_ranks: dict[int, int] = {}
        candidate_ids: set[int] = set(seen_exact)
        if tokens:
            exprs = [f'"{tokens[0]}"'] if len(tokens) == 1 else [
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

        scored: list[tuple[str, str, float]] = []
        for vid in candidate_ids:
            raw_val, target_norm, target_compact, col_keys = self.values[vid]
            if vid in seen_exact:
                score = 100.0
            else:
                score = hybrid_string_score(norm_q, compact_q, target_norm, target_compact)
                if vid in bm25_ranks:
                    score = min(99.9, score + 1.5 / (bm25_ranks[vid] + 1))
            scored.append((col_keys[0], raw_val, round(score, 2)))

        scored.sort(key=lambda x: (-x[2], len(x[1]), x[1].casefold()))
        return scored[:top_k]


def _dedup_lsh(raw: list[tuple[str, str, float]]) -> list[tuple[str, str, float]]:
    out, seen = [], set()
    for col_k, r_val, sc in raw:
        if r_val not in seen:
            seen.add(r_val)
            out.append((col_k, r_val, sc))
            if len(out) >= 5:
                break
    return out


def is_hit(returned_val: str, expected_values: tuple[str, ...]) -> bool:
    ret_clean = unicodedata.normalize("NFC", returned_val).strip().casefold()
    exp_clean = {unicodedata.normalize("NFC", e).strip().casefold() for e in expected_values}
    return ret_clean in exp_clean


def eval_suite(
    cases: list[EvalCase],
    bm25_map: dict[str, BM25BaselineIndexer],
    lsh_map: dict[str, VietnameseLSHIndexer],
    hybrid_map: dict[str, Hybrid2StageIndexer],
    label: str,
    breakdown_by_category: bool = False,
) -> None:
    print(f"\n==================== {label} ({len(cases)} queries) ====================", flush=True)
    stats: dict[str, dict[str, Any]] = {
        name: {"hit1": 0, "hit3": 0, "hit5": 0, "mrr": 0.0, "lat_ms": [], "misses": [], "by_cat": defaultdict(lambda: [0, 0, 0])}
        for name in ("BM25", "LSH", "Hybrid2Stage")
    }

    for c in cases:
        t0 = time.perf_counter()
        res_bm25 = bm25_map[c.business_id].query(c.query, top_k=5)
        t_bm25 = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        res_lsh = _dedup_lsh(lsh_map[c.business_id].query_literal_with_scores(c.query, top_k=25))
        t_lsh = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        res_hyb = hybrid_map[c.business_id].query(c.query, top_k=5)
        t_hyb = (time.perf_counter() - t0) * 1000.0

        for name, res, lat in (
            ("BM25", res_bm25, t_bm25),
            ("LSH", res_lsh, t_lsh),
            ("Hybrid2Stage", res_hyb, t_hyb),
        ):
            st = stats[name]
            st["lat_ms"].append(lat)
            st["by_cat"][c.category][2] += 1  # total
            rank_found = None
            for idx, (_, val, _) in enumerate(res, start=1):
                if is_hit(val, c.expected_values):
                    rank_found = idx
                    break
            if rank_found is not None:
                if rank_found == 1:
                    st["hit1"] += 1
                    st["by_cat"][c.category][0] += 1
                if rank_found <= 3:
                    st["hit3"] += 1
                if rank_found <= 5:
                    st["hit5"] += 1
                    st["by_cat"][c.category][1] += 1
                st["mrr"] += 1.0 / rank_found
            else:
                top_preview = [(v, round(s, 2)) for _, v, s in res[:2]]
                st["misses"].append((c.case_id, c.business_id, c.category, c.query, c.expected_values[0], top_preview))

    n = len(cases)
    print(f"{'Method':<15} | {'Hit@1':>12} | {'Hit@3':>12} | {'Hit@5':>12} | {'MRR@5':>8} | {'Avg ms':>8} | {'P95 ms':>8}")
    print("-" * 88)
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

    if breakdown_by_category:
        cats = sorted({c.category for c in cases})
        print("\n[Breakdown by Stress Category (Hit@1 / Hit@5)]:")
        print(f"{'Category':<22} | {'BM25':>14} | {'LSH':>14} | {'Hybrid2Stage':>14}")
        print("-" * 74)
        for cat in cats:
            row = []
            for name in ("BM25", "LSH", "Hybrid2Stage"):
                h1, h5, tot = stats[name]["by_cat"][cat]
                row.append(f"{h1:>2}/{tot} ({h5:>2}/{tot})")
            print(f"{cat:<22} | {row[0]:>14} | {row[1]:>14} | {row[2]:>14}")

    for name in ("BM25", "LSH", "Hybrid2Stage"):
        misses = stats[name]["misses"]
        if misses:
            print(f"\n[{name} Misses (not in Top-5): {len(misses)} cases, showing up to 8]:")
            for cid, biz, cat, q, exp, top2 in misses[:8]:
                print(f"  #{cid} ({biz}, {cat}) q={q!r} | exp={exp!r} | got={top2}")


def main() -> None:
    print("Step 1: Auto-extracting 50 verbatim entity queries from dataset/train_sub/questions.jsonl...", flush=True)
    verbatim_cases, meta_by_biz = auto_extract_50_verbatim_cases(seed=42, target_n=50)
    print(f"Extracted {len(verbatim_cases)} verbatim queries across {len(meta_by_biz)} businesses.", flush=True)

    # Generate 50 corresponding stress-test queries (10 per category, deterministic seed)
    rng = random.Random(42)
    stress_cases: list[EvalCase] = []
    for i, c in enumerate(verbatim_cases):
        mut_q, cat = make_stress_query(c.query, i % 5, rng)
        stress_cases.append(
            EvalCase(
                case_id=c.case_id,
                business_id=c.business_id,
                question_id=c.question_id,
                query=mut_q,
                category=cat,
                expected_values=c.expected_values,
            )
        )

    # Print sample of extracted queries for transparency
    print("\nSample 10 of 50 auto-extracted (verbatim -> stress) pairs:", flush=True)
    for vc, sc in zip(verbatim_cases[:10], stress_cases[:10]):
        print(f"  #{vc.case_id:02d} ({vc.business_id}) verbatim={vc.query!r} -> stress[{sc.category}]={sc.query!r} | exp={vc.expected_values[0]!r}")

    # Build all 3 indexes
    bm25_map: dict[str, BM25BaselineIndexer] = {}
    lsh_map: dict[str, VietnameseLSHIndexer] = {}
    hybrid_map: dict[str, Hybrid2StageIndexer] = {}
    build_times = {"BM25": 0.0, "LSH": 0.0, "Hybrid2Stage": 0.0}
    total_pairs = 0
    total_uniq = 0

    print(f"\nStep 2: Building 3 indexes across {len(meta_by_biz)} businesses...", flush=True)
    for biz, meta in sorted(meta_by_biz.items()):
        n_pairs = sum(len(m["sample_values"]) for m in meta.values())
        total_pairs += n_pairs

        t0 = time.perf_counter()
        b_idx = BM25BaselineIndexer()
        b_idx.build_index(meta)
        dt_b = (time.perf_counter() - t0) * 1000.0
        build_times["BM25"] += dt_b
        bm25_map[biz] = b_idx

        t0 = time.perf_counter()
        l_idx = VietnameseLSHIndexer()
        l_idx.build_index(meta)
        dt_l = (time.perf_counter() - t0) * 1000.0
        build_times["LSH"] += dt_l
        lsh_map[biz] = l_idx

        t0 = time.perf_counter()
        h_idx = Hybrid2StageIndexer()
        n_u = h_idx.build_index(meta)
        dt_h = (time.perf_counter() - t0) * 1000.0
        build_times["Hybrid2Stage"] += dt_h
        hybrid_map[biz] = h_idx
        total_uniq += n_u

        print(f"  {biz}: pairs={n_pairs:>6,} uniq={n_u:>6,} | build ms: BM25={dt_b:6.1f}  LSH={dt_l:7.1f}  Hybrid={dt_h:6.1f}", flush=True)

    print(f"\nCorpus summary ({len(meta_by_biz)} businesses): total_pairs={total_pairs:,}, total_unique={total_uniq:,}")
    for k, v in build_times.items():
        print(f"  Build {k:<14}: {v:9.1f} ms (avg {v/len(meta_by_biz):7.1f} ms/business)")

    eval_suite(verbatim_cases, bm25_map, lsh_map, hybrid_map, "MAIN BENCHMARK: 50 Auto-Extracted Verbatim Queries")
    eval_suite(stress_cases, bm25_map, lsh_map, hybrid_map, "STRESS TEST: 50 Corresponding Perturbed Queries", breakdown_by_category=True)


if __name__ == "__main__":
    main()
