"""Context construction and prompt assembly for Task-Aligned Schema Linking.

Builds compact SQLite DDL prompts with prefix-cache-friendly message ordering:
  - Static per-business instructions, data-instruction separation directive,
    filtered README business conventions, and (for full-schema variants) full
    SQLite DDL are placed in the ``system`` message so vLLM Automatic Prefix
    Caching achieves 100% cache hits across all questions for a business.
  - Per-question focused DDL, grounded DB value matches, relevant rulebook
    sections, as-of date, question text, and retry correction guidance are
    placed in the ``user`` message.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from zaic_2026_datamate.constants import (
    DATA_INSTRUCTION_SEPARATION_DIRECTIVE,
    DEFAULT_LINKING_MAX_GROUNDED_LITERALS,
    DEFAULT_LINKING_QUOTED_THRESHOLD,
    DEFAULT_LINKING_README_MAX_CHARS,
    DEFAULT_LINKING_RULEBOOK_MAX_CHARS,
    DEFAULT_LINKING_TOP_K_README,
    DEFAULT_LINKING_TOP_K_RULES,
    DEFAULT_LINKING_TOP_K_VALUE,
    DEFAULT_LINKING_TOP_K_VECTOR,
    DEFAULT_LINKING_VALUE_THRESHOLD,
    DEFAULT_SCHEMA_LINKING_CASES,
    DEFAULT_SMALL_DB_MAX_COLS,
    VALID_SCHEMA_LINKING_CASES,
)
from zaic_2026_datamate.profiling.value_indexer import normalize_text
from zaic_2026_datamate.schema_linking.ddl_formatter import (
    extract_column_dict,
    format_schema_ddl,
)

_HEADING_RE: re.Pattern[str] = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_QUOTED_PHRASE_RE: re.Pattern[str] = re.compile(r"['\"]([^'\"]+)['\"]")
_PURE_NUMERIC_RE: re.Pattern[str] = re.compile(r"^[\d\s.,/%:+\-]+$")
_EDGE_PUNCT_CHARS: str = ".,?!:;()[]{}'\"`~@#$%^&*+=/\\|<>"

# Data-agnostic heading patterns for file-listing and column-dictionary README sections
# that duplicate information already present in SQLite DDL profiles.
_SKIP_README_HEADING_RE: re.Pattern[str] = re.compile(
    r"^(?:"
    r"(?:danh\s+sach\s+|cac\s+|mo\s+ta\s+|cau\s+truc\s+|list\s+of\s+|data\s+)?"
    r"(?:file|files|tep|tap\s+tin|cot|column|columns|field|fields|bang|table|tables|schema)"
    r"(?:\s+(?:trong|cua|du\s+lieu|in|of|list|descriptions?|definitions?|dictionary|structure))?"
    r"(?:\b|$)"
    r")",
    re.IGNORECASE,
)

# Minimal language-general function words used solely to filter noisy question n-grams
# and down-weight non-content tokens in lexical rulebook scoring.
_FUNCTION_STOPWORDS: frozenset[str] = frozenset({
    # Vietnamese function/question words
    "la",
    "cua",
    "trong",
    "co",
    "bao",
    "nhieu",
    "nhiu",
    "bnhiu",
    "cho",
    "voi",
    "cac",
    "khong",
    "duoc",
    "dc",
    "nay",
    "nao",
    "nhung",
    "mot",
    "tai",
    "tu",
    "den",
    "va",
    "hay",
    "hoac",
    "thi",
    "ma",
    "da",
    "dang",
    "se",
    "bi",
    "theo",
    "ve",
    "tren",
    "duoi",
    "khi",
    "neu",
    "nhu",
    "gi",
    "ai",
    "dau",
    "sao",
    "nhat",
    "hon",
    "kem",
    "bang",
    "a",
    "o",
    "vi",
    "de",
    "ra",
    "vao",
    "len",
    "xuong",
    # English function/question words
    "the",
    "and",
    "for",
    "are",
    "was",
    "were",
    "with",
    "from",
    "that",
    "this",
    "what",
    "which",
    "who",
    "how",
    "many",
    "much",
    "all",
    "any",
    "not",
    "has",
    "have",
    "had",
    "can",
    "into",
    "than",
    "per",
})

_SYSTEM_BASE_INSTRUCTIONS: str = (
    "You are an expert SQLite engineer for Vietnamese SMB databases.\n"
    "Write a single executable SQLite SELECT/WITH query to answer the user's question "
    "using ONLY the tables and columns defined in the provided SQLite DDL schema.\n"
    "Rules:\n"
    "1. Output ONLY the raw executable SQLite query (no markdown fences, no commentary, no explanation).\n"
    '2. Always double-quote table and column identifiers (e.g. "Table"."Column").\n'
    "3. Use concise table aliases (e.g. AS T1, AS T2) and qualify columns when joining tables.\n"
    "4. Match exact canonical string values shown in schema samples or Grounded DB Values."
)


@dataclass
class FocusedContext:
    """Retrieved focused columns, grounded DB values, and vector hits for one question."""

    focused_cols: set[str]
    grounded_literals: list[dict[str, Any]] = field(default_factory=list)
    vector_hits: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SchemaVariant:
    """Single prompt variant constructed for Task-Aligned Schema Linking."""

    case_name: str
    schema_cols: set[str]
    profile_type: str
    messages: list[dict[str, str]]
    formatted_prompt: str
    sme_context: str = ""
    rulebook_context: str = ""
    grounded_literals: list[dict[str, Any]] = field(default_factory=list)
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def parse_case_spec(
    cases: str | list[str] | tuple[str, ...] | set[str] | None,
) -> list[str]:
    """Parse case specification into an ordered list of case identifiers ('a' through 'e').

    Defaults to ``list(DEFAULT_SCHEMA_LINKING_CASES)`` (``['c', 'e']``) when ``cases`` is
    None or an empty string. Supports compact strings (``'ce'``, ``'abcde'``), delimiter-
    separated strings (``'c,e'``, ``'case_c, case_e'``), and collections of case names.

    Raises:
        ValueError: If ``cases`` contains unknown case keys or resolves to an empty list.
    """
    if cases is None:
        return list(DEFAULT_SCHEMA_LINKING_CASES)

    valid_set = set(VALID_SCHEMA_LINKING_CASES)
    selected: list[str] = []

    if isinstance(cases, str):
        raw = cases.strip().lower()
        if not raw:
            return list(DEFAULT_SCHEMA_LINKING_CASES)

        if any(sep in raw for sep in (",", " ", ";", "|")) or "case_" in raw:
            tokens = [tok for tok in re.split(r"[,;\s|]+", raw) if tok]
            for token in tokens:
                key = token.removeprefix("case_").strip()
                if key not in valid_set:
                    raise ValueError(
                        f"Invalid case identifier '{token}' in '{cases}'. "
                        f"Valid cases: {VALID_SCHEMA_LINKING_CASES}."
                    )
                if key not in selected:
                    selected.append(key)
        else:
            for ch in raw:
                if ch not in valid_set:
                    raise ValueError(
                        f"Invalid case identifier '{ch}' in '{cases}'. "
                        f"Valid cases: {VALID_SCHEMA_LINKING_CASES}."
                    )
                if ch not in selected:
                    selected.append(ch)
    else:
        items = (
            sorted(cases, key=lambda x: str(x).strip().lower().removeprefix("case_"))
            if isinstance(cases, set)
            else list(cases)
        )
        for item in items:
            key = str(item).strip().lower().removeprefix("case_")
            if key not in valid_set:
                raise ValueError(
                    f"Invalid case identifier '{item}' in '{cases}'. "
                    f"Valid cases: {VALID_SCHEMA_LINKING_CASES}."
                )
            if key not in selected:
                selected.append(key)

    if not selected:
        raise ValueError(
            f"Invalid cases specification '{cases}'. "
            f"Must contain at least one of {VALID_SCHEMA_LINKING_CASES}."
        )

    return selected


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncate text cleanly to at most max_chars characters."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    suffix = "\n..."
    if max_chars <= len(suffix):
        return text[:max_chars]
    budget = max_chars - len(suffix)
    cut = text[:budget]
    last_nl = cut.rfind("\n")
    if last_nl > int(budget * 0.5):
        cut = cut[:last_nl]
    return f"{cut.rstrip()}{suffix}"


def extract_readme_business_notes(
    readme_text: str,
    max_chars: int = DEFAULT_LINKING_README_MAX_CHARS,
) -> str:
    """Extract business conventions and notes from README.md while stripping schema listings.

    Since Minimal/Maximal SQLite DDL profiles already document tables and column
    descriptions, this filter drops ``##`` sections whose headings indicate file listings
    or per-column/table dictionaries, while retaining the overview preamble and all
    business convention, rule, or note sections.
    """
    if not readme_text or not readme_text.strip() or max_chars <= 0:
        return ""

    normalized = unicodedata.normalize("NFC", readme_text).strip()
    lines = normalized.splitlines()

    preamble_lines: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    current_heading: str | None = None
    current_lines: list[str] = []
    in_code_block = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if not (not in_code_block and stripped.endswith("```") and len(stripped) >= 6):
                in_code_block = not in_code_block
            if current_heading is None:
                preamble_lines.append(line)
            else:
                current_lines.append(line)
            continue

        if not in_code_block:
            h_match = _HEADING_RE.match(stripped)
            if h_match and len(h_match.group(1)) == 2:
                if current_heading is not None:
                    sections.append((current_heading, current_lines))
                current_heading = h_match.group(2).strip()
                current_lines = [line]
                continue

        if current_heading is None:
            preamble_lines.append(line)
        else:
            current_lines.append(line)

    if current_heading is not None:
        sections.append((current_heading, current_lines))

    kept_blocks: list[str] = []

    # Keep non-heading overview lines from the preamble if present.
    preamble_body = [
        ln
        for ln in preamble_lines
        if ln.strip() and not (_HEADING_RE.match(ln.strip()) and ln.strip().startswith("# "))
    ]
    if preamble_body:
        kept_blocks.append("\n".join(preamble_body).strip())

    for heading_title, sec_lines in sections:
        heading_norm = normalize_text(heading_title)
        if heading_norm and _SKIP_README_HEADING_RE.match(heading_norm):
            continue
        sec_text = "\n".join(sec_lines).strip()
        if sec_text:
            kept_blocks.append(sec_text)

    if not kept_blocks:
        return ""

    joined = "\n\n".join(kept_blocks).strip()
    return _truncate_text(joined, max_chars)


def _extract_content_tokens(text: str) -> list[str]:
    """Normalize text into content tokens excluding single chars and function stopwords."""
    norm = normalize_text(text)
    if not norm:
        return []
    return [
        tok
        for tok in norm.split()
        if len(tok) >= 2 and tok not in _FUNCTION_STOPWORDS
    ]


def _make_bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    """Build contiguous token bigrams from a token list."""
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def _split_markdown_sections(markdown_text: str) -> list[tuple[str, str]]:
    """Split Markdown text into (heading_breadcrumb, section_text) blocks on ## / ###."""
    normalized = unicodedata.normalize("NFC", markdown_text).strip()
    if not normalized:
        return []

    lines = normalized.splitlines()
    sections: list[tuple[str, str]] = []
    in_code_block = False
    parent_h2 = ""
    current_heading = ""
    current_lines: list[str] = []

    def _flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_heading, body))

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if not (not in_code_block and stripped.endswith("```") and len(stripped) >= 6):
                in_code_block = not in_code_block
            current_lines.append(line)
            continue

        if not in_code_block:
            h_match = _HEADING_RE.match(stripped)
            if h_match:
                level = len(h_match.group(1))
                title = h_match.group(2).strip()
                if level == 2:
                    _flush()
                    parent_h2 = title
                    current_heading = title
                    current_lines = [line]
                    continue
                if level == 3:
                    _flush()
                    current_heading = f"{parent_h2} > {title}" if parent_h2 else title
                    header_prefix = f"## {parent_h2}\n{line}" if parent_h2 else line
                    current_lines = [header_prefix]
                    continue

        current_lines.append(line)

    _flush()
    return sections


def select_relevant_rulebook_sections(
    question: str,
    rulebook_text: str,
    top_k: int = DEFAULT_LINKING_TOP_K_RULES,
    max_chars: int = DEFAULT_LINKING_RULEBOOK_MAX_CHARS,
) -> str:
    """Select top-k rulebook Markdown sections via data-agnostic lexical overlap.

    Used as a zero-embedding fallback when ``SemanticVectorIndexer`` indexes columns only
    (``index_rulebook=False``). Scores ``##`` / ``###`` sections by normalized unigram and
    bigram overlap with ``question``, falling back to the leading core section when no
    section overlaps.
    """
    if not rulebook_text or not rulebook_text.strip() or top_k <= 0 or max_chars <= 0:
        return ""

    sections = _split_markdown_sections(rulebook_text)
    if not sections:
        return ""

    q_tokens = _extract_content_tokens(question)
    q_unigrams = set(q_tokens)
    q_bigrams = _make_bigrams(q_tokens)

    scored: list[tuple[float, int, str]] = []
    for idx, (heading, body) in enumerate(sections):
        if not q_unigrams:
            scored.append((0.0, idx, body))
            continue

        h_tokens = _extract_content_tokens(heading)
        b_tokens = _extract_content_tokens(body)
        h_uni = set(h_tokens)
        b_uni = set(b_tokens)
        h_bi = _make_bigrams(h_tokens)
        b_bi = _make_bigrams(b_tokens)

        raw_score = (
            2.5 * len(q_unigrams & h_uni)
            + 4.0 * len(q_bigrams & h_bi)
            + 1.0 * len(q_unigrams & b_uni)
            + 2.5 * len(q_bigrams & b_bi)
        )
        length_norm = 1.0 + 0.15 * math.log1p(max(len(b_tokens), 1))
        final_score = raw_score / length_norm if raw_score > 0.0 else 0.0
        scored.append((final_score, idx, body))

    positive = [item for item in scored if item[0] > 0.0]
    if positive:
        positive.sort(key=lambda item: (-item[0], item[1]))
        chosen = [body for _, _, body in positive[:top_k]]
    else:
        chosen = [sections[0][1]]

    assembled: list[str] = []
    remaining = max_chars
    for sec in chosen:
        if remaining <= 0:
            break
        sep_len = 2 if assembled else 0
        if len(sec) + sep_len <= remaining:
            assembled.append(sec)
            remaining -= len(sec) + sep_len
        elif not assembled:
            assembled.append(_truncate_text(sec, remaining))
            break
        else:
            avail = remaining - sep_len
            if avail >= 120:
                assembled.append(_truncate_text(sec, avail))
            break

    return "\n\n".join(assembled).strip()


def _get_suppressed_source_tables(
    processed_metadata: dict[str, Any] | None,
    raw_profile: dict[str, Any] | None,
    prefer_unified_views: bool,
) -> set[str]:
    """Identify constituent source tables superseded by a unified view in processed_metadata."""
    if not prefer_unified_views or not isinstance(raw_profile, dict):
        return set()

    raw_tables = raw_profile.get("tables")
    if not isinstance(raw_tables, dict):
        return set()

    present_tables: set[str] = set()
    if processed_metadata:
        for col_key in extract_column_dict(processed_metadata):
            if "." in col_key:
                present_tables.add(col_key.split(".", 1)[0])

    suppressed: set[str] = set()
    for table_name, table_info in raw_tables.items():
        if not isinstance(table_info, dict):
            continue
        if not table_info.get("is_unified_view", False):
            continue
        if present_tables and table_name not in present_tables:
            continue
        for src_tbl in table_info.get("source_tables") or ():
            if isinstance(src_tbl, str) and src_tbl and src_tbl != table_name:
                suppressed.add(src_tbl)
    return suppressed


def _query_value_indexer(
    value_indexer: Any,
    phrase: str,
    top_k: int,
) -> list[tuple[tuple[str, ...], str, float]]:
    """Query HybridValueIndexer (or compatible value indexer) into normalized match tuples."""
    if hasattr(value_indexer, "query_matches"):
        matches = value_indexer.query_matches(phrase, top_k=top_k)
        return [
            (
                tuple(m.col_keys) if getattr(m, "col_keys", None) else (m.col_key,),
                str(m.raw_val),
                float(m.score),
            )
            for m in matches
        ]
    if hasattr(value_indexer, "query_literal_with_scores"):
        scored = value_indexer.query_literal_with_scores(phrase, top_k=top_k)
        return [((str(col),), str(val), float(sc)) for col, val, sc in scored]
    return []


def _format_grounded_values_block(
    grounded_literals: list[dict[str, Any]],
    max_entries: int = DEFAULT_LINKING_MAX_GROUNDED_LITERALS,
) -> str:
    """Format deduplicated grounded DB values for prompt injection."""
    if not grounded_literals:
        return ""

    seen_pairs: set[tuple[str, str]] = set()
    lines: list[str] = []
    for item in grounded_literals:
        col = str(item.get("column", "")).strip()
        val = str(item.get("canonical_value", "")).strip()
        mention = str(item.get("mention", "")).strip()
        score = float(item.get("score", 0.0))
        if not col or not val:
            continue
        pair_key = (col, val)
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        if "." in col:
            tbl, cname = col.split(".", 1)
            col_disp = f'"{tbl}"."{cname}"'
        else:
            col_disp = f'"{col}"'

        val_escaped = val.replace("'", "''")
        lines.append(
            f"- {col_disp} = '{val_escaped}' (matched \"{mention}\", score={score:.2f})"
        )
        if len(lines) >= max_entries:
            break

    return "\n".join(lines)


class SchemaContextBuilder:
    """Constructs focused schema contexts and prefix-cached prompt variants."""

    def __init__(
        self,
        top_k_vector: int = DEFAULT_LINKING_TOP_K_VECTOR,
        top_k_value: int = DEFAULT_LINKING_TOP_K_VALUE,
        top_k_rules: int = DEFAULT_LINKING_TOP_K_RULES,
        top_k_readme: int = DEFAULT_LINKING_TOP_K_README,
        value_threshold: float = DEFAULT_LINKING_VALUE_THRESHOLD,
        quoted_threshold: float = DEFAULT_LINKING_QUOTED_THRESHOLD,
        small_db_max_cols: int = DEFAULT_SMALL_DB_MAX_COLS,
        enable_small_db_fast_path: bool = True,
        prefer_unified_views: bool = True,
    ) -> None:
        """Initialize SchemaContextBuilder with retrieval and fast-path settings."""
        self.top_k_vector = int(top_k_vector)
        self.top_k_value = int(top_k_value)
        self.top_k_rules = int(top_k_rules)
        self.top_k_readme = int(top_k_readme)
        self.value_threshold = float(value_threshold)
        self.quoted_threshold = float(quoted_threshold)
        self.small_db_max_cols = int(small_db_max_cols)
        self.enable_small_db_fast_path = bool(enable_small_db_fast_path)
        self.prefer_unified_views = bool(prefer_unified_views)

    def get_all_tables_and_columns(
        self,
        processed_metadata: dict[str, Any],
        raw_profile: dict[str, Any] | None = None,
        prefer_unified_views: bool | None = None,
    ) -> set[str]:
        """Extract all active 'table.column' keys, optionally hiding unified-view source tables."""
        use_unified = (
            self.prefer_unified_views
            if prefer_unified_views is None
            else bool(prefer_unified_views)
        )
        suppressed = _get_suppressed_source_tables(
            processed_metadata=processed_metadata,
            raw_profile=raw_profile,
            prefer_unified_views=use_unified,
        )
        col_dict = extract_column_dict(processed_metadata)
        cols: set[str] = set()
        for col_key in col_dict:
            if "." not in col_key:
                continue
            tbl = col_key.split(".", 1)[0]
            if tbl in suppressed:
                continue
            cols.add(col_key)
        return cols

    def retrieve_focused_context(
        self,
        question: str,
        value_indexer: Any,
        vector_indexer: Any,
        processed_metadata: dict[str, Any] | None = None,
        raw_profile: dict[str, Any] | None = None,
        top_k_vector: int | None = None,
        top_k_value: int | None = None,
    ) -> FocusedContext:
        """Retrieve focused schema columns, grounded literals, and vector hits for a question."""
        k_vec = self.top_k_vector if top_k_vector is None else int(top_k_vector)
        k_val = self.top_k_value if top_k_value is None else int(top_k_value)
        suppressed = _get_suppressed_source_tables(
            processed_metadata=processed_metadata,
            raw_profile=raw_profile,
            prefer_unified_views=self.prefer_unified_views,
        )

        focused_cols: set[str] = set()
        vector_hits: list[dict[str, Any]] = []
        grounded_map: dict[tuple[str, str, str], dict[str, Any]] = {}

        # 1. Semantic column retrieval via FAISS
        if vector_indexer is not None and question and question.strip():
            col_results = vector_indexer.search_columns(question, top_k=k_vec)
            for hit in col_results:
                col_key = hit.get("key")
                if not isinstance(col_key, str) or "." not in col_key:
                    continue
                tbl = col_key.split(".", 1)[0]
                if tbl in suppressed:
                    continue
                focused_cols.add(col_key)
                vector_hits.append(dict(hit))

        # 2. Single-pass value lookup for quoted phrases and filtered n-grams (sizes 4, 3, 2)
        if value_indexer is not None and question and question.strip():
            phrase_thresholds: dict[str, float] = {}

            for phrase in _QUOTED_PHRASE_RE.findall(question):
                p_clean = phrase.strip()
                if len(p_clean) < 2 or _PURE_NUMERIC_RE.match(p_clean):
                    continue
                phrase_thresholds[p_clean] = min(
                    phrase_thresholds.get(p_clean, self.quoted_threshold),
                    self.quoted_threshold,
                )

            raw_words = [
                w.strip(_EDGE_PUNCT_CHARS)
                for w in re.split(r"\s+", question.strip())
            ]
            words = [w for w in raw_words if w]
            n_words = len(words)
            for size in (4, 3, 2):
                for idx in range(max(0, n_words - size + 1)):
                    ngram = " ".join(words[idx : idx + size]).strip()
                    if len(ngram) < 2 or _PURE_NUMERIC_RE.match(ngram):
                        continue
                    norm_tokens = normalize_text(ngram).split()
                    content_tokens = [
                        t
                        for t in norm_tokens
                        if len(t) >= 2 and t not in _FUNCTION_STOPWORDS
                    ]
                    if not content_tokens:
                        continue
                    if ngram not in phrase_thresholds:
                        phrase_thresholds[ngram] = self.value_threshold

            for phrase, threshold in phrase_thresholds.items():
                matches = _query_value_indexer(value_indexer, phrase, top_k=k_val)
                for col_keys, raw_val, score in matches:
                    if score < threshold:
                        continue
                    active_cols = [
                        c
                        for c in col_keys
                        if "." in c and c.split(".", 1)[0] not in suppressed
                    ]
                    if not active_cols:
                        continue
                    focused_cols.update(active_cols)
                    primary_col = active_cols[0]
                    dedup_key = (phrase.casefold(), primary_col, raw_val)
                    rounded_score = round(float(score), 4)
                    existing = grounded_map.get(dedup_key)
                    if existing is None or rounded_score > existing["score"]:
                        grounded_map[dedup_key] = {
                            "mention": phrase,
                            "canonical_value": raw_val,
                            "column": primary_col,
                            "all_columns": active_cols,
                            "score": rounded_score,
                        }

        # 3. Lightweight 1-hop join seed between tables already present in focused_cols
        if focused_cols and (processed_metadata or raw_profile):
            focused_tables = {
                c.split(".", 1)[0] for c in focused_cols if "." in c
            }
            if len(focused_tables) >= 2:
                if processed_metadata:
                    col_dict = extract_column_dict(processed_metadata)
                    for col_key, meta in col_dict.items():
                        if "." not in col_key:
                            continue
                        src_tbl = col_key.split(".", 1)[0]
                        if src_tbl not in focused_tables or src_tbl in suppressed:
                            continue
                        for jc in meta.get("join_candidates") or ():
                            target = jc.get("target") if isinstance(jc, dict) else None
                            if not isinstance(target, str) or "." not in target:
                                continue
                            tgt_tbl = target.split(".", 1)[0]
                            if tgt_tbl in focused_tables and tgt_tbl not in suppressed:
                                focused_cols.add(col_key)
                                focused_cols.add(target)

                if isinstance(raw_profile, dict):
                    for j_item in raw_profile.get("undocumented_joins") or ():
                        if not isinstance(j_item, dict):
                            continue
                        c1 = j_item.get("col1")
                        c2 = j_item.get("col2")
                        if not (
                            isinstance(c1, str)
                            and isinstance(c2, str)
                            and "." in c1
                            and "." in c2
                        ):
                            continue
                        t1 = c1.split(".", 1)[0]
                        t2 = c2.split(".", 1)[0]
                        if (
                            t1 in focused_tables
                            and t2 in focused_tables
                            and t1 not in suppressed
                            and t2 not in suppressed
                        ):
                            focused_cols.add(c1)
                            focused_cols.add(c2)

        sorted_grounded = sorted(
            grounded_map.values(),
            key=lambda item: (-item["score"], item["column"], item["canonical_value"]),
        )
        seen_col_val: set[tuple[str, str]] = set()
        grounded_literals: list[dict[str, Any]] = []
        for item in sorted_grounded:
            pair = (item["column"], item["canonical_value"])
            if pair in seen_col_val:
                continue
            seen_col_val.add(pair)
            grounded_literals.append(item)
            if len(grounded_literals) >= DEFAULT_LINKING_MAX_GROUNDED_LITERALS:
                break

        return FocusedContext(
            focused_cols=focused_cols,
            grounded_literals=grounded_literals,
            vector_hits=vector_hits,
        )

    def get_focused_schema(
        self,
        question: str,
        value_indexer: Any,
        vector_indexer: Any,
        processed_metadata: dict[str, Any] | None = None,
        raw_profile: dict[str, Any] | None = None,
        top_k_vector: int | None = None,
        top_k_value: int | None = None,
    ) -> set[str]:
        """Return focused 'table.column' candidate keys for a question."""
        return self.retrieve_focused_context(
            question=question,
            value_indexer=value_indexer,
            vector_indexer=vector_indexer,
            processed_metadata=processed_metadata,
            raw_profile=raw_profile,
            top_k_vector=top_k_vector,
            top_k_value=top_k_value,
        ).focused_cols

    def build_variant_messages(
        self,
        question: str,
        schema_cols: set[str],
        profile_type: str,
        processed_metadata: dict[str, Any],
        raw_profile: dict[str, Any] | None = None,
        as_of_date: str | None = None,
        readme_notes: str = "",
        rulebook_context: str = "",
        grounded_literals: list[dict[str, Any]] | None = None,
        reprompt_warning: str = "",
        schema_in_system: bool = False,
    ) -> tuple[list[dict[str, str]], str]:
        """Build prefix-cache-friendly [system, user] messages and concatenated prompt string."""
        ddl_text = format_schema_ddl(
            schema_cols=schema_cols,
            profile_type=profile_type,
            processed_metadata=processed_metadata,
            raw_profile=raw_profile,
        )

        # Static system prefix (identical across all questions of a business)
        system_parts: list[str] = [
            _SYSTEM_BASE_INSTRUCTIONS,
            DATA_INSTRUCTION_SEPARATION_DIRECTIVE,
        ]
        if readme_notes and readme_notes.strip():
            system_parts.append(
                f"Business Conventions (from README):\n{readme_notes.strip()}"
            )
        if schema_in_system and ddl_text.strip():
            system_parts.append(f"SQLite Schema:\n{ddl_text.strip()}")

        system_content = "\n\n".join(system_parts)

        # Dynamic per-question user message
        user_parts: list[str] = []
        if not schema_in_system and ddl_text.strip():
            user_parts.append(f"SQLite Schema:\n{ddl_text.strip()}")

        grounded_block = _format_grounded_values_block(grounded_literals or [])
        if grounded_block:
            user_parts.append(f"Grounded DB Values:\n{grounded_block}")

        if rulebook_context and rulebook_context.strip():
            user_parts.append(
                f"Relevant Business Rules:\n{rulebook_context.strip()}"
            )

        if as_of_date is not None and str(as_of_date).strip():
            user_parts.append(f"As-of Date: {str(as_of_date).strip()}")

        user_parts.append(f"Question: {question.strip()}")

        if reprompt_warning and reprompt_warning.strip():
            user_parts.append(
                f"Correction Guidance:\n{reprompt_warning.strip()}"
            )

        user_content = "\n\n".join(user_parts)
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]
        formatted_prompt = f"{system_content}\n\n{user_content}"
        return messages, formatted_prompt

    @staticmethod
    def _vector_index_has_doc_type(vector_indexer: Any, doc_type: str) -> bool:
        """Return True unless vector_indexer exposes doc_map without any doc of doc_type."""
        if vector_indexer is None:
            return False
        doc_map = getattr(vector_indexer, "doc_map", None)
        if isinstance(doc_map, list):
            return any(
                isinstance(doc, dict) and doc.get("type") == doc_type
                for doc in doc_map
            )
        return True

    def _retrieve_rulebook_context(
        self,
        question: str,
        vector_indexer: Any,
        rulebook_text: str,
    ) -> str:
        """Retrieve relevant rulebook clauses via FAISS when indexed, else lexical fallback."""
        if (
            vector_indexer is not None
            and hasattr(vector_indexer, "search_rules")
            and self._vector_index_has_doc_type(vector_indexer, "rulebook")
        ):
            rule_hits = vector_indexer.search_rules(question, top_k=self.top_k_rules)
            chunks = [
                str(hit.get("content", "")).strip()
                for hit in rule_hits
                if hit.get("content")
            ]
            if chunks:
                return _truncate_text(
                    "\n\n".join(chunks),
                    DEFAULT_LINKING_RULEBOOK_MAX_CHARS,
                )

        if rulebook_text and rulebook_text.strip():
            return select_relevant_rulebook_sections(
                question=question,
                rulebook_text=rulebook_text,
                top_k=self.top_k_rules,
                max_chars=DEFAULT_LINKING_RULEBOOK_MAX_CHARS,
            )
        return ""

    def build_variants(
        self,
        question: str,
        processed_metadata: dict[str, Any],
        value_indexer: Any,
        vector_indexer: Any,
        raw_profile: dict[str, Any] | None = None,
        as_of_date: str | None = None,
        business_readme: str = "",
        rulebook_text: str = "",
        cases: str | list[str] | tuple[str, ...] | set[str] | None = None,
        enable_small_db_fast_path: bool | None = None,
    ) -> list[SchemaVariant]:
        """Construct context variants for Task-Aligned Schema Linking.

        Defaults to cases ``['c', 'e']``. When the database has at most
        ``small_db_max_cols`` active columns and ``cases`` resolves to ``{'c', 'e'}``
        with the fast path enabled, collapses both variants into a single ``case_e``
        variant using ``full_schema`` and ``maximal_profile`` to halve LLM calls.
        """
        case_keys = parse_case_spec(cases)
        full_schema = self.get_all_tables_and_columns(
            processed_metadata,
            raw_profile=raw_profile,
        )
        readme_notes = extract_readme_business_notes(business_readme)

        fast_path_on = (
            self.enable_small_db_fast_path
            if enable_small_db_fast_path is None
            else bool(enable_small_db_fast_path)
        )
        if (
            fast_path_on
            and 0 < len(full_schema) <= self.small_db_max_cols
            and set(case_keys) == {"c", "e"}
        ):
            fast_readme = readme_notes
            if (
                not fast_readme
                and vector_indexer is not None
                and hasattr(vector_indexer, "search_readme")
                and self._vector_index_has_doc_type(vector_indexer, "readme")
            ):
                readme_hits = vector_indexer.search_readme(
                    question, top_k=self.top_k_readme
                )
                chunks = [
                    str(hit.get("content", "")).strip()
                    for hit in readme_hits
                    if hit.get("content")
                ]
                if chunks:
                    fast_readme = _truncate_text(
                        "\n\n".join(chunks),
                        DEFAULT_LINKING_README_MAX_CHARS,
                    )
            focused_ctx = self.retrieve_focused_context(
                question=question,
                value_indexer=value_indexer,
                vector_indexer=None,
                processed_metadata=processed_metadata,
                raw_profile=raw_profile,
            )
            rule_ctx = self._retrieve_rulebook_context(
                question=question,
                vector_indexer=vector_indexer,
                rulebook_text=rulebook_text,
            )
            messages, formatted_prompt = self.build_variant_messages(
                question=question,
                schema_cols=full_schema,
                profile_type="maximal_profile",
                processed_metadata=processed_metadata,
                raw_profile=raw_profile,
                as_of_date=as_of_date,
                readme_notes=fast_readme,
                rulebook_context=rule_ctx,
                grounded_literals=focused_ctx.grounded_literals,
                schema_in_system=True,
            )
            return [
                SchemaVariant(
                    case_name="case_e",
                    schema_cols=set(full_schema),
                    profile_type="maximal_profile",
                    messages=messages,
                    formatted_prompt=formatted_prompt,
                    sme_context=fast_readme,
                    rulebook_context=rule_ctx,
                    grounded_literals=list(focused_ctx.grounded_literals),
                    extra_metadata={
                        "small_db_fast_path": True,
                        "schema_in_system": True,
                    },
                )
            ]

        need_focused = any(k in case_keys for k in ("a", "b", "e"))
        focused_ctx = FocusedContext(focused_cols=set())
        focused_schema: set[str] = set()
        if need_focused:
            focused_ctx = self.retrieve_focused_context(
                question=question,
                value_indexer=value_indexer,
                vector_indexer=vector_indexer,
                processed_metadata=processed_metadata,
                raw_profile=raw_profile,
            )
            focused_schema = set(focused_ctx.focused_cols) or set(full_schema)

        rule_ctx = ""
        if "e" in case_keys:
            rule_ctx = self._retrieve_rulebook_context(
                question=question,
                vector_indexer=vector_indexer,
                rulebook_text=rulebook_text,
            )

        # Fallback: if business_readme was not passed directly, check indexed README chunks
        case_e_readme = readme_notes
        if (
            "e" in case_keys
            and not case_e_readme
            and vector_indexer is not None
            and hasattr(vector_indexer, "search_readme")
            and self._vector_index_has_doc_type(vector_indexer, "readme")
        ):
            readme_hits = vector_indexer.search_readme(question, top_k=self.top_k_readme)
            chunks = [
                str(hit.get("content", "")).strip()
                for hit in readme_hits
                if hit.get("content")
            ]
            if chunks:
                case_e_readme = _truncate_text(
                    "\n\n".join(chunks),
                    DEFAULT_LINKING_README_MAX_CHARS,
                )

        variants: list[SchemaVariant] = []
        for key in case_keys:
            if key == "a":
                cols = set(focused_schema)
                prof = "minimal_profile"
                in_sys = False
                sme = ""
                rules = ""
                lits: list[dict[str, Any]] = []
            elif key == "b":
                cols = set(focused_schema)
                prof = "maximal_profile"
                in_sys = False
                sme = ""
                rules = ""
                lits = []
            elif key == "c":
                cols = set(full_schema)
                prof = "minimal_profile"
                in_sys = True
                sme = readme_notes
                rules = ""
                lits = []
            elif key == "d":
                cols = set(full_schema)
                prof = "maximal_profile"
                in_sys = True
                sme = readme_notes
                rules = ""
                lits = []
            else:  # key == "e"
                cols = set(focused_schema)
                prof = "maximal_profile"
                in_sys = False
                sme = case_e_readme
                rules = rule_ctx
                lits = list(focused_ctx.grounded_literals)

            messages, formatted_prompt = self.build_variant_messages(
                question=question,
                schema_cols=cols,
                profile_type=prof,
                processed_metadata=processed_metadata,
                raw_profile=raw_profile,
                as_of_date=as_of_date,
                readme_notes=sme,
                rulebook_context=rules,
                grounded_literals=lits,
                schema_in_system=in_sys,
            )
            variants.append(
                SchemaVariant(
                    case_name=f"case_{key}",
                    schema_cols=cols,
                    profile_type=prof,
                    messages=messages,
                    formatted_prompt=formatted_prompt,
                    sme_context=sme,
                    rulebook_context=rules,
                    grounded_literals=lits,
                    extra_metadata={
                        "small_db_fast_path": False,
                        "schema_in_system": in_sys,
                    },
                )
            )

        return variants

    def build_2_variants(
        self,
        question: str,
        processed_metadata: dict[str, Any],
        value_indexer: Any,
        vector_indexer: Any,
        raw_profile: dict[str, Any] | None = None,
        as_of_date: str | None = None,
        business_readme: str = "",
        rulebook_text: str = "",
        cases: str | list[str] | tuple[str, ...] | set[str] | None = None,
        enable_small_db_fast_path: bool | None = None,
    ) -> list[SchemaVariant]:
        """Compatibility alias for build_variants."""
        return self.build_variants(
            question=question,
            processed_metadata=processed_metadata,
            value_indexer=value_indexer,
            vector_indexer=vector_indexer,
            raw_profile=raw_profile,
            as_of_date=as_of_date,
            business_readme=business_readme,
            rulebook_text=rulebook_text,
            cases=cases,
            enable_small_db_fast_path=enable_small_db_fast_path,
        )

    def build_5_variants(
        self,
        question: str,
        processed_metadata: dict[str, Any],
        value_indexer: Any,
        vector_indexer: Any,
        raw_profile: dict[str, Any] | None = None,
        as_of_date: str | None = None,
        business_readme: str = "",
        rulebook_text: str = "",
        cases: str | list[str] | tuple[str, ...] | set[str] | None = None,
        enable_small_db_fast_path: bool | None = None,
    ) -> list[SchemaVariant]:
        """Compatibility alias for build_variants."""
        return self.build_variants(
            question=question,
            processed_metadata=processed_metadata,
            value_indexer=value_indexer,
            vector_indexer=vector_indexer,
            raw_profile=raw_profile,
            as_of_date=as_of_date,
            business_readme=business_readme,
            rulebook_text=rulebook_text,
            cases=cases,
            enable_small_db_fast_path=enable_small_db_fast_path,
        )


__all__ = [
    "FocusedContext",
    "SchemaContextBuilder",
    "SchemaVariant",
    "extract_readme_business_notes",
    "parse_case_spec",
    "select_relevant_rulebook_sections",
]
