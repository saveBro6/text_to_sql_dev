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
    DEFAULT_LINKING_UNQUOTED_MIN_LEN_RATIO,
    DEFAULT_LINKING_UNQUOTED_MIN_VALUE_LEN,
    DEFAULT_LINKING_VALUE_THRESHOLD,
    DEFAULT_SCHEMA_LINKING_CASES,
    DEFAULT_SMALL_DB_MAX_COLS,
    SCHEMA_LINKING_SYSTEM_PROMPT,
    VALID_SCHEMA_LINKING_CASES,
)
from zaic_2026_datamate.profiling.value_indexer import normalize_text
from zaic_2026_datamate.schema_linking.ddl_formatter import (
    extract_column_dict,
    format_schema_ddl,
)

_QUOTED_PHRASE_RE: re.Pattern[str] = re.compile(r"['\"]([^'\"]+)['\"]")
_EDGE_PUNCT_CHARS: str = ".,?!:;()[]{}'\"`~@#$%^&*+=/\\|<>"
_TEMPORAL_CORE_PATTERN: str = (
    r"(?:"
    r"(?:ngay|tuan|thang|quy|nam)\s+\d{1,4}"
    r"(?:\s+(?:thang|nam)\s+\d{1,4}|\s+\d{1,4}){0,2}"
    r"|q\s+[1-4](?:\s+nam)?\s+\d{4}"
    r"|(?:hom\s+(?:nay|qua|kia))"
    r"|(?:(?:ngay|tuan|thang|quy|nam)\s+(?:nay|truoc|sau|qua|ngoai|toi))"
    r"|\d{1,4}(?:\s+\d{1,4}){1,2}"
    r")"
)
_PURE_TEMPORAL_PHRASE_RE: re.Pattern[str] = re.compile(
    rf"^(?:(?:tu|den|trong|cua|vao|cho|het)\s+)?{_TEMPORAL_CORE_PATTERN}$"
)
_TEMPORAL_SPAN_RE: re.Pattern[str] = re.compile(rf"\b{_TEMPORAL_CORE_PATTERN}\b")
_TEMPORAL_LEADING_PREPS: frozenset[str] = frozenset({
    "tu",
    "den",
    "trong",
    "cua",
    "vao",
    "cho",
    "het",
})
_SCHEMA_LISTING_HEADING_ROOTS: frozenset[str] = frozenset({
    "file",
    "tep",
    "cot",
    "bang",
})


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
    description: str = ""
    sme_context: str = ""
    rulebook_context: str = ""
    grounded_literals: list[dict[str, Any]] = field(default_factory=list)
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def _describe_variant_components(
    *,
    schema_scope: str,
    profile_type: str,
    readme: str,
    rulebook: str,
    rulebook_scope: str,
    grounded_literals: list[dict[str, Any]],
    profile_extras: tuple[str, ...] = (),
) -> str:
    """Join schema scope, profile mode/features, and non-empty context components with ', '."""
    parts: list[str] = [schema_scope, profile_type]
    parts.extend(profile_extras)
    if readme and readme.strip():
        parts.append("readme")
    if rulebook and rulebook.strip():
        parts.append(rulebook_scope)
    if _format_grounded_values_block(grounded_literals):
        parts.append("grounded_values")
    return ", ".join(parts)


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


def _has_alphabetic_chars(text: str) -> bool:
    """Return True if text contains at least one alphabetic character."""
    return any(ch.isalpha() for ch in text)


def _split_markdown_sections(
    markdown_text: str,
    *,
    include_h3: bool = False,
) -> tuple[str, list[tuple[str, str]]]:
    """Split Markdown text into `(preamble_text, [(heading_breadcrumb, section_text), ...])`."""
    normalized = unicodedata.normalize("NFC", markdown_text).strip()
    if not normalized:
        return "", []

    preamble_lines: list[str] = []
    sections: list[tuple[str, str]] = []
    in_code_block = False
    parent_h2 = ""
    current_heading: str | None = None
    current_lines: list[str] = []

    def _flush() -> None:
        if current_heading is None:
            return
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_heading, body))

    for line in normalized.splitlines():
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
            if stripped.startswith("##") and len(stripped) > 2 and stripped[2].isspace():
                _flush()
                title = stripped[2:].strip().rstrip("#").strip()
                parent_h2 = title
                current_heading = title
                current_lines = [line]
                continue
            if (
                include_h3
                and stripped.startswith("###")
                and len(stripped) > 3
                and stripped[3].isspace()
            ):
                _flush()
                title = stripped[3:].strip().rstrip("#").strip()
                current_heading = f"{parent_h2} > {title}" if parent_h2 else title
                header_prefix = f"## {parent_h2}\n{line}" if parent_h2 else line
                current_lines = [header_prefix]
                continue

        if current_heading is None:
            preamble_lines.append(line)
        else:
            current_lines.append(line)

    _flush()
    preamble_text = "\n".join(preamble_lines).strip()
    return preamble_text, sections


def extract_readme_business_notes(
    readme_text: str,
    max_chars: int = DEFAULT_LINKING_README_MAX_CHARS,
) -> str:
    """Extract business conventions and notes from README.md while stripping schema listings.

    Since Minimal/Maximal SQLite DDL profiles already document tables and column
    descriptions, this filter drops ``##`` sections whose leading heading token indicates
    file, column, or table listings while retaining overview lines and business conventions.
    """
    if not readme_text or not readme_text.strip() or max_chars <= 0:
        return ""

    preamble, md_sections = _split_markdown_sections(readme_text, include_h3=False)
    kept_blocks: list[str] = []

    if preamble:
        preamble_body = [
            ln
            for ln in preamble.splitlines()
            if ln.strip()
            and not (ln.strip().startswith("#") and len(ln.strip()) > 1 and ln.strip()[1].isspace())
        ]
        if preamble_body:
            kept_blocks.append("\n".join(preamble_body).strip())

    for heading_title, sec_text in md_sections:
        tokens = normalize_text(heading_title).split()
        if tokens and tokens[0] in _SCHEMA_LISTING_HEADING_ROOTS:
            continue
        kept_blocks.append(sec_text)

    if not kept_blocks:
        return ""

    joined = "\n\n".join(kept_blocks).strip()
    return _truncate_text(joined, max_chars)


def _tokenize_terms(text: str) -> list[str]:
    """Normalize text into lowercase alphanumeric tokens of length >= 2."""
    norm = normalize_text(text)
    if not norm:
        return []
    return [tok for tok in norm.split() if len(tok) >= 2]


def _make_bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    """Build contiguous token bigrams from a token list."""
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def select_relevant_rulebook_sections(
    question: str,
    rulebook_text: str,
    top_k: int = DEFAULT_LINKING_TOP_K_RULES,
    max_chars: int = DEFAULT_LINKING_RULEBOOK_MAX_CHARS,
) -> str:
    """Select top-k rulebook Markdown sections via smoothed corpus-IDF lexical scoring.

    Used as a zero-embedding fallback when ``SemanticVectorIndexer`` indexes columns only
    (``index_rulebook=False``). Automatically down-weights ubiquitous terms across sections
    via smoothed IDF without any hardcoded stopword list, falling back to the leading
    section when no section overlaps.
    """
    if not rulebook_text or not rulebook_text.strip() or top_k <= 0 or max_chars <= 0:
        return ""

    preamble, md_sections = _split_markdown_sections(rulebook_text, include_h3=True)
    sections: list[tuple[str, str]] = []
    if preamble:
        sections.append(("", preamble))
    sections.extend(md_sections)
    if not sections:
        return ""

    q_tokens = _tokenize_terms(question)
    q_unigrams = set(q_tokens)
    q_bigrams = _make_bigrams(q_tokens)

    tokenized_sections: list[tuple[list[str], list[str], str]] = []
    doc_freq: dict[str, int] = {}
    for heading, body in sections:
        h_tokens = _tokenize_terms(heading)
        b_tokens = _tokenize_terms(body)
        tokenized_sections.append((h_tokens, b_tokens, body))
        for tok in set(h_tokens) | set(b_tokens):
            doc_freq[tok] = doc_freq.get(tok, 0) + 1

    n_sections = len(tokenized_sections)

    def _idf(token: str) -> float:
        df = doc_freq.get(token, 0)
        return math.log((n_sections + 1.0) / (df + 0.5)) + 0.1

    scored: list[tuple[float, int, str]] = []
    for idx, (h_tokens, b_tokens, body) in enumerate(tokenized_sections):
        if not q_unigrams:
            scored.append((0.0, idx, body))
            continue

        h_uni = set(h_tokens)
        b_uni = set(b_tokens)
        h_bi = _make_bigrams(h_tokens)
        b_bi = _make_bigrams(b_tokens)

        raw_score = (
            2.0 * sum(_idf(t) for t in (q_unigrams & h_uni))
            + 1.5 * sum(_idf(a) + _idf(b) for a, b in (q_bigrams & h_bi))
            + 1.0 * sum(_idf(t) for t in (q_unigrams & b_uni))
            + 1.5 * sum(_idf(a) + _idf(b) for a, b in (q_bigrams & b_bi))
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
            f'- {col_disp} = \'{val_escaped}\' (khớp "{mention}", score={score:.2f})'
        )
        if len(lines) >= max_entries:
            break

    return "\n".join(lines)


def _passes_unquoted_length_guard(
    phrase: str,
    raw_val: str,
    min_value_len: int = DEFAULT_LINKING_UNQUOTED_MIN_VALUE_LEN,
    min_len_ratio: float = DEFAULT_LINKING_UNQUOTED_MIN_LEN_RATIO,
) -> bool:
    """Reject short partial-subset matches on unquoted n-grams."""
    q_norm = normalize_text(phrase)
    t_norm = normalize_text(raw_val)
    if not q_norm or len(t_norm) < min_value_len:
        return False
    return (len(t_norm) / len(q_norm)) >= min_len_ratio


def _is_pure_temporal_phrase(phrase: str) -> bool:
    """Return True if an unquoted n-gram is solely a temporal expression.

    Prevents date/month/quarter/relative time expressions from matching noisy
    substring labels in non-date text columns via HybridValueIndexer, while
    leaving explicit quoted mentions and entity phrases containing dates intact.
    """
    norm = normalize_text(phrase)
    if not norm:
        return False
    return bool(_PURE_TEMPORAL_PHRASE_RE.fullmatch(norm))


def _passes_unquoted_temporal_guard(phrase: str, raw_val: str) -> bool:
    """Reject unquoted matches driven solely by a shared temporal sub-span.

    When an unquoted n-gram overlaps a temporal phrase (e.g. ``thu tháng 4/2026``),
    the non-temporal tokens of the n-gram must still meaningfully overlap the
    non-temporal tokens of the matched DB value. Non-temporal phrases pass immediately.
    """
    q_norm = normalize_text(phrase)
    if not q_norm or not _TEMPORAL_SPAN_RE.search(q_norm):
        return True

    t_norm = normalize_text(raw_val)
    q_rem_tokens = [
        tok
        for tok in _TEMPORAL_SPAN_RE.sub(" ", q_norm).split()
        if tok not in _TEMPORAL_LEADING_PREPS
    ]
    t_rem_tokens = [
        tok
        for tok in _TEMPORAL_SPAN_RE.sub(" ", t_norm).split()
        if tok not in _TEMPORAL_LEADING_PREPS
    ]
    if not q_rem_tokens or not t_rem_tokens:
        return False

    q_set = set(q_rem_tokens)
    t_set = set(t_rem_tokens)
    overlap = q_set & t_set
    return len(overlap) >= math.ceil(len(q_set) / 2)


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
        unquoted_min_value_len: int = DEFAULT_LINKING_UNQUOTED_MIN_VALUE_LEN,
        unquoted_min_len_ratio: float = DEFAULT_LINKING_UNQUOTED_MIN_LEN_RATIO,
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
        self.unquoted_min_value_len = int(unquoted_min_value_len)
        self.unquoted_min_len_ratio = float(unquoted_min_len_ratio)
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

        # 2. Value lookup: explicit quoted phrases + guarded non-overlapping n-grams (4, 3, 2)
        if value_indexer is not None and question and question.strip():
            def _record_match(
                mention: str,
                active_cols: list[str],
                raw_val: str,
                score: float,
            ) -> None:
                focused_cols.update(active_cols)
                primary_col = active_cols[0]
                dedup_key = (mention.casefold(), primary_col, raw_val)
                rounded_score = round(float(score), 4)
                existing = grounded_map.get(dedup_key)
                if existing is None or rounded_score > existing["score"]:
                    grounded_map[dedup_key] = {
                        "mention": mention,
                        "canonical_value": raw_val,
                        "column": primary_col,
                        "all_columns": active_cols,
                        "score": rounded_score,
                    }

            # 2a. Explicit quoted phrases (exempt from unquoted length guard & span suppression)
            seen_quoted: set[str] = set()
            for phrase in _QUOTED_PHRASE_RE.findall(question):
                p_clean = phrase.strip()
                if len(p_clean) < 2 or not _has_alphabetic_chars(p_clean):
                    continue
                p_key = p_clean.casefold()
                if p_key in seen_quoted:
                    continue
                seen_quoted.add(p_key)
                for col_keys, raw_val, score in _query_value_indexer(
                    value_indexer, p_clean, top_k=k_val
                ):
                    if score < self.quoted_threshold:
                        continue
                    active_cols = [
                        c
                        for c in col_keys
                        if "." in c and c.split(".", 1)[0] not in suppressed
                    ]
                    if active_cols:
                        _record_match(p_clean, active_cols, raw_val, score)

            # 2b. Unquoted n-grams with length coverage guard and greedy span suppression
            raw_words = [
                w.strip(_EDGE_PUNCT_CHARS)
                for w in re.split(r"\s+", question.strip())
            ]
            words = [w for w in raw_words if w]
            n_words = len(words)
            query_cache: dict[str, list[tuple[tuple[str, ...], str, float]]] = {}
            unquoted_candidates: list[
                tuple[float, int, int, str, list[str], str]
            ] = []

            for size in (4, 3, 2):
                for idx in range(max(0, n_words - size + 1)):
                    ngram = " ".join(words[idx : idx + size]).strip()
                    if len(ngram) < 2 or not _has_alphabetic_chars(ngram):
                        continue
                    if _is_pure_temporal_phrase(ngram):
                        continue
                    if ngram.casefold() in seen_quoted:
                        continue
                    if ngram not in query_cache:
                        query_cache[ngram] = _query_value_indexer(
                            value_indexer, ngram, top_k=k_val
                        )
                    for col_keys, raw_val, score in query_cache[ngram]:
                        if score < self.value_threshold:
                            continue
                        if not _passes_unquoted_length_guard(
                            ngram,
                            raw_val,
                            min_value_len=self.unquoted_min_value_len,
                            min_len_ratio=self.unquoted_min_len_ratio,
                        ):
                            continue
                        if not _passes_unquoted_temporal_guard(ngram, raw_val):
                            continue
                        active_cols = [
                            c
                            for c in col_keys
                            if "." in c and c.split(".", 1)[0] not in suppressed
                        ]
                        if active_cols:
                            unquoted_candidates.append(
                                (float(score), idx, idx + size, ngram, active_cols, raw_val)
                            )

            unquoted_candidates.sort(
                key=lambda item: (-item[0], -(item[2] - item[1]), item[1], item[2])
            )
            accepted_spans: list[tuple[int, int]] = []
            for score, start_idx, end_idx, ngram, active_cols, raw_val in unquoted_candidates:
                is_shadowed = any(
                    (acc_s, acc_e) != (start_idx, end_idx)
                    and start_idx < acc_e
                    and acc_s < end_idx
                    for acc_s, acc_e in accepted_spans
                )
                if is_shadowed:
                    continue
                if (start_idx, end_idx) not in accepted_spans:
                    accepted_spans.append((start_idx, end_idx))
                _record_match(ngram, active_cols, raw_val, score)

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
        rulebook_in_system: bool = False,
    ) -> tuple[list[dict[str, str]], str]:
        """Build prefix-cache-friendly [system, user] messages and concatenated prompt string."""
        ddl_text = format_schema_ddl(
            schema_cols=schema_cols,
            profile_type=profile_type,
            processed_metadata=processed_metadata,
            raw_profile=raw_profile,
        )

        # Static system prefix (split-level rulebook first, then per-business README and DDL)
        system_parts: list[str] = [
            SCHEMA_LINKING_SYSTEM_PROMPT,
            DATA_INSTRUCTION_SEPARATION_DIRECTIVE,
        ]
        if rulebook_in_system and rulebook_context and rulebook_context.strip():
            system_parts.append(
                f"Quy tắc nghiệp vụ (Rulebook):\n{rulebook_context.strip()}"
            )
        if readme_notes and readme_notes.strip():
            system_parts.append(
                f"Quy ước nghiệp vụ (từ README):\n{readme_notes.strip()}"
            )
        if schema_in_system and ddl_text.strip():
            system_parts.append(f"Lược đồ SQLite DDL:\n{ddl_text.strip()}")

        system_content = "\n\n".join(system_parts)

        # Dynamic per-question user message
        user_parts: list[str] = []
        if not schema_in_system and ddl_text.strip():
            user_parts.append(f"Lược đồ SQLite DDL:\n{ddl_text.strip()}")

        grounded_block = _format_grounded_values_block(grounded_literals or [])
        if grounded_block:
            user_parts.append(f"Giá trị khớp trong CSDL:\n{grounded_block}")

        if not rulebook_in_system and rulebook_context and rulebook_context.strip():
            user_parts.append(
                f"Quy tắc nghiệp vụ liên quan:\n{rulebook_context.strip()}"
            )

        if as_of_date is not None and str(as_of_date).strip():
            user_parts.append(f"Ngày tham chiếu (as_of_date): {str(as_of_date).strip()}")

        user_parts.append(f"Câu hỏi: {question.strip()}")

        if reprompt_warning and reprompt_warning.strip():
            user_parts.append(
                f"Hướng dẫn chỉnh sửa:\n{reprompt_warning.strip()}"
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

    def _retrieve_readme_context(
        self,
        question: str,
        vector_indexer: Any,
        readme_notes: str,
    ) -> str:
        """Return filtered README notes, falling back to indexed README chunks when empty."""
        if readme_notes:
            return readme_notes
        if (
            vector_indexer is not None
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
                return _truncate_text(
                    "\n\n".join(chunks),
                    DEFAULT_LINKING_README_MAX_CHARS,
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
            fast_readme = self._retrieve_readme_context(
                question=question,
                vector_indexer=vector_indexer,
                readme_notes=readme_notes,
            )
            focused_ctx = self.retrieve_focused_context(
                question=question,
                value_indexer=value_indexer,
                vector_indexer=None,
                processed_metadata=processed_metadata,
                raw_profile=raw_profile,
            )
            full_rulebook = (rulebook_text or "").strip()
            if full_rulebook:
                rule_ctx = full_rulebook
                rulebook_in_sys = True
                rulebook_scope = "full_rulebook"
            else:
                rule_ctx = self._retrieve_rulebook_context(
                    question=question,
                    vector_indexer=vector_indexer,
                    rulebook_text="",
                )
                rulebook_in_sys = False
                rulebook_scope = "rulebook_top_k"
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
                rulebook_in_system=rulebook_in_sys,
            )
            description = _describe_variant_components(
                schema_scope="full_schema",
                profile_type="maximal_profile",
                readme=fast_readme,
                rulebook=rule_ctx,
                rulebook_scope=rulebook_scope,
                grounded_literals=focused_ctx.grounded_literals,
            )
            return [
                SchemaVariant(
                    case_name="case_e",
                    schema_cols=set(full_schema),
                    profile_type="maximal_profile",
                    messages=messages,
                    formatted_prompt=formatted_prompt,
                    description=description,
                    sme_context=fast_readme,
                    rulebook_context=rule_ctx,
                    grounded_literals=list(focused_ctx.grounded_literals),
                    extra_metadata={
                        "small_db_fast_path": True,
                        "schema_in_system": True,
                        "rulebook_in_system": rulebook_in_sys,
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
        case_e_readme = readme_notes
        if "e" in case_keys:
            rule_ctx = self._retrieve_rulebook_context(
                question=question,
                vector_indexer=vector_indexer,
                rulebook_text=rulebook_text,
            )
            case_e_readme = self._retrieve_readme_context(
                question=question,
                vector_indexer=vector_indexer,
                readme_notes=readme_notes,
            )

        variants: list[SchemaVariant] = []
        for key in case_keys:
            if key == "a":
                schema_scope = "focused_schema"
                cols = set(focused_schema)
                prof = "minimal_profile"
                in_sys = False
                sme = ""
                rules = ""
                lits: list[dict[str, Any]] = []
            elif key == "b":
                schema_scope = "focused_schema"
                cols = set(focused_schema)
                prof = "maximal_profile"
                in_sys = False
                sme = ""
                rules = ""
                lits = []
            elif key == "c":
                schema_scope = "full_schema"
                cols = set(full_schema)
                prof = "minimal_profile"
                in_sys = True
                sme = readme_notes
                rules = ""
                lits = []
            elif key == "d":
                schema_scope = "full_schema"
                cols = set(full_schema)
                prof = "maximal_profile"
                in_sys = True
                sme = readme_notes
                rules = ""
                lits = []
            else:  # key == "e"
                schema_scope = "focused_schema"
                cols = set(focused_schema)
                prof = "maximal_profile"
                in_sys = False
                sme = case_e_readme
                rules = rule_ctx
                lits = list(focused_ctx.grounded_literals)

            profile_extras = (
                ("top_5_values", "status_distinct_values")
                if prof == "minimal_profile"
                else ()
            )
            description = _describe_variant_components(
                schema_scope=schema_scope,
                profile_type=prof,
                readme=sme,
                rulebook=rules,
                rulebook_scope="rulebook_top_k",
                grounded_literals=lits,
                profile_extras=profile_extras,
            )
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
                rulebook_in_system=False,
            )
            variants.append(
                SchemaVariant(
                    case_name=f"case_{key}",
                    schema_cols=cols,
                    profile_type=prof,
                    messages=messages,
                    formatted_prompt=formatted_prompt,
                    description=description,
                    sme_context=sme,
                    rulebook_context=rules,
                    grounded_literals=lits,
                    extra_metadata={
                        "small_db_fast_path": False,
                        "schema_in_system": in_sys,
                        "rulebook_in_system": False,
                    },
                )
            )

        return variants


__all__ = [
    "FocusedContext",
    "SchemaContextBuilder",
    "SchemaVariant",
    "extract_readme_business_notes",
    "parse_case_spec",
    "select_relevant_rulebook_sections",
]
