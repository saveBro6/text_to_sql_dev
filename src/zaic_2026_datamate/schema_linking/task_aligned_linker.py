"""Task-Aligned Schema Linking with batched wave execution and metadata-first key closure.

Executes compact SQLite DDL prompt variants (defaulting to Case c + Case e, or a single
Case e fast path for small databases), harvests columns and filter literals via SQL AST
parsing, detects both column and canonical-value mismatches via HybridValueIndexer with
batched cross-question retry waves, and preserves join keys via metadata-first PK/FK
detection and 1-hop bridge table closure.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from zaic_2026_datamate.constants import (
    DEFAULT_JOIN_CONTAINMENT_THRESHOLD,
    DEFAULT_LINKING_LITERAL_MISMATCH_THRESHOLD,
    DEFAULT_LINKING_MAX_RETRIES,
    DEFAULT_LINKING_MAX_TOKENS,
    DEFAULT_LINKING_SEED,
    DEFAULT_LINKING_VALUE_MISMATCH_THRESHOLD,
    SCHEMA_LINKING_JSON_COLUMN_SYSTEM_PROMPT,
    SCHEMA_LINKING_RETRY_COLUMN_MISMATCH_TEMPLATE,
    SCHEMA_LINKING_RETRY_GUIDANCE_TEMPLATE,
    SCHEMA_LINKING_RETRY_VALUE_MISMATCH_TEMPLATE,
    STATUS_ENUM_MAX_DISTINCT,
    STATUS_NAME_OR_SUMMARY_REGEX,
    STATUS_VALUE_MIN_HITS,
    STATUS_VALUE_REGEX,
)
from zaic_2026_datamate.grammar_builder import (
    build_column_selection_json_schema,
    build_draft_sql_grammar,
    extract_schema_identifiers,
)
from zaic_2026_datamate.profiling.profile_manager import (
    ProfilingResult,
    _write_json_atomic,
)
from zaic_2026_datamate.profiling.value_indexer import normalize_text
from zaic_2026_datamate.schema_linking.ast_parser import SQLASTExtractor
from zaic_2026_datamate.schema_linking.context_builder import (
    SchemaContextBuilder,
    SchemaVariant,
    _get_suppressed_source_tables,
    _query_value_indexer,
)
from zaic_2026_datamate.schema_linking.ddl_formatter import (
    extract_column_dict,
    format_schema_ddl,
)
from zaic_2026_datamate.schema_linking.post_processor import (
    SchemaPostProcessor,
    clean_candidate_field,
    normalize_identifier,
)

logger = logging.getLogger(__name__)

_SAFE_FILENAME_RE: re.Pattern[str] = re.compile(r"[^A-Za-z0-9._-]+")
_UNIQUE_KEY_ALLOWED_FORMATS: frozenset[str] = frozenset({
    "FIXED_CODE",
    "INTEGER",
    "STRING",
})
_DEFAULT_STOP_TOKENS: list[str] = ["<|im_end|>", "<|endoftext|>", "\n\n\n"]


def _is_literal_grounded_in_question(literal: str, question: str) -> bool:
    """Return True if a SQL literal has lexical grounding in the user question."""
    if not question or not question.strip():
        return True
    l_norm = normalize_text(literal)
    q_norm = normalize_text(question)
    if not l_norm or not q_norm:
        return False
    if f" {l_norm} " in f" {q_norm} ":
        return True
    l_tokens = set(l_norm.split())
    q_tokens = set(q_norm.split())
    if len(l_tokens) >= 2:
        overlap = l_tokens & q_tokens
        if len(overlap) >= math.ceil(len(l_tokens) / 2) and any(
            len(tok) >= 3 for tok in overlap
        ):
            return True
    return False


@dataclass
class VariantExecutionTrace:
    """Execution trace for a single context variant."""

    case_name: str
    profile_type: str
    initial_sql: str
    final_sql: str
    retry_count: int
    fields_harvested: set[str]
    literals_extracted: set[str]
    mismatches_detected: list[tuple[str, list[str]]] = field(default_factory=list)


@dataclass
class SchemaLinkingResult:
    """Consolidated result of Task-Aligned Schema Linking for one question."""

    final_linked_schema: set[str]
    canonical_schema: set[str] = field(default_factory=set)
    variant_traces: list[VariantExecutionTrace] = field(default_factory=list)
    total_retries: int = 0
    all_harvested_fields: set[str] = field(default_factory=set)
    preserved_keys: set[str] = field(default_factory=set)
    grounded_literals: list[dict[str, Any]] = field(default_factory=list)
    llm_calls: int = 0
    small_db_fast_path: bool = False

    def format_for_sql_generation(
        self,
        processed_metadata: dict[str, Any],
        raw_profile: dict[str, Any] | None = None,
    ) -> str:
        """Format linked schema and grounded literals into SQLite DDL for SQL generation."""
        return SchemaPostProcessor.format_for_sql_generation(
            self.final_linked_schema,
            processed_metadata,
            raw_profile=raw_profile,
            grounded_literals=self.grounded_literals,
        )

    def to_dict(
        self,
        question: str | None = None,
        question_id: str | None = None,
        as_of_date: str | None = None,
    ) -> dict[str, Any]:
        """Serialize linking result into a JSON-compatible dictionary."""
        data: dict[str, Any] = {
            "final_linked_schema": sorted(self.final_linked_schema),
            "canonical_schema": sorted(self.canonical_schema),
            "preserved_keys": sorted(self.preserved_keys),
            "grounded_literals": self.grounded_literals,
            "total_retries": self.total_retries,
            "llm_calls": self.llm_calls,
            "small_db_fast_path": self.small_db_fast_path,
            "variant_traces": [
                {
                    "case_name": t.case_name,
                    "profile_type": t.profile_type,
                    "retry_count": t.retry_count,
                    "fields": sorted(t.fields_harvested),
                    "literals": sorted(t.literals_extracted),
                    "mismatches": t.mismatches_detected,
                    "initial_sql": t.initial_sql,
                    "final_sql": t.final_sql,
                }
                for t in self.variant_traces
            ],
        }
        if question is not None:
            data["question"] = question
        if question_id is not None:
            data["question_id"] = question_id
        if as_of_date is not None:
            data["as_of_date"] = as_of_date
        return data


class TaskAlignedSchemaLinker:
    """Orchestrates Task-Aligned Schema Linking with batched wave inference."""

    def __init__(
        self,
        llm_engine: Any,
        ast_parser: SQLASTExtractor | None = None,
        context_builder: SchemaContextBuilder | None = None,
        max_retries: int = DEFAULT_LINKING_MAX_RETRIES,
        max_tokens: int = DEFAULT_LINKING_MAX_TOKENS,
        seed: int = DEFAULT_LINKING_SEED,
        literal_mismatch_threshold: float = DEFAULT_LINKING_LITERAL_MISMATCH_THRESHOLD,
        value_mismatch_threshold: float = DEFAULT_LINKING_VALUE_MISMATCH_THRESHOLD,
        use_structured_grammar: bool = True,
        allow_quoted_alias: bool = False,
        enable_json_column_channel: bool = False,
    ) -> None:
        """Initialize TaskAlignedSchemaLinker with deterministic decoding parameters."""
        self.llm_engine = llm_engine
        self.ast_parser = ast_parser or SQLASTExtractor()
        self.context_builder = context_builder or SchemaContextBuilder()
        self.max_retries = int(max_retries)
        self.max_tokens = int(max_tokens)
        self.seed = int(seed)
        self.literal_mismatch_threshold = float(literal_mismatch_threshold)
        self.value_mismatch_threshold = float(value_mismatch_threshold)
        self.use_structured_grammar = bool(use_structured_grammar)
        self.allow_quoted_alias = bool(allow_quoted_alias)
        self.enable_json_column_channel = bool(enable_json_column_channel)

    @staticmethod
    def is_candidate_key_column(col_name: str, table_name: str = "") -> bool:
        """Generic language-level fallback for identifying ID or code key columns.

        Matches only generic identifier prefixes/suffixes (id, code, ma/mã) without
        any dataset-specific column names.
        """
        c_clean = col_name.strip().lstrip("\ufeff")
        if not c_clean:
            return False

        c_lower = c_clean.lower()
        c_norm = normalize_identifier(c_clean)
        tbl_norm = normalize_identifier(table_name) if table_name else ""
        tbl_base = tbl_norm.rstrip("s") if tbl_norm else ""

        if c_lower.startswith(("mã ", "mã_", "ma_", "ma ", "mã-", "ma-")):
            return True

        direct_keys = {"id", "code"}
        if tbl_norm:
            direct_keys.update({
                f"{tbl_norm}id",
                f"id{tbl_norm}",
                f"ma{tbl_norm}",
                f"code{tbl_norm}",
            })
        if tbl_base:
            direct_keys.update({
                f"{tbl_base}id",
                f"{tbl_base}code",
            })
        if c_norm in direct_keys:
            return True

        return (
            c_lower.endswith(("_id", "_code", "-id", "-code", " id", " code", " mã"))
            or c_lower.startswith(("id_", "code_", "id-", "code-", "id ", "code "))
            or c_clean.endswith(("ID", "Id", "Code", "CODE"))
            or c_clean.startswith(("ID", "Id", "Code", "CODE"))
        )

    @staticmethod
    def deduplicate_grounded_literals(
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Deduplicate grounded literals by (mention, column, canonical_value), keeping highest score."""
        best: dict[tuple[str, str, str], dict[str, Any]] = {}
        for item in candidates:
            mention = str(item.get("mention", "")).strip()
            column = str(item.get("column", "")).strip()
            canonical = str(item.get("canonical_value", "")).strip()
            if not mention or not column or not canonical:
                continue
            key = (mention.casefold(), column, canonical)
            score = round(float(item.get("score", 0.0)), 4)
            all_cols_raw = item.get("all_columns")
            all_cols = (
                list(dict.fromkeys(str(c) for c in all_cols_raw if c))
                if isinstance(all_cols_raw, (list, tuple))
                else [column]
            )
            normalized_item = {
                "mention": mention,
                "canonical_value": canonical,
                "column": column,
                "all_columns": all_cols,
                "score": score,
            }
            existing = best.get(key)
            if existing is None or score > existing["score"]:
                best[key] = normalized_item

        return sorted(
            best.values(),
            key=lambda x: (-x["score"], x["column"], x["canonical_value"]),
        )

    def _collect_join_edges(
        self,
        col_dict: dict[str, dict[str, Any]],
        raw_profile: dict[str, Any] | None,
        suppressed_tables: set[str],
        referenced_tables: set[str],
    ) -> list[tuple[str, str, float]]:
        """Gather unique valid join edges from processed_metadata and raw_profile."""
        edges_map: dict[tuple[str, str], float] = {}

        def _add_edge(c1: str, c2: str, containment: float) -> None:
            if "." not in c1 or "." not in c2:
                return
            t1 = c1.split(".", 1)[0]
            t2 = c2.split(".", 1)[0]
            if t1 == t2:
                return
            if (t1 in suppressed_tables and t1 not in referenced_tables) or (
                t2 in suppressed_tables and t2 not in referenced_tables
            ):
                return
            pair = (c1, c2) if c1 <= c2 else (c2, c1)
            prev = edges_map.get(pair)
            if prev is None or containment > prev:
                edges_map[pair] = containment

        for col_key, meta in col_dict.items():
            if not isinstance(meta, dict):
                continue
            for jc in meta.get("join_candidates") or ():
                if not isinstance(jc, dict):
                    continue
                target = jc.get("target")
                if not isinstance(target, str):
                    continue
                raw_cont = jc.get("containment")
                cont = 1.0 if raw_cont is None else float(raw_cont)
                if raw_cont is None or cont >= DEFAULT_JOIN_CONTAINMENT_THRESHOLD:
                    _add_edge(col_key, target, cont)

        if isinstance(raw_profile, dict):
            for join_item in raw_profile.get("undocumented_joins") or ():
                if not isinstance(join_item, dict):
                    continue
                c1 = join_item.get("col1")
                c2 = join_item.get("col2")
                if not (isinstance(c1, str) and isinstance(c2, str)):
                    continue
                raw_cont = join_item.get("containment")
                if raw_cont is None:
                    raw_cont = join_item.get("resemblance")
                cont = 1.0 if raw_cont is None else float(raw_cont)
                if raw_cont is None or cont >= DEFAULT_JOIN_CONTAINMENT_THRESHOLD:
                    _add_edge(c1, c2, cont)

        return [(c1, c2, cont) for (c1, c2), cont in edges_map.items()]

    @staticmethod
    def is_status_column(
        col_name: str,
        col_meta: dict[str, Any],
        raw_col_meta: dict[str, Any] | None = None,
    ) -> bool:
        """Detect low-cardinality transaction status columns using value-based and semantic signals."""
        raw_meta = raw_col_meta if isinstance(raw_col_meta, dict) else {}
        data_format = str(
            col_meta.get("data_format") or raw_meta.get("data_format") or ""
        ).upper()
        if data_format in {"INTEGER", "REAL", "ISO_DATE", "ISO_DATETIME", "EMPTY"}:
            return False

        distinct_raw = col_meta.get("distinct_count")
        if distinct_raw is None:
            distinct_raw = raw_meta.get("distinct_count")
        if not isinstance(distinct_raw, (int, float)):
            return False
        distinct_count = int(distinct_raw)
        if not (2 <= distinct_count <= STATUS_ENUM_MAX_DISTINCT):
            return False

        values: list[str] = []
        top_samples = col_meta.get("top_10_samples") or raw_meta.get("top_10_samples")
        if isinstance(top_samples, dict) and top_samples:
            values = [str(k) for k in top_samples if k is not None]
        else:
            sample_vals = col_meta.get("sample_values") or raw_meta.get("sample_values")
            if isinstance(sample_vals, (list, tuple)):
                values = [str(v) for v in sample_vals if v is not None]

        if not values:
            return False

        hits = sum(1 for val in values if STATUS_VALUE_REGEX.search(val))
        if hits >= STATUS_VALUE_MIN_HITS:
            return True

        if hits >= 1:
            summary_text = " ".join(
                str(part)
                for part in (
                    col_name,
                    col_meta.get("minimal_profile") or "",
                    col_meta.get("maximal_profile") or "",
                )
                if part
            )
            if STATUS_NAME_OR_SUMMARY_REGEX.search(summary_text):
                return True

        return False

    def preserve_linking_keys(
        self,
        linked_fields: set[str],
        raw_profile: dict[str, Any] | None = None,
        processed_metadata: dict[str, Any] | None = None,
    ) -> set[str]:
        """Preserve join keys, 1-hop bridge tables, and metadata-verified identifier columns.

        Steps:
          1. Add direct join key columns from ``join_candidates`` and ``undocumented_joins``
             connecting tables already in ``linked_fields``.
          2. Perform 1-hop bridge table closure: if referenced tables form disconnected
             components in the join graph, include any single bridge table ``B`` and its
             join columns that merge distinct components.
          3. Preserve primary/identifier keys for every referenced table using data-agnostic
             column metadata first (``is_unique`` with ID-compatible format, or
             ``data_format == 'FIXED_CODE'``), with a minimal generic name fallback.
        """
        final_schema = set(linked_fields)
        if not final_schema:
            return final_schema

        referenced_tables: set[str] = {
            col_key.split(".", 1)[0] for col_key in linked_fields if "." in col_key
        }
        if not referenced_tables:
            return final_schema

        col_dict = extract_column_dict(processed_metadata) if processed_metadata else {}
        suppressed_tables = _get_suppressed_source_tables(
            processed_metadata=processed_metadata,
            raw_profile=raw_profile,
            prefer_unified_views=self.context_builder.prefer_unified_views,
        )

        join_edges = self._collect_join_edges(
            col_dict=col_dict,
            raw_profile=raw_profile,
            suppressed_tables=suppressed_tables,
            referenced_tables=referenced_tables,
        )

        # Build table-level adjacency graph for direct joins and 1-hop bridge closure
        table_adj: dict[str, dict[str, list[tuple[str, str, float]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for c1, c2, cont in join_edges:
            t1 = c1.split(".", 1)[0]
            t2 = c2.split(".", 1)[0]
            table_adj[t1][t2].append((c1, c2, cont))
            table_adj[t2][t1].append((c2, c1, cont))

        # 1. Direct joins among referenced_tables
        for c1, c2, _ in join_edges:
            t1 = c1.split(".", 1)[0]
            t2 = c2.split(".", 1)[0]
            if t1 in referenced_tables and t2 in referenced_tables:
                final_schema.add(c1)
                final_schema.add(c2)

        # 2. 1-hop bridge table closure when referenced_tables are disconnected
        if len(referenced_tables) >= 2 and table_adj:
            parent: dict[str, str] = {t: t for t in referenced_tables}

            def _find(x: str) -> str:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def _union(a: str, b: str) -> None:
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    parent[rb] = ra

            for t1 in referenced_tables:
                for t2 in table_adj.get(t1, {}):
                    if t2 in referenced_tables:
                        _union(t1, t2)

            while len({_find(t) for t in referenced_tables}) > 1:
                best_bridge: tuple[int, float, str] | None = None
                best_comp_neighbors: dict[str, list[tuple[str, str, float]]] = {}

                for candidate, neighbors in table_adj.items():
                    if candidate in referenced_tables or candidate in suppressed_tables:
                        continue
                    comp_edges: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
                    max_cont = 0.0
                    for nbr, edge_list in neighbors.items():
                        if nbr not in referenced_tables:
                            continue
                        comp_root = _find(nbr)
                        comp_edges[comp_root].extend(edge_list)
                        for _, _, cont in edge_list:
                            max_cont = max(max_cont, cont)

                    if len(comp_edges) < 2:
                        continue

                    rank = (len(comp_edges), max_cont, candidate)
                    if best_bridge is None or (
                        rank[0] > best_bridge[0]
                        or (rank[0] == best_bridge[0] and rank[1] > best_bridge[1])
                        or (
                            rank[0] == best_bridge[0]
                            and rank[1] == best_bridge[1]
                            and rank[2] < best_bridge[2]
                        )
                    ):
                        best_bridge = rank
                        best_comp_neighbors = comp_edges

                if best_bridge is None:
                    break

                bridge_tbl = best_bridge[2]
                referenced_tables.add(bridge_tbl)
                parent[bridge_tbl] = bridge_tbl
                for comp_root, edge_list in best_comp_neighbors.items():
                    _union(bridge_tbl, comp_root)
                    for c_bridge, c_nbr, _ in edge_list:
                        final_schema.add(c_bridge)
                        final_schema.add(c_nbr)

        # 3. Metadata-first PK / identifier preservation for all referenced tables
        raw_tables = (
            raw_profile.get("tables", {})
            if isinstance(raw_profile, dict)
            and isinstance(raw_profile.get("tables"), dict)
            else {}
        )
        for tbl in sorted(referenced_tables):
            table_cols: dict[str, dict[str, Any]] = {}
            for col_key, meta in col_dict.items():
                if col_key.startswith(f"{tbl}.") and isinstance(meta, dict):
                    cname = col_key.split(".", 1)[1]
                    table_cols[cname] = meta

            raw_t_info = raw_tables.get(tbl)
            raw_t_cols = (
                raw_t_info["columns"]
                if isinstance(raw_t_info, dict)
                and isinstance(raw_t_info.get("columns"), dict)
                else {}
            )
            for cname, c_stats in raw_t_cols.items():
                if cname not in table_cols and isinstance(c_stats, dict):
                    table_cols[cname] = c_stats

            for col_name, col_meta in table_cols.items():
                raw_col_meta = raw_t_cols.get(col_name)
                data_format = str(col_meta.get("data_format") or "").upper()
                sqlite_type = str(col_meta.get("sqlite_type") or "").upper()
                is_unique = col_meta.get("is_unique") is True
                is_free_text = bool(col_meta.get("is_free_text", False))

                if (
                    is_unique
                    and data_format in _UNIQUE_KEY_ALLOWED_FORMATS
                    and not is_free_text
                    and sqlite_type != "REAL"
                ):
                    final_schema.add(f"{tbl}.{col_name}")
                    continue

                if data_format == "FIXED_CODE":
                    final_schema.add(f"{tbl}.{col_name}")
                    continue

                if self.is_candidate_key_column(col_name, tbl):
                    final_schema.add(f"{tbl}.{col_name}")
                    continue

                if self.is_status_column(col_name, col_meta, raw_col_meta):
                    final_schema.add(f"{tbl}.{col_name}")

        return final_schema

    def _detect_literal_mismatches(
        self,
        test_sql: str,
        fields_q: set[str],
        lits_q: set[str],
        value_indexer: Any,
        known_columns: set[str],
        processed_metadata: dict[str, Any] | None = None,
        suppressed_tables: set[str] | None = None,
        question: str = "",
    ) -> tuple[
        set[str],
        list[tuple[str, list[str]]],
        list[str],
        list[dict[str, Any]],
    ]:
        """Detect column mismatches and canonical-value mismatches for SQL literals."""
        if value_indexer is None:
            return set(), [], [], []

        suppressed = suppressed_tables or set()

        # Resolve SQL fields to canonical table.column keys for reliable intersection checks
        canonical_fields_q = set(fields_q)
        if processed_metadata and fields_q:
            aliases = SchemaPostProcessor.extract_table_aliases(test_sql)
            _, resolved = SchemaPostProcessor.post_process_linked_schema(
                raw_fields=fields_q,
                processed_metadata=processed_metadata,
                table_aliases=aliases,
                always_quote=True,
            )
            canonical_fields_q.update(resolved)

        pairs = self.ast_parser.extract_column_literal_pairs(
            test_sql,
            known_columns=known_columns,
        )
        lit_to_paired_cols: dict[str, set[str]] = defaultdict(set)
        all_raw_lits: set[str] = set(lits_q)
        for col_ref, lit_val in pairs:
            if not lit_val:
                continue
            all_raw_lits.add(lit_val)
            if col_ref:
                lit_to_paired_cols[lit_val].add(col_ref)

        searchable_lits = SQLASTExtractor.filter_searchable_literals(all_raw_lits)
        if not searchable_lits:
            return set(), [], [], []

        new_cols: set[str] = set()
        mismatches: list[tuple[str, list[str]]] = []
        warning_lines: list[str] = []
        grounded_candidates: list[dict[str, Any]] = []

        for lit in sorted(searchable_lits):
            raw_matches = _query_value_indexer(value_indexer, lit, top_k=3)
            if not raw_matches:
                continue

            active_matches: list[tuple[list[str], str, float]] = []
            for col_keys, raw_val, score in raw_matches:
                active_cols = [
                    c
                    for c in col_keys
                    if "." in c and c.split(".", 1)[0] not in suppressed
                ]
                if not active_cols:
                    continue
                active_matches.append((active_cols, raw_val, score))

            if not active_matches:
                continue

            if _is_literal_grounded_in_question(lit, question):
                lit_folded_ground = lit.strip().casefold()
                exact_matches = [
                    (active_cols, raw_val, score)
                    for active_cols, raw_val, score in active_matches
                    if score >= 0.999 or raw_val.strip().casefold() == lit_folded_ground
                ]
                if exact_matches:
                    chosen_grounded = exact_matches
                else:
                    best_score = max(score for _, _, score in active_matches)
                    min_score = max(self.value_mismatch_threshold, best_score - 0.02)
                    chosen_grounded = [
                        (active_cols, raw_val, score)
                        for active_cols, raw_val, score in active_matches
                        if score >= min_score
                    ]
                for active_cols, raw_val, score in chosen_grounded:
                    grounded_candidates.append({
                        "mention": lit,
                        "canonical_value": raw_val,
                        "column": active_cols[0],
                        "all_columns": active_cols,
                        "score": round(float(score), 4),
                    })

            matched_cols: set[str] = {
                c
                for active_cols, _, score in active_matches
                if score >= self.literal_mismatch_threshold
                for c in active_cols
            }
            if not matched_cols:
                continue

            # Case 1: Column mismatch (literal exists in DB columns outside fields_q)
            if not (matched_cols & canonical_fields_q):
                sorted_cols = sorted(matched_cols)
                new_cols.update(matched_cols)
                mismatches.append((lit, sorted_cols))
                top_vals = list(
                    dict.fromkeys(
                        raw_val
                        for _, raw_val, score in active_matches
                        if score >= self.literal_mismatch_threshold
                    )
                )[:3]
                warning_lines.append(
                    SCHEMA_LINKING_RETRY_COLUMN_MISMATCH_TEMPLATE.format(
                        literal=lit,
                        columns=sorted_cols,
                        values=top_vals,
                    )
                )
                continue

            # Case 2: Value canonical mismatch (column is in fields_q, but value spelling differs)
            paired_cols = lit_to_paired_cols.get(lit, set())
            target_scope = (
                paired_cols & canonical_fields_q
                if (paired_cols & canonical_fields_q)
                else canonical_fields_q
            )
            relevant_matches = [
                (active_cols, raw_val, score)
                for active_cols, raw_val, score in active_matches
                if set(active_cols) & target_scope
            ]
            if not relevant_matches:
                relevant_matches = [
                    (active_cols, raw_val, score)
                    for active_cols, raw_val, score in active_matches
                    if set(active_cols) & canonical_fields_q
                ]

            lit_folded = lit.strip().casefold()
            has_exact_match = any(
                raw_val.strip().casefold() == lit_folded
                for _, raw_val, _ in relevant_matches
            )
            if has_exact_match:
                continue

            high_conf_matches = [
                (active_cols, raw_val, score)
                for active_cols, raw_val, score in relevant_matches
                if score >= self.value_mismatch_threshold
            ]
            if high_conf_matches:
                hit_cols = sorted({
                    c
                    for active_cols, _, _ in high_conf_matches
                    for c in active_cols
                    if c in canonical_fields_q
                })
                canonical_vals = list(
                    dict.fromkeys(raw_val for _, raw_val, _ in high_conf_matches)
                )[:3]
                mismatches.append((lit, hit_cols))
                warning_lines.append(
                    SCHEMA_LINKING_RETRY_VALUE_MISMATCH_TEMPLATE.format(
                        literal=lit,
                        columns=hit_cols,
                        values=canonical_vals,
                    )
                )

        return new_cols, mismatches, warning_lines, grounded_candidates

    def _build_draft_structured_outputs(
        self,
        schema_col_sets: list[set[str]],
    ) -> list[dict[str, Any]] | None:
        """Build per-variant EBNF structured-output specs from runtime variant DDL schemas."""
        if not self.use_structured_grammar:
            return None
        specs: list[dict[str, Any]] = []
        for schema_cols in schema_col_sets:
            identifiers = extract_schema_identifiers(schema_cols)
            grammar = build_draft_sql_grammar(
                identifiers=identifiers,
                allow_quoted_alias=self.allow_quoted_alias,
            )
            specs.append({"grammar": grammar})
        return specs

    @staticmethod
    def _parse_json_column_selection(
        raw_output: str,
        valid_canonical_cols: set[str],
    ) -> set[str]:
        """Parse and validate canonical ``Table.Col`` columns from JSON selection output."""
        text = (raw_output or "").strip()
        if not text:
            return set()
        payload: Any = None
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end > start:
                try:
                    payload = json.loads(text[start : end + 1])
                except json.JSONDecodeError:
                    return set()
        if not isinstance(payload, dict):
            return set()
        cols_raw = payload.get("columns")
        if not isinstance(cols_raw, list):
            return set()
        selected: set[str] = set()
        for entry in cols_raw:
            tbl_name, col_name = clean_candidate_field(str(entry))
            if tbl_name and col_name:
                canonical = f"{tbl_name}.{col_name}"
                if not valid_canonical_cols or canonical in valid_canonical_cols:
                    selected.add(canonical)
        return selected

    def _generate_batch(
        self,
        messages_batch: list[list[dict[str, str]]],
        *,
        structured_outputs: list[dict[str, Any]] | None = None,
    ) -> list[str]:
        """Invoke LLM engine deterministically over a batch of chat message lists."""
        if not messages_batch:
            return []

        extra_kwargs: dict[str, Any] = {}
        if structured_outputs is not None:
            extra_kwargs["structured_outputs"] = structured_outputs

        try:
            outputs = self.llm_engine.generate(
                messages_batch,
                max_tokens=self.max_tokens,
                temperature=0.0,
                seed=self.seed,
                enable_thinking=False,
                stop=_DEFAULT_STOP_TOKENS,
                **extra_kwargs,
            )
        except TypeError:
            try:
                outputs = self.llm_engine.generate(
                    messages_batch,
                    max_tokens=self.max_tokens,
                    temperature=0.0,
                    seed=self.seed,
                    enable_thinking=False,
                    stop=_DEFAULT_STOP_TOKENS,
                )
            except TypeError:
                try:
                    outputs = self.llm_engine.generate(
                        messages_batch,
                        max_tokens=self.max_tokens,
                        temperature=0.0,
                        stop=_DEFAULT_STOP_TOKENS,
                    )
                except TypeError:
                    outputs = self.llm_engine.generate(messages_batch)

        if isinstance(outputs, str):
            result_list = [outputs]
        else:
            result_list = [str(item) for item in outputs]

        if len(result_list) < len(messages_batch):
            result_list.extend([""] * (len(messages_batch) - len(result_list)))
        return result_list[: len(messages_batch)]

    @staticmethod
    def _unpack_profiling_inputs(
        profiling_result: ProfilingResult | dict[str, Any] | None,
        processed_metadata: dict[str, Any] | None,
        value_indexer: Any,
        vector_indexer: Any,
        raw_profile: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], Any, Any, dict[str, Any] | None]:
        """Resolve metadata, indexers, and raw_profile from ProfilingResult or explicit args."""
        if profiling_result is not None:
            if processed_metadata is None:
                processed_metadata = profiling_result.get("metadata")
            if value_indexer is None:
                value_indexer = profiling_result.get("value_indexer")
            if vector_indexer is None:
                vector_indexer = profiling_result.get("vector_indexer")
            if raw_profile is None:
                raw_profile = profiling_result.get("raw_profile")

        if processed_metadata is None:
            raise ValueError(
                "processed_metadata (or profiling_result containing 'metadata') is required."
            )
        return processed_metadata, value_indexer, vector_indexer, raw_profile

    @staticmethod
    def _persist_result_atomic(
        cache_dir: Path | str,
        result: SchemaLinkingResult,
        question: str,
        question_id: str | None,
        as_of_date: str | None,
        write_latest: bool = True,
    ) -> None:
        """Persist linking result JSON atomically to cache_dir."""
        c_dir = Path(cache_dir)
        out_dict = result.to_dict(
            question=question,
            question_id=question_id,
            as_of_date=as_of_date,
        )
        try:
            if write_latest:
                _write_json_atomic(c_dir / "schema_linking_result.json", out_dict)
            if question_id:
                safe_qid = _SAFE_FILENAME_RE.sub("_", str(question_id).strip()).strip("_")
                if safe_qid:
                    _write_json_atomic(
                        c_dir / f"schema_linking_result_{safe_qid}.json",
                        out_dict,
                    )
        except (OSError, TypeError, ValueError) as exc:
            logger.warning(
                "Failed to persist schema linking result in %s: %s",
                c_dir,
                exc,
            )

    def link_batch(
        self,
        questions: list[dict[str, Any] | str],
        *,
        profiling_result: ProfilingResult | dict[str, Any] | None = None,
        processed_metadata: dict[str, Any] | None = None,
        value_indexer: Any = None,
        vector_indexer: Any = None,
        raw_profile: dict[str, Any] | None = None,
        business_readme: str = "",
        rulebook_text: str = "",
        cases: str | list[str] | tuple[str, ...] | set[str] | None = None,
        max_retries: int | None = None,
        cache_dir: Path | str | None = None,
    ) -> list[SchemaLinkingResult]:
        """Execute batched wave Task-Aligned Schema Linking across a list of questions.

        Wave 0 executes ONE batched LLM call across all variants of all questions.
        Each subsequent retry wave (1..max_retries) executes ONE batched LLM call
        across all variants that detected column or canonical-value mismatches.
        """
        (
            resolved_metadata,
            resolved_value_indexer,
            resolved_vector_indexer,
            resolved_raw_profile,
        ) = self._unpack_profiling_inputs(
            profiling_result=profiling_result,
            processed_metadata=processed_metadata,
            value_indexer=value_indexer,
            vector_indexer=vector_indexer,
            raw_profile=raw_profile,
        )

        if not questions:
            return []

        retries_limit = (
            self.max_retries if max_retries is None else max(0, int(max_retries))
        )
        all_columns = self.context_builder.get_all_tables_and_columns(
            resolved_metadata,
            raw_profile=resolved_raw_profile,
        )
        suppressed_tables = _get_suppressed_source_tables(
            processed_metadata=resolved_metadata,
            raw_profile=resolved_raw_profile,
            prefer_unified_views=self.context_builder.prefer_unified_views,
        )

        normalized_questions: list[tuple[str | None, str, str | None]] = []
        for q_item in questions:
            if isinstance(q_item, str):
                normalized_questions.append((None, q_item, None))
            else:
                q_id_raw = q_item.get("id") or q_item.get("question_id")
                q_id = str(q_id_raw) if q_id_raw is not None else None
                q_text = str(q_item.get("question", ""))
                as_of_raw = q_item.get("as_of_date")
                as_of = str(as_of_raw) if as_of_raw is not None else None
                normalized_questions.append((q_id, q_text, as_of))

        # Build all prompt variants across all questions
        per_q_state_indices: list[list[int]] = []
        states: list[dict[str, Any]] = []

        for q_idx, (_, q_text, as_of_date) in enumerate(normalized_questions):
            variants = self.context_builder.build_variants(
                question=q_text,
                processed_metadata=resolved_metadata,
                value_indexer=resolved_value_indexer,
                vector_indexer=resolved_vector_indexer,
                raw_profile=resolved_raw_profile,
                as_of_date=as_of_date,
                business_readme=business_readme,
                rulebook_text=rulebook_text,
                cases=cases,
            )
            q_indices: list[int] = []
            for variant in variants:
                st_idx = len(states)
                q_indices.append(st_idx)
                states.append({
                    "q_idx": q_idx,
                    "question": q_text,
                    "as_of_date": as_of_date,
                    "variant": variant,
                    "current_schema": set(variant.schema_cols),
                    "initial_sql": "",
                    "final_sql": "",
                    "retry_count": 0,
                    "llm_calls": 0,
                    "fields_harvested": set(),
                    "literals_extracted": set(),
                    "mismatches_detected": [],
                    "grounded_from_sql": [],
                    "retry_messages": None,
                })
            per_q_state_indices.append(q_indices)

        # Wave 0: single batched generation across all variants of all questions
        if states:
            wave0_messages = [st["variant"].messages for st in states]
            wave0_structured = self._build_draft_structured_outputs(
                [st["current_schema"] for st in states]
            )
            wave0_outputs = self._generate_batch(
                wave0_messages,
                structured_outputs=wave0_structured,
            )
            for idx, raw_sql in enumerate(wave0_outputs):
                cleaned_sql = self.ast_parser.clean_sql(raw_sql)
                states[idx]["initial_sql"] = cleaned_sql
                states[idx]["final_sql"] = cleaned_sql
                states[idx]["llm_calls"] = 1

        # Analyze Wave 0 and execute batched retry Waves 1..retries_limit
        active_indices = list(range(len(states)))
        for wave in range(retries_limit + 1):
            retry_indices: list[int] = []

            for st_idx in active_indices:
                st = states[st_idx]
                test_sql = st["final_sql"]
                fields_q, lits_q = self.ast_parser.parse_fields_and_literals(
                    test_sql,
                    known_columns=all_columns,
                )
                st["fields_harvested"] = fields_q
                st["literals_extracted"] = lits_q

                new_cols, mismatches, warning_lines, sql_grounded = (
                    self._detect_literal_mismatches(
                        test_sql=test_sql,
                        fields_q=fields_q,
                        lits_q=lits_q,
                        value_indexer=resolved_value_indexer,
                        known_columns=all_columns,
                        processed_metadata=resolved_metadata,
                        suppressed_tables=suppressed_tables,
                        question=st["question"],
                    )
                )
                st["grounded_from_sql"].extend(sql_grounded)

                if mismatches:
                    st["mismatches_detected"].extend(mismatches)

                if warning_lines and wave < retries_limit:
                    variant: SchemaVariant = st["variant"]
                    st["current_schema"].update(new_cols)
                    schema_in_sys = bool(
                        variant.extra_metadata.get("schema_in_system", False)
                    )
                    if not st["current_schema"].issubset(variant.schema_cols):
                        schema_in_sys = False

                    reprompt_guidance = SCHEMA_LINKING_RETRY_GUIDANCE_TEMPLATE.format(
                        previous_sql=test_sql,
                        warnings="\n".join(warning_lines),
                    )
                    retry_msgs, _ = self.context_builder.build_variant_messages(
                        question=st["question"],
                        schema_cols=st["current_schema"],
                        profile_type=variant.profile_type,
                        processed_metadata=resolved_metadata,
                        raw_profile=resolved_raw_profile,
                        as_of_date=st["as_of_date"],
                        readme_notes=variant.sme_context,
                        rulebook_context=variant.rulebook_context,
                        grounded_literals=self.deduplicate_grounded_literals(
                            [*variant.grounded_literals, *st["grounded_from_sql"]]
                        ),
                        reprompt_warning=reprompt_guidance,
                        schema_in_system=schema_in_sys,
                    )
                    st["retry_messages"] = retry_msgs
                    retry_indices.append(st_idx)

            if not retry_indices:
                break

            retry_batch_msgs = [states[i]["retry_messages"] for i in retry_indices]
            retry_structured = self._build_draft_structured_outputs(
                [states[i]["current_schema"] for i in retry_indices]
            )
            retry_outputs = self._generate_batch(
                retry_batch_msgs,
                structured_outputs=retry_structured,
            )
            for pos, st_idx in enumerate(retry_indices):
                states[st_idx]["final_sql"] = self.ast_parser.clean_sql(
                    retry_outputs[pos]
                )
                states[st_idx]["retry_count"] += 1
                states[st_idx]["llm_calls"] += 1
                states[st_idx]["retry_messages"] = None

            active_indices = retry_indices

        # Optional secondary recall channel: strict JSON-schema column selection per question
        json_selected_per_q: list[set[str]] = [set() for _ in normalized_questions]
        json_calls_per_q: list[int] = [0 for _ in normalized_questions]
        if self.enable_json_column_channel and normalized_questions:
            json_batch_q_indices: list[int] = []
            json_batch_msgs: list[list[dict[str, str]]] = []
            json_batch_specs: list[dict[str, Any]] = []
            json_batch_valid_cols: list[set[str]] = []

            for q_idx, (_, q_text, as_of_date) in enumerate(normalized_questions):
                q_states = [states[i] for i in per_q_state_indices[q_idx]]
                candidate_canonical: set[str] = set()
                for st in q_states:
                    for col_entry in st["current_schema"]:
                        tbl_name, col_name = clean_candidate_field(str(col_entry))
                        if tbl_name and col_name:
                            candidate_canonical.add(f"{tbl_name}.{col_name}")
                if not candidate_canonical:
                    continue

                ddl_str = format_schema_ddl(
                    schema_cols=candidate_canonical,
                    profile_type="minimal",
                    processed_metadata=resolved_metadata,
                    raw_profile=resolved_raw_profile,
                )
                user_parts: list[str] = []
                if as_of_date:
                    user_parts.append(f"Ngày tham chiếu (as_of_date): {as_of_date}")
                user_parts.append(f"Câu hỏi: {q_text}")
                user_parts.append(f"Lược đồ SQLite DDL:\n{ddl_str}")

                json_batch_q_indices.append(q_idx)
                json_batch_msgs.append([
                    {"role": "system", "content": SCHEMA_LINKING_JSON_COLUMN_SYSTEM_PROMPT},
                    {"role": "user", "content": "\n\n".join(user_parts)},
                ])
                json_batch_specs.append(
                    {"json": build_column_selection_json_schema(candidate_canonical)}
                )
                json_batch_valid_cols.append(candidate_canonical)

            if json_batch_msgs:
                json_outputs = self._generate_batch(
                    json_batch_msgs,
                    structured_outputs=json_batch_specs,
                )
                for q_idx, raw_json, valid_cols in zip(
                    json_batch_q_indices,
                    json_outputs,
                    json_batch_valid_cols,
                    strict=True,
                ):
                    json_selected_per_q[q_idx] = self._parse_json_column_selection(
                        raw_json,
                        valid_cols,
                    )
                    json_calls_per_q[q_idx] = 1

        # Consolidate per-question results
        results: list[SchemaLinkingResult] = []
        total_q = len(normalized_questions)

        for q_idx, (q_id, q_text, as_of_date) in enumerate(normalized_questions):
            q_states = [states[i] for i in per_q_state_indices[q_idx]]
            linked_fields: set[str] = set(json_selected_per_q[q_idx])
            traces: list[VariantExecutionTrace] = []
            grounded_candidates: list[dict[str, Any]] = []
            q_total_retries = 0
            q_llm_calls = json_calls_per_q[q_idx]
            q_fast_path = False

            for st in q_states:
                variant = st["variant"]
                linked_fields.update(st["fields_harvested"])
                q_total_retries += st["retry_count"]
                q_llm_calls += st["llm_calls"]
                if variant.extra_metadata.get("small_db_fast_path", False):
                    q_fast_path = True

                grounded_candidates.extend(variant.grounded_literals)
                grounded_candidates.extend(st["grounded_from_sql"])

                traces.append(
                    VariantExecutionTrace(
                        case_name=variant.case_name,
                        profile_type=variant.profile_type,
                        initial_sql=st["initial_sql"],
                        final_sql=st["final_sql"],
                        retry_count=st["retry_count"],
                        fields_harvested=set(st["fields_harvested"]),
                        literals_extracted=set(st["literals_extracted"]),
                        mismatches_detected=list(st["mismatches_detected"]),
                    )
                )

            all_sqls = [t.final_sql for t in traces] + [t.initial_sql for t in traces]
            discovered_aliases = SchemaPostProcessor.extract_table_aliases(all_sqls)

            _, harvested_canonical = SchemaPostProcessor.post_process_linked_schema(
                raw_fields=linked_fields,
                processed_metadata=resolved_metadata,
                table_aliases=discovered_aliases,
                always_quote=True,
            )

            raw_final_schema = self.preserve_linking_keys(
                linked_fields=harvested_canonical or linked_fields,
                raw_profile=resolved_raw_profile,
                processed_metadata=resolved_metadata,
            )
            quoted_schema, canonical_schema = (
                SchemaPostProcessor.post_process_linked_schema(
                    raw_fields=raw_final_schema,
                    processed_metadata=resolved_metadata,
                    table_aliases=discovered_aliases,
                    always_quote=True,
                )
            )

            preserved_keys = canonical_schema - harvested_canonical
            final_grounded = self.deduplicate_grounded_literals(grounded_candidates)

            result = SchemaLinkingResult(
                final_linked_schema=quoted_schema,
                canonical_schema=canonical_schema,
                variant_traces=traces,
                total_retries=q_total_retries,
                all_harvested_fields=linked_fields,
                preserved_keys=preserved_keys,
                grounded_literals=final_grounded,
                llm_calls=q_llm_calls,
                small_db_fast_path=q_fast_path,
            )
            results.append(result)

            if cache_dir is not None:
                self._persist_result_atomic(
                    cache_dir=cache_dir,
                    result=result,
                    question=q_text,
                    question_id=q_id,
                    as_of_date=as_of_date,
                    write_latest=(q_idx == total_q - 1),
                )

        return results

    def link_schema(
        self,
        question: str,
        *,
        profiling_result: ProfilingResult | dict[str, Any] | None = None,
        processed_metadata: dict[str, Any] | None = None,
        value_indexer: Any = None,
        vector_indexer: Any = None,
        raw_profile: dict[str, Any] | None = None,
        as_of_date: str | None = None,
        business_readme: str = "",
        rulebook_text: str = "",
        max_retries: int | None = None,
        cases: str | list[str] | tuple[str, ...] | set[str] | None = None,
        cache_dir: Path | str | None = None,
        question_id: str | None = None,
    ) -> SchemaLinkingResult:
        """Execute Task-Aligned Schema Linking for a single question."""
        results = self.link_batch(
            [
                {
                    "id": question_id,
                    "question": question,
                    "as_of_date": as_of_date,
                }
            ],
            profiling_result=profiling_result,
            processed_metadata=processed_metadata,
            value_indexer=value_indexer,
            vector_indexer=vector_indexer,
            raw_profile=raw_profile,
            business_readme=business_readme,
            rulebook_text=rulebook_text,
            cases=cases,
            max_retries=max_retries,
            cache_dir=cache_dir,
        )
        return results[0]


def task_aligned_schema_linking(
    question: str,
    llm_engine: Any,
    *,
    profiling_result: ProfilingResult | dict[str, Any] | None = None,
    processed_metadata: dict[str, Any] | None = None,
    value_indexer: Any = None,
    vector_indexer: Any = None,
    raw_profile: dict[str, Any] | None = None,
    as_of_date: str | None = None,
    business_readme: str = "",
    rulebook_text: str = "",
    max_retries: int = DEFAULT_LINKING_MAX_RETRIES,
    cases: str | list[str] | tuple[str, ...] | set[str] | None = None,
    cache_dir: Path | str | None = None,
    question_id: str | None = None,
) -> set[str]:
    """Functional wrapper returning the final quoted linked schema column set."""
    if llm_engine is None:
        raise ValueError("llm_engine must be provided to task_aligned_schema_linking.")

    linker = TaskAlignedSchemaLinker(
        llm_engine=llm_engine,
        max_retries=max_retries,
    )
    result = linker.link_schema(
        question=question,
        profiling_result=profiling_result,
        processed_metadata=processed_metadata,
        value_indexer=value_indexer,
        vector_indexer=vector_indexer,
        raw_profile=raw_profile,
        as_of_date=as_of_date,
        business_readme=business_readme,
        rulebook_text=rulebook_text,
        max_retries=max_retries,
        cases=cases,
        cache_dir=cache_dir,
        question_id=question_id,
    )
    return result.final_linked_schema


__all__ = [
    "SchemaLinkingResult",
    "TaskAlignedSchemaLinker",
    "VariantExecutionTrace",
    "task_aligned_schema_linking",
]
