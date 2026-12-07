"""Offline FAISS semantic vector indexer for schema, rulebook, and README matching.

Embeds column profiles, split-wide rulebook clauses, and business README context using
AITeamVN/Vietnamese_Embedding_v2 via vLLM (runner="pooling") and stores L2-normalized
dense vectors in faiss.IndexFlatIP for exact cosine similarity retrieval.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import faiss
import numpy as np

from zaic_2026_datamate.constants import (
    DEFAULT_EMBED_BATCH_SIZE,
    DEFAULT_EMBED_GPU_UTIL,
    DEFAULT_EMBED_MAX_LENGTH,
    DEFAULT_EMBED_MODEL_PATH,
    DEFAULT_EMBED_TOP_K,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_MAX_CHUNK_CHARS,
    DEFAULT_MIN_CHUNK_CHARS,
    MIN_TABLE_ROWS_FOR_SPLIT,
)

# Module-level cache keyed by (model_path, dtype, gpu_util, max_length, enforce_eager)
_EMBEDDER_CACHE: dict[tuple[str, str, float, int, bool], Any] = {}

_HEADING_REGEX: re.Pattern[str] = re.compile(r"^(#{1,6})\s+(.+)$")
_TABLE_SEPARATOR_REGEX: re.Pattern[str] = re.compile(
    r"^\|\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$"
)
_BULLET_LINE_REGEX: re.Pattern[str] = re.compile(r"^([ \t]*)(?:[-*+]|\d+\.)\s+(.+)$")


def clear_embedder_cache() -> None:
    """Clear all cached embedder instances."""
    _EMBEDDER_CACHE.clear()


def get_embedder_cache_size() -> int:
    """Return the number of cached embedder instances."""
    return len(_EMBEDDER_CACHE)


def _resolve_dtype(use_fp16: bool | None) -> str:
    """Resolve vLLM model dtype string from explicit flag or CUDA availability."""
    if use_fp16 is True:
        return "half"
    if use_fp16 is False:
        return "float32"
    try:
        import torch

        return "half" if torch.cuda.is_available() else "float32"
    except ImportError:
        return "float32"


def _split_by_delimiters(
    text: str,
    max_chars: int,
    delimiters: list[str],
) -> list[str]:
    """Recursively split text along priority delimiters without breaking words."""
    clean_text = text.strip()
    if len(clean_text) <= max_chars:
        return [clean_text] if clean_text else []

    current_delim: str | None = None
    remaining_delims: list[str] = []
    for idx, delim in enumerate(delimiters):
        if delim in clean_text:
            current_delim = delim
            remaining_delims = delimiters[idx + 1 :]
            break

    if current_delim is None:
        return [
            clean_text[i : i + max_chars]
            for i in range(0, len(clean_text), max_chars)
        ]

    raw_parts = clean_text.split(current_delim)
    merged_chunks: list[str] = []
    current_chunk = ""

    for part in raw_parts:
        part_clean = part.strip()
        if not part_clean:
            continue

        suffix = current_delim if current_delim in (".", ",") else ""
        item_to_add = f"{part_clean}{suffix}"
        if len(item_to_add) > max_chars:
            sub_parts = _split_by_delimiters(item_to_add, max_chars, remaining_delims)
            if current_chunk:
                merged_chunks.append(current_chunk.strip())
                current_chunk = ""
            merged_chunks.extend(sub_parts)
            continue

        joiner = " " if current_delim in (".", ",", " ") else "\n"
        candidate = (
            f"{current_chunk}{joiner}{item_to_add}" if current_chunk else item_to_add
        )
        if len(candidate) <= max_chars:
            current_chunk = candidate
        else:
            if current_chunk:
                merged_chunks.append(current_chunk.strip())
            current_chunk = item_to_add

    if current_chunk.strip():
        merged_chunks.append(current_chunk.strip())

    return merged_chunks


def _split_nested_bullet_lines(
    raw_lines: list[str],
    max_chars: int,
    delimiters: list[str],
) -> list[str] | None:
    """Split a long block containing indented sub-bullets while preserving parent bullets.

    Returns None when the block does not contain a parent bullet with indented child lines.
    """
    parsed: list[tuple[int, bool, str]] = []
    for raw_line in raw_lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        match = _BULLET_LINE_REGEX.match(raw_line)
        if match:
            indent = len(match.group(1).expandtabs(2))
            parsed.append((indent, True, stripped))
        else:
            leading = len(raw_line) - len(raw_line.lstrip(" \t"))
            indent = len(raw_line[:leading].expandtabs(2))
            parsed.append((indent, False, stripped))

    if len(parsed) < 2:
        return None

    segments: list[tuple[str, str, list[str]]] = []
    has_nested_group = False
    idx = 0
    total = len(parsed)

    while idx < total:
        indent, is_bullet, text = parsed[idx]
        if is_bullet and idx + 1 < total and parsed[idx + 1][0] > indent:
            children: list[str] = []
            child_has_bullet = False
            next_idx = idx + 1
            while next_idx < total and parsed[next_idx][0] > indent:
                if parsed[next_idx][1]:
                    child_has_bullet = True
                children.append(parsed[next_idx][2])
                next_idx += 1

            if child_has_bullet and children:
                has_nested_group = True
                segments.append(("group", text, children))
                idx = next_idx
                continue

        segments.append(("line", text, []))
        idx += 1

    if not has_nested_group:
        return None

    chunks: list[str] = []
    standalone_lines: list[str] = []

    def _flush_standalone() -> None:
        if not standalone_lines:
            return
        joined = "\n".join(standalone_lines)
        standalone_lines.clear()
        chunks.extend(_split_by_delimiters(joined, max_chars, delimiters))

    for kind, head_text, children in segments:
        if kind == "line":
            standalone_lines.append(head_text)
            continue

        _flush_standalone()
        prefix = head_text
        current = prefix

        for child in children:
            child_line = f"  {child}"
            candidate = f"{current}\n{child_line}"
            if len(candidate) <= max_chars:
                current = candidate
                continue

            if current != prefix:
                chunks.append(current)

            fresh = f"{prefix}\n{child_line}"
            if len(fresh) <= max_chars:
                current = fresh
            elif len(prefix) + 10 < max_chars:
                sub_budget = max_chars - len(prefix) - 3
                sub_parts = _split_by_delimiters(child, sub_budget, delimiters)
                for part in sub_parts:
                    chunks.append(f"{prefix}\n  {part}")
                current = prefix
            else:
                chunks.extend(_split_by_delimiters(fresh, max_chars, delimiters))
                current = prefix

        if current != prefix:
            chunks.append(current)

    _flush_standalone()
    return chunks


def recursive_split_paragraph(
    text: str,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    delimiters: list[str] | None = None,
) -> list[str]:
    """Recursively split text without cutting words in half using priority delimiters.

    Delimiters are attempted in decreasing priority: ["\\n", ".", ",", " "].
    When an oversized block contains nested bullet lists, each split sub-chunk retains
    its parent bullet line so child items never lose top-level context.
    """
    if delimiters is None:
        delimiters = ["\n", ".", ",", " "]

    normalized = unicodedata.normalize("NFC", text)
    clean_text = normalized.strip()
    if len(clean_text) <= max_chars:
        return [clean_text] if clean_text else []

    if "\n" in normalized and "\n" in delimiters:
        nested_chunks = _split_nested_bullet_lines(
            normalized.splitlines(),
            max_chars=max_chars,
            delimiters=delimiters,
        )
        if nested_chunks is not None:
            return nested_chunks

    return _split_by_delimiters(clean_text, max_chars=max_chars, delimiters=delimiters)


def parse_markdown_hierarchical(
    markdown_text: str,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    min_chunk_chars: int = DEFAULT_MIN_CHUNK_CHARS,
    min_table_rows_for_split: int = MIN_TABLE_ROWS_FOR_SPLIT,
) -> list[str]:
    """Parse Markdown into contextualized chunks with heading, table, and list handling.

    Features:
    - Unicode NFC normalization on input text.
    - Fenced code block tracking so blank lines and '#' comments inside code fences are ignored.
    - Buffer flushing on H1, H2, and H3 boundaries to keep sibling sections isolated.
    - H1 exclusion from heading breadcrumb prefixes to avoid semantic dilution.
    - Strict Markdown table detection with semantic row decomposition.
    - Parent bullet preservation when splitting long nested bullet lists.
    """
    if not markdown_text or not markdown_text.strip():
        return []

    normalized_text = unicodedata.normalize("NFC", markdown_text)
    lines = normalized_text.splitlines()
    n = len(lines)
    i = 0
    in_code_block = False
    current_headings: list[tuple[int, str]] = []
    chunks: list[str] = []
    current_buffer = ""

    def _flush_buffer() -> None:
        nonlocal current_buffer
        if current_buffer.strip():
            chunks.append(current_buffer.strip())
            current_buffer = ""

    while i < n:
        raw_line = lines[i]
        line = raw_line.strip()

        if line.startswith("```"):
            if not in_code_block and line.endswith("```") and len(line) >= 6:
                i += 1
                continue
            in_code_block = not in_code_block
            i += 1
            continue

        if in_code_block or not line:
            i += 1
            continue

        h_match = _HEADING_REGEX.match(line)
        if h_match:
            level = len(h_match.group(1))
            title = h_match.group(2).strip()

            if level <= 3:
                _flush_buffer()

            while current_headings and current_headings[-1][0] >= level:
                current_headings.pop()
            current_headings.append((level, title))
            i += 1
            continue

        relevant_headings = [t for lvl, t in current_headings if lvl > 1]
        heading_ctx = " > ".join(relevant_headings)

        if (
            line.startswith("|")
            and "|" in line[1:]
            and i + 1 < n
            and _TABLE_SEPARATOR_REGEX.match(lines[i + 1].strip())
        ):
            header_line = line
            headers = [c.strip() for c in header_line.strip("|").split("|")]
            sep_line = lines[i + 1].strip()
            i += 2

            data_lines: list[str] = []
            while i < n:
                row_stripped = lines[i].strip()
                if (
                    row_stripped.startswith("|")
                    and "|" in row_stripped[1:]
                    and not _TABLE_SEPARATOR_REGEX.match(row_stripped)
                ):
                    data_lines.append(row_stripped)
                    i += 1
                else:
                    break

            total_rows = 1 + len(data_lines)
            if total_rows > min_table_rows_for_split:
                _flush_buffer()
                for row_line in data_lines:
                    cells = [c.strip() for c in row_line.strip("|").split("|")]
                    if any(cells):
                        if len(cells) >= 2 and len(headers) >= 2:
                            body = f"{headers[0]}: {cells[0]} -> {headers[1]}: {cells[1]}"
                            if len(cells) > 2 and len(headers) > 2:
                                extra = "; ".join(
                                    f"{headers[j]}: {cells[j]}"
                                    for j in range(2, min(len(headers), len(cells)))
                                    if cells[j]
                                )
                                if extra:
                                    body += f"; {extra}"
                        else:
                            body = "; ".join(
                                f"{headers[j] if j < len(headers) else 'Cột'}: {cells[j]}"
                                for j in range(len(cells))
                                if cells[j]
                            )

                        chunk = f"[Mục: {heading_ctx}] {body}" if heading_ctx else body
                        chunks.append(chunk)
                continue

            table_parts = [header_line, sep_line, *data_lines]
            para_to_process = "\n".join(table_parts)
            para_raw_for_split = para_to_process
        else:
            raw_para_lines = [raw_line.rstrip()]
            i += 1
            while i < n:
                next_raw = lines[i]
                next_stripped = next_raw.strip()
                if not next_stripped:
                    break
                if next_stripped.startswith("```"):
                    break
                if _HEADING_REGEX.match(next_stripped):
                    break
                if (
                    next_stripped.startswith("|")
                    and "|" in next_stripped[1:]
                    and i + 1 < n
                    and _TABLE_SEPARATOR_REGEX.match(lines[i + 1].strip())
                ):
                    break
                raw_para_lines.append(next_raw.rstrip())
                i += 1

            para_to_process = "\n".join(ln.strip() for ln in raw_para_lines).strip()
            para_raw_for_split = "\n".join(raw_para_lines)

        if not para_to_process:
            continue

        if len(para_to_process) > max_chars:
            _flush_buffer()
            sub_chunks = recursive_split_paragraph(
                para_raw_for_split,
                max_chars=max_chars,
            )
            for sc in sub_chunks:
                sc_clean = sc.strip()
                if sc_clean:
                    chunk = f"[Mục: {heading_ctx}] {sc_clean}" if heading_ctx else sc_clean
                    chunks.append(chunk)
        else:
            item_with_ctx = (
                f"[Mục: {heading_ctx}] {para_to_process}"
                if heading_ctx
                else para_to_process
            )
            if current_buffer and len(current_buffer) + 2 + len(item_with_ctx) > max_chars:
                _flush_buffer()

            if current_buffer:
                current_buffer = f"{current_buffer}\n\n{item_with_ctx}"
            else:
                current_buffer = item_with_ctx

            if len(current_buffer) >= min_chunk_chars:
                chunks.append(current_buffer)
                current_buffer = ""

    _flush_buffer()
    return chunks


@runtime_checkable
class EmbedderProtocol(Protocol):
    """Protocol defining the dense text encoding interface."""

    def encode(
        self,
        sentences: list[str] | str,
        batch_size: int | None = None,
        max_length: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any] | np.ndarray:
        """Encode input strings into dense float vectors."""
        ...


class SemanticVectorIndexer:
    """Offline FAISS semantic vector indexer for Vietnamese SMB databases and rulebooks.

    Indexes column descriptions, split-wide rulebook clauses, and business README context
    using AITeamVN/Vietnamese_Embedding_v2 via vLLM pooling and FAISS IndexFlatIP.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_EMBED_MODEL_PATH,
        embedder: Any | None = None,
        use_fp16: bool | None = None,
        batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
        max_length: int = DEFAULT_EMBED_MAX_LENGTH,
        normalize_embeddings: bool = True,
        gpu_memory_utilization: float | None = DEFAULT_EMBED_GPU_UTIL,
        enforce_eager: bool = True,
    ) -> None:
        """Initialize SemanticVectorIndexer with lazy vLLM pooling and FAISS IndexFlatIP.

        Args:
            model_path: HuggingFace repo ID or local path passed directly to vLLM.
            embedder: Optional pre-initialized embedder instance.
            use_fp16: Explicit FP16 toggle; defaults to FP16 when CUDA is available.
            batch_size: Batch size for encoding calls.
            max_length: Maximum sequence token length for embeddings.
            normalize_embeddings: Whether to L2-normalize vectors for cosine similarity.
            gpu_memory_utilization: Fraction of GPU memory allocated to vLLM pooling.
            enforce_eager: Whether to run vLLM in eager mode without CUDA graph capture.
        """
        self.model_path = model_path
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.normalize_embeddings = bool(normalize_embeddings)
        self.gpu_memory_utilization = float(
            DEFAULT_EMBED_GPU_UTIL
            if gpu_memory_utilization is None
            else gpu_memory_utilization
        )
        self.enforce_eager = bool(enforce_eager)
        self.use_fp16 = use_fp16

        self._embedder = embedder
        if embedder is not None:
            self.dimension = self._detect_dimension()
        else:
            self.dimension = DEFAULT_EMBEDDING_DIM

        self.index = faiss.IndexFlatIP(self.dimension)
        self.doc_map: list[dict[str, Any]] = []

    @property
    def embedder(self) -> Any:
        """Lazily initialize the vLLM embedding engine on first access."""
        if self._embedder is None:
            self._embedder = self._load_embedding_model(self.model_path, self.use_fp16)
        return self._embedder

    @embedder.setter
    def embedder(self, val: Any) -> None:
        """Explicitly assign or replace the underlying embedder instance."""
        self._embedder = val
        if val is not None:
            self.dimension = self._detect_dimension()
            if self.index.ntotal == 0 and int(self.index.d) != self.dimension:
                self.index = faiss.IndexFlatIP(self.dimension)

    def _load_embedding_model(
        self,
        model_path: str,
        use_fp16: bool | None,
    ) -> Any:
        """Load and cache a vLLM pooling LLM instance for the given model path."""
        dtype = _resolve_dtype(use_fp16)
        cache_key = (
            model_path,
            dtype,
            float(self.gpu_memory_utilization),
            int(self.max_length),
            bool(self.enforce_eager),
        )
        if cache_key in _EMBEDDER_CACHE:
            return _EMBEDDER_CACHE[cache_key]

        try:
            from vllm import LLM
        except ImportError as err:
            raise ImportError(
                "vLLM is required for SemanticVectorIndexer. Ensure vllm is installed."
            ) from err

        instance = LLM(
            model=model_path,
            runner="pooling",
            dtype=dtype,
            max_model_len=self.max_length,
            gpu_memory_utilization=self.gpu_memory_utilization,
            enforce_eager=self.enforce_eager,
            trust_remote_code=True,
        )
        _EMBEDDER_CACHE[cache_key] = instance
        return instance

    def _detect_dimension(self) -> int:
        """Detect embedding vector dimension from the configured embedder."""
        target = self._embedder if self._embedder is not None else self.embedder
        if hasattr(target, "get_sentence_embedding_dimension"):
            return int(target.get_sentence_embedding_dimension())
        if hasattr(target, "dimension"):
            return int(target.dimension)

        try:
            probe = self._encode_texts(["probe"])
            return int(probe.shape[1])
        except (AttributeError, ValueError, TypeError, RuntimeError):
            return DEFAULT_EMBEDDING_DIM

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode input texts into a C-contiguous float32 array of shape (N, dim)."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        embedder = self.embedder
        if hasattr(embedder, "embed"):
            try:
                outputs = embedder.embed(
                    texts,
                    use_tqdm=False,
                    tokenization_kwargs={
                        "truncation": True,
                        "max_length": self.max_length,
                    },
                )
            except TypeError:
                outputs = embedder.embed(texts)

            vectors: list[Any] = []
            for item in outputs:
                if hasattr(item, "outputs") and hasattr(item.outputs, "embedding"):
                    vectors.append(item.outputs.embedding)
                elif hasattr(item, "outputs") and hasattr(item.outputs, "data"):
                    vectors.append(item.outputs.data)
                elif hasattr(item, "embedding"):
                    vectors.append(item.embedding)
                else:
                    raise ValueError(
                        f"Unrecognized vLLM embedder output format: {type(item)}"
                    )
            vecs = np.asarray(vectors, dtype=np.float32)
        elif hasattr(embedder, "encode"):
            try:
                out = embedder.encode(
                    texts,
                    batch_size=self.batch_size,
                    max_length=self.max_length,
                )
            except TypeError:
                try:
                    out = embedder.encode(texts, batch_size=self.batch_size)
                except TypeError:
                    out = embedder.encode(texts)

            raw_vecs = out["dense_vecs"] if isinstance(out, dict) and "dense_vecs" in out else out
            if hasattr(raw_vecs, "detach") and hasattr(raw_vecs, "cpu"):
                raw_vecs = raw_vecs.detach().cpu().numpy()
            vecs = np.asarray(raw_vecs, dtype=np.float32)
        else:
            raise TypeError(
                f"Embedder of type {type(embedder)} does not support 'embed' or 'encode'."
            )

        if vecs.ndim == 1:
            vecs = np.expand_dims(vecs, axis=0)

        if self.normalize_embeddings:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms > 0.0, norms, 1.0)
            vecs = vecs / norms

        return np.ascontiguousarray(vecs, dtype=np.float32)

    def _extract_columns_dict(
        self,
        processed_metadata: dict[str, Any],
    ) -> dict[str, Any]:
        """Normalize supported metadata profile shapes into a flat col_key -> meta mapping."""
        if "metadata_profile" in processed_metadata and isinstance(
            processed_metadata["metadata_profile"], dict
        ):
            return processed_metadata["metadata_profile"]

        if "raw_profile" in processed_metadata and isinstance(
            processed_metadata["raw_profile"], dict
        ):
            raw = processed_metadata["raw_profile"]
            flat: dict[str, Any] = {}
            for tbl, t_info in raw.get("tables", {}).items():
                if not isinstance(t_info, dict):
                    continue
                for col, c_info in t_info.get("columns", {}).items():
                    flat[f"{tbl}.{col}"] = c_info
            return flat

        if "tables" in processed_metadata and isinstance(
            processed_metadata["tables"], dict
        ):
            flat = {}
            for tbl, t_info in processed_metadata["tables"].items():
                if not isinstance(t_info, dict):
                    continue
                for col, c_info in t_info.get("columns", {}).items():
                    flat[f"{tbl}.{col}"] = c_info
            return flat

        return processed_metadata

    @staticmethod
    def _format_column_text(
        table_name: str,
        col_name: str,
        meta: dict[str, Any],
    ) -> str:
        """Build the pure Vietnamese semantic embedding string for a database column."""
        norm_table = unicodedata.normalize("NFC", table_name).strip()
        norm_col = unicodedata.normalize("NFC", col_name).strip()
        parts: list[str] = [f"Bảng {norm_table}, cột {norm_col}."]

        desc = unicodedata.normalize(
            "NFC",
            str(meta.get("minimal_profile") or meta.get("maximal_profile") or ""),
        ).strip()
        if desc:
            if desc.endswith(("!", "?")):
                desc_clean = desc
            else:
                trimmed = desc.rstrip(".")
                desc_clean = f"{trimmed}." if trimmed else ""
            if desc_clean:
                parts.append(desc_clean)

        top_samples = meta.get("top_10_samples")
        raw_samples: list[Any] = []
        if isinstance(top_samples, dict):
            raw_samples = list(top_samples.keys())
        elif isinstance(top_samples, (list, tuple)):
            raw_samples = list(top_samples)

        sample_items: list[str] = []
        for val in raw_samples:
            if val is None:
                continue
            val_str = unicodedata.normalize("NFC", str(val))
            if val_str.strip():
                sample_items.append(val_str)

        if sample_items:
            parts.append(f"Ví dụ: {', '.join(sample_items)}.")

        return " ".join(parts)

    def build_index(
        self,
        processed_metadata: dict[str, Any],
        rulebook_text: str = "",
        readme_text: str = "",
    ) -> int:
        """Build the FAISS vector index over column profiles, rulebook, and README chunks.

        Args:
            processed_metadata: Column metadata mapping or profile container dictionary.
            rulebook_text: Raw Markdown content of split-wide rulebook.md.
            readme_text: Raw Markdown content of business README.md.

        Returns:
            Total number of indexed documents added to FAISS.
        """
        self.doc_map = []
        texts: list[str] = []

        target_columns = self._extract_columns_dict(processed_metadata)
        for col_key, meta in target_columns.items():
            if not isinstance(meta, dict):
                continue

            parts = col_key.split(".", 1)
            table_name = str(
                meta.get("table_name") or (parts[0] if len(parts) == 2 else "")
            )
            col_name = str(
                meta.get("col_name") or (parts[1] if len(parts) == 2 else col_key)
            )
            text_to_embed = self._format_column_text(table_name, col_name, meta)
            texts.append(text_to_embed)

            self.doc_map.append({
                "type": "column",
                "key": col_key,
                "content": text_to_embed,
                "table_name": table_name,
                "col_name": col_name,
                "data_format": meta.get("data_format", "STRING"),
            })

        if rulebook_text and rulebook_text.strip():
            rules = parse_markdown_hierarchical(
                rulebook_text,
                max_chars=DEFAULT_MAX_CHUNK_CHARS,
                min_chunk_chars=DEFAULT_MIN_CHUNK_CHARS,
                min_table_rows_for_split=MIN_TABLE_ROWS_FOR_SPLIT,
            )
            for idx, rule in enumerate(rules):
                texts.append(rule)
                self.doc_map.append({
                    "type": "rulebook",
                    "key": f"rule_{idx}",
                    "content": rule,
                    "rule_index": idx,
                })

        if readme_text and readme_text.strip():
            sections = parse_markdown_hierarchical(
                readme_text,
                max_chars=DEFAULT_MAX_CHUNK_CHARS,
                min_chunk_chars=DEFAULT_MIN_CHUNK_CHARS,
                min_table_rows_for_split=MIN_TABLE_ROWS_FOR_SPLIT,
            )
            for idx, sec in enumerate(sections):
                texts.append(sec)
                self.doc_map.append({
                    "type": "readme",
                    "key": f"readme_{idx}",
                    "content": sec,
                    "section_index": idx,
                })

        if texts:
            embeddings = self._encode_texts(texts)
            self.dimension = int(embeddings.shape[1])
            self.index = faiss.IndexFlatIP(self.dimension)
            self.index.add(embeddings)
        else:
            self.index = faiss.IndexFlatIP(self.dimension)

        return len(texts)

    def search_similar_schema(
        self,
        query: str,
        top_k: int = DEFAULT_EMBED_TOP_K,
        doc_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k semantically similar items, optionally filtered by doc_type."""
        clean_query = unicodedata.normalize("NFC", query).strip() if query else ""
        if self.index.ntotal == 0 or not clean_query or top_k <= 0:
            return []
        if doc_type is not None and not any(
            doc.get("type") == doc_type for doc in self.doc_map
        ):
            return []

        ntotal = int(self.index.ntotal)
        search_k = ntotal if doc_type else min(int(top_k), ntotal)

        query_vec = self._encode_texts([clean_query])
        distances, indices = self.index.search(query_vec, search_k)

        row_indices = indices[0]
        row_distances = distances[0]

        results: list[dict[str, Any]] = []
        for i, idx in enumerate(row_indices):
            idx_int = int(idx)
            if 0 <= idx_int < len(self.doc_map):
                doc = self.doc_map[idx_int]
                if doc_type is None or doc.get("type") == doc_type:
                    item = dict(doc)
                    item["score"] = float(row_distances[i])
                    results.append(item)
                    if len(results) >= top_k:
                        break

        return results

    def search_columns(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve top semantically matching database columns."""
        return self.search_similar_schema(query, top_k=top_k, doc_type="column")

    def search_rules(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Retrieve top semantically matching rulebook clauses."""
        return self.search_similar_schema(query, top_k=top_k, doc_type="rulebook")

    def search_readme(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Retrieve top semantically matching business README sections."""
        return self.search_similar_schema(query, top_k=top_k, doc_type="readme")

    def search_by_types(
        self,
        query: str,
        top_k_by_type: dict[str, int],
    ) -> dict[str, list[dict[str, Any]]]:
        """Encode the query once and fill multiple doc_type buckets in a single FAISS search."""
        results: dict[str, list[dict[str, Any]]] = {
            doc_type: [] for doc_type in top_k_by_type
        }
        clean_query = unicodedata.normalize("NFC", query).strip() if query else ""
        active_limits = {
            doc_type: int(limit)
            for doc_type, limit in top_k_by_type.items()
            if int(limit) > 0
        }
        if self.index.ntotal == 0 or not clean_query or not active_limits:
            return results
        available_types = {doc.get("type") for doc in self.doc_map}
        active_limits = {
            dtype: limit
            for dtype, limit in active_limits.items()
            if dtype in available_types
        }
        if not active_limits:
            return results

        query_vec = self._encode_texts([clean_query])
        distances, indices = self.index.search(query_vec, int(self.index.ntotal))

        row_indices = indices[0]
        row_distances = distances[0]
        remaining = len(active_limits)

        for i, idx in enumerate(row_indices):
            idx_int = int(idx)
            if 0 <= idx_int < len(self.doc_map):
                doc = self.doc_map[idx_int]
                dtype = doc.get("type")
                if dtype in active_limits and len(results[dtype]) < active_limits[dtype]:
                    item = dict(doc)
                    item["score"] = float(row_distances[i])
                    results[dtype].append(item)
                    if len(results[dtype]) == active_limits[dtype]:
                        remaining -= 1
                        if remaining == 0:
                            break

        return results

    def merge(self, other: SemanticVectorIndexer) -> int:
        """Merge another indexer's documents and vectors without re-encoding.

        Reconstructs existing vectors directly from ``other.index`` and appends only
        deduplicated ``(type, key)`` entries.
        """
        other_total = int(other.index.ntotal)
        if other_total == 0 or not other.doc_map:
            return 0
        if other_total != len(other.doc_map):
            raise ValueError(
                f"Cannot merge corrupted index: ntotal ({other_total}) != len(doc_map) ({len(other.doc_map)})."
            )

        other_dim = int(other.index.d)
        if self.index.ntotal == 0:
            self.dimension = other_dim
            self.index = faiss.IndexFlatIP(self.dimension)
        elif int(self.index.d) != other_dim:
            raise ValueError(
                f"Cannot merge indexes with mismatched dimensions: {self.index.d} != {other_dim}."
            )

        existing_ids: set[tuple[Any, Any]] = {
            (d.get("type"), d.get("key")) for d in self.doc_map
        }
        new_indices: list[int] = []
        new_docs: list[dict[str, Any]] = []

        for row_idx, doc in enumerate(other.doc_map):
            doc_id = (doc.get("type"), doc.get("key"))
            if doc_id not in existing_ids:
                existing_ids.add(doc_id)
                new_indices.append(row_idx)
                new_docs.append(dict(doc))

        if not new_indices:
            return 0

        other_vecs = other.index.reconstruct_n(0, other_total)
        selected_vecs = np.ascontiguousarray(other_vecs[new_indices], dtype=np.float32)
        self.index.add(selected_vecs)
        self.doc_map.extend(new_docs)
        return len(new_docs)

    def save(self, target_dir: str | Path) -> None:
        """Persist FAISS index, doc_map.json, and vector_meta.json to disk."""
        out_dir = Path(target_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        index_file = out_dir / "index.faiss"
        doc_map_file = out_dir / "doc_map.json"
        meta_file = out_dir / "vector_meta.json"

        faiss.write_index(self.index, str(index_file))

        with open(doc_map_file, "w", encoding="utf-8") as f:
            json.dump(self.doc_map, f, ensure_ascii=False, indent=2)

        metadata = {
            "dimension": int(self.dimension),
            "model_path": self.model_path,
            "max_length": int(self.max_length),
            "batch_size": int(self.batch_size),
            "total_docs": len(self.doc_map),
        }
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(
        cls,
        target_dir: str | Path,
        model_path: str | None = None,
        embedder: Any | None = None,
    ) -> SemanticVectorIndexer:
        """Load a persisted FAISS index and metadata from disk."""
        in_dir = Path(target_dir)
        index_file = in_dir / "index.faiss"
        doc_map_file = in_dir / "doc_map.json"
        meta_file = in_dir / "vector_meta.json"

        if not index_file.is_file():
            raise FileNotFoundError(f"FAISS index file not found: {index_file}")
        if not doc_map_file.is_file():
            raise FileNotFoundError(f"Doc map file not found: {doc_map_file}")

        saved_model_path = DEFAULT_EMBED_MODEL_PATH
        max_length = DEFAULT_EMBED_MAX_LENGTH
        batch_size = DEFAULT_EMBED_BATCH_SIZE
        if meta_file.is_file():
            with open(meta_file, encoding="utf-8") as f:
                meta = json.load(f)
                saved_model_path = meta.get("model_path", DEFAULT_EMBED_MODEL_PATH)
                max_length = int(meta.get("max_length", DEFAULT_EMBED_MAX_LENGTH))
                batch_size = int(meta.get("batch_size", DEFAULT_EMBED_BATCH_SIZE))

        resolved_model_path = model_path if model_path is not None else saved_model_path

        indexer = cls(
            model_path=resolved_model_path,
            embedder=embedder,
            batch_size=batch_size,
            max_length=max_length,
        )

        indexer.index = faiss.read_index(str(index_file))
        with open(doc_map_file, encoding="utf-8") as f:
            loaded_doc_map = json.load(f)

        if not isinstance(loaded_doc_map, list):
            raise TypeError(f"Invalid doc_map format in {doc_map_file}: expected list.")

        if int(indexer.index.ntotal) != len(loaded_doc_map):
            raise ValueError(
                f"Corrupted vector index in {in_dir}: FAISS ntotal ({indexer.index.ntotal}) "
                f"!= len(doc_map) ({len(loaded_doc_map)})."
            )

        indexer.doc_map = loaded_doc_map
        indexer.dimension = int(indexer.index.d)
        return indexer


__all__ = [
    "EmbedderProtocol",
    "SemanticVectorIndexer",
    "clear_embedder_cache",
    "get_embedder_cache_size",
    "parse_markdown_hierarchical",
    "recursive_split_paragraph",
]
