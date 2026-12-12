"""Offline FAISS semantic vector indexer for database column profile matching.

Embeds database column profiles using AITeamVN/Vietnamese_Embedding_v2 via vLLM
(runner="pooling") and stores L2-normalized dense vectors in faiss.IndexFlatIP for
exact cosine similarity retrieval.
"""

from __future__ import annotations

import json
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
)

# Module-level cache keyed by (model_path, dtype, gpu_util, max_length, enforce_eager)
_EMBEDDER_CACHE: dict[tuple[str, str, float, int, bool], Any] = {}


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
    """Offline FAISS semantic vector indexer for Vietnamese SMB database columns.

    Indexes column descriptions using AITeamVN/Vietnamese_Embedding_v2 via vLLM
    pooling and FAISS IndexFlatIP.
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
    ) -> int:
        """Build the FAISS vector index over database column profiles.

        Args:
            processed_metadata: Column metadata mapping or profile container dictionary.

        Returns:
            Total number of indexed column documents added to FAISS.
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
]
