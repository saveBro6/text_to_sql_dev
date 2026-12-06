"""Orchestration and caching pipeline for database profiling and dual indexing.

Coordinates tabular ingestion, in-place SQLite cleaning, raw statistical profiling,
LLM semantic summarization, HybridValueIndexer (SQLite FTS5 + trigram fuzzy search),
and SemanticVectorIndexer (FAISS cosine retrieval) with atomic disk caching and
split-level calendar reuse.
"""

from __future__ import annotations

import contextlib
import gc
import json
import os
import re
import sqlite3
import tempfile
import time
import unicodedata
from pathlib import Path
from types import TracebackType
from typing import Any, Self, TypedDict

from zaic_2026_datamate.constants import (
    DEFAULT_EMBED_GPU_UTIL,
    DEFAULT_EMBED_MODEL_PATH,
    DEFAULT_PROFILE_CACHE_DIR,
    DEFAULT_VALUE_LOOKUP_THRESHOLD,
    PROFILE_CACHE_FORMAT_VERSION,
)
from zaic_2026_datamate.ingestion import ingest_business, resolve_split_paths
from zaic_2026_datamate.profiling.profile_summarizer import (
    LLMEngineProtocol,
    ProcessedColumnMetadata,
    ProfileLLMSummarizer,
    create_engine,
    load_business_readme,
)
from zaic_2026_datamate.profiling.raw_profiler import (
    DatabaseProfile,
    RawDatabaseProfiler,
)
from zaic_2026_datamate.profiling.value_indexer import (
    HybridValueIndexer,
    ValueMatch,
)
from zaic_2026_datamate.profiling.vector_indexer import SemanticVectorIndexer

_NUMERIC_SUFFIX_RE: re.Pattern[str] = re.compile(r"^(?:.+_)?(\d+)$")


class CalendarArtifacts(TypedDict):
    """Cached split-level calendar metadata and prebuilt indexers."""

    metadata: dict[str, ProcessedColumnMetadata]
    raw_profile: DatabaseProfile | None
    value_indexer: HybridValueIndexer
    vector_indexer: SemanticVectorIndexer
    cache_dir: Path
    from_cache: bool


class ProfilingResult(TypedDict):
    """Complete profiling and dual-indexing artifacts for a single business."""

    metadata: dict[str, ProcessedColumnMetadata]
    raw_profile: DatabaseProfile | None
    value_indexer: HybridValueIndexer
    vector_indexer: SemanticVectorIndexer
    db_path: Path | None
    cache_dir: Path
    from_cache: bool


def _write_json_atomic(path: Path, payload: Any) -> None:
    """Write a JSON document atomically via a temporary file in the target directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _read_json(path: Path) -> Any | None:
    """Safely load a JSON file, returning None if missing or malformed."""
    if not path.is_file():
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def _read_text_file(path: Path | None) -> str:
    """Safely read and NFC-normalize a UTF-8 text file, returning empty string if missing."""
    if path is None or not path.is_file():
        return ""
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
    except OSError:
        return ""
    return unicodedata.normalize("NFC", raw).strip()


def _is_valid_faiss_dir(faiss_dir: Path) -> bool:
    """Return True when a FAISS cache directory contains both index.faiss and doc_map.json."""
    return (
        faiss_dir.is_dir()
        and (faiss_dir / "index.faiss").is_file()
        and (faiss_dir / "doc_map.json").is_file()
    )


def _is_calendar_cache_valid(cache_dir: Path, vector_model_path: str) -> bool:
    """Check whether all split-level calendar cache artifacts exist and match config."""
    manifest = _read_json(cache_dir / "cache_manifest.json")
    if not isinstance(manifest, dict):
        return False
    if manifest.get("format_version") != PROFILE_CACHE_FORMAT_VERSION:
        return False
    if manifest.get("vector_model_path") != vector_model_path:
        return False

    meta_path = cache_dir / "calendar_metadata_profile.json"
    value_path = cache_dir / "calendar_value_index.sqlite"
    faiss_dir = cache_dir / "calendar_faiss_index"
    return (
        meta_path.is_file()
        and value_path.is_file()
        and _is_valid_faiss_dir(faiss_dir)
    )


def _release_llm_engine(engine: Any) -> None:
    """Shut down a vLLM engine and release CUDA memory before the embedding phase."""
    if engine is None:
        return

    llm = getattr(engine, "llm", None)
    if llm is not None:
        llm_engine = getattr(llm, "llm_engine", None)
        engine_core = getattr(llm_engine, "engine_core", None)
        shutdown = getattr(engine_core, "shutdown", None)
        if callable(shutdown):
            with contextlib.suppress(RuntimeError, OSError, AttributeError):
                shutdown()
        # Drop all strong local references before GC and CUDA cache reclamation
        shutdown = None
        engine_core = None
        llm_engine = None
        llm = None
        with contextlib.suppress(AttributeError, TypeError):
            delattr(engine, "llm")

    with contextlib.suppress(ImportError, AttributeError, RuntimeError):
        from vllm.distributed.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
        )

        destroy_model_parallel()
        destroy_distributed_environment()

    gc.collect()
    with contextlib.suppress(ImportError, AttributeError, RuntimeError):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()


def resolve_biz_dir(data_dir: Path, biz_id: str) -> Path | None:
    """Resolve a business directory by exact name or unambiguous numeric suffix.

    Matches exact direct child directory names first (e.g. 'biz_101', 'dev_001').
    When given a pure numeric identifier (e.g. '101' or '1'), scans actual
    subdirectories in data_dir without hardcoding any dataset-specific prefix and
    returns a match only when unambiguous.
    """
    cleaned = biz_id.strip()
    if not cleaned or not data_dir.is_dir():
        return None

    base = data_dir.resolve()
    exact = (base / cleaned).resolve()
    if exact.is_dir() and exact.parent == base:
        return exact

    if cleaned.isdigit():
        target_num = int(cleaned)
        matches: list[Path] = []
        for entry in sorted(base.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            match = _NUMERIC_SUFFIX_RE.match(entry.name)
            if match and int(match.group(1)) == target_num:
                matches.append(entry)
        if len(matches) == 1:
            return matches[0].resolve()

    return None


def _summarize_split_calendar(
    cal_path: Path,
    cache_dir: Path,
    llm_engine: LLMEngineProtocol | Any,
) -> tuple[DatabaseProfile, dict[str, ProcessedColumnMetadata]]:
    """Run Phase 1 (raw profiling + LLM summarization) for split-level calendar.csv."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "cache_manifest.json").unlink(missing_ok=True)

    raw_profile = RawDatabaseProfiler.profile_calendar(cal_path)
    _write_json_atomic(cache_dir / "calendar_raw_profile.json", raw_profile)

    summarizer = ProfileLLMSummarizer(llm_engine)
    metadata = summarizer.summarize_calendar(raw_profile)
    _write_json_atomic(cache_dir / "calendar_metadata_profile.json", metadata)
    return raw_profile, metadata


def _build_split_calendar_indexes(
    cal_path: Path,
    cache_dir: Path,
    raw_profile: DatabaseProfile | None,
    metadata: dict[str, ProcessedColumnMetadata],
    vector_model_path: str,
    embedder: Any | None = None,
    embed_gpu_memory_utilization: float | None = DEFAULT_EMBED_GPU_UTIL,
) -> CalendarArtifacts:
    """Run Phase 2 (value + vector indexing and manifest commit) for split-level calendar.csv."""
    value_path = cache_dir / "calendar_value_index.sqlite"
    faiss_dir = cache_dir / "calendar_faiss_index"
    manifest_path = cache_dir / "cache_manifest.json"

    value_indexer = HybridValueIndexer()
    try:
        value_indexer.build_index(metadata)
        value_indexer.save(value_path)

        vector_indexer = SemanticVectorIndexer(
            model_path=vector_model_path,
            embedder=embedder,
            gpu_memory_utilization=embed_gpu_memory_utilization,
        )
        vector_indexer.build_index(
            processed_metadata=metadata,
            rulebook_text="",
            readme_text="",
        )
        vector_indexer.save(faiss_dir)
    except BaseException:
        value_indexer.close()
        raise

    manifest = {
        "format_version": PROFILE_CACHE_FORMAT_VERSION,
        "calendar_path": str(cal_path),
        "vector_model_path": vector_model_path,
        "column_count": len(metadata),
        "value_count": value_indexer.indexed_count,
        "vector_doc_count": len(vector_indexer.doc_map),
    }
    _write_json_atomic(manifest_path, manifest)

    return {
        "metadata": metadata,
        "raw_profile": raw_profile,
        "value_indexer": value_indexer,
        "vector_indexer": vector_indexer,
        "cache_dir": cache_dir,
        "from_cache": False,
    }


def profile_split_calendar(
    calendar_path: str | Path,
    llm_engine: LLMEngineProtocol | Any | None = None,
    embedder: Any | None = None,
    vector_model_path: str = DEFAULT_EMBED_MODEL_PATH,
    embed_gpu_memory_utilization: float | None = DEFAULT_EMBED_GPU_UTIL,
    cache_dir: str | Path = DEFAULT_PROFILE_CACHE_DIR / "cache_calendar",
    force_rebuild: bool = False,
) -> CalendarArtifacts:
    """Profile split-level calendar.csv once and persist metadata and dual indexes.

    Args:
        calendar_path: Path to split-level calendar.csv.
        llm_engine: LLM engine conforming to LLMEngineProtocol. Optional when reloading
            from a valid disk cache.
        embedder: Optional pre-initialized embedder instance for FAISS indexing.
        vector_model_path: Embedding model path or HuggingFace repo ID.
        embed_gpu_memory_utilization: GPU memory fraction for vLLM pooling embedder.
        cache_dir: Directory where calendar cache artifacts are stored.
        force_rebuild: If True, regenerates all calendar artifacts ignoring cache.

    Returns:
        CalendarArtifacts containing metadata, raw_profile, value_indexer,
        vector_indexer, cache_dir, and from_cache flag.
    """
    cal_path = Path(calendar_path).resolve()
    if not cal_path.is_file():
        raise FileNotFoundError(f"Calendar file not found: {cal_path}")

    c_dir = Path(cache_dir).resolve()
    c_dir.mkdir(parents=True, exist_ok=True)

    raw_path = c_dir / "calendar_raw_profile.json"
    meta_path = c_dir / "calendar_metadata_profile.json"
    value_path = c_dir / "calendar_value_index.sqlite"
    faiss_dir = c_dir / "calendar_faiss_index"

    if not force_rebuild and _is_calendar_cache_valid(c_dir, vector_model_path):
        metadata = _read_json(meta_path)
        if isinstance(metadata, dict):
            value_indexer: HybridValueIndexer | None = None
            try:
                value_indexer = HybridValueIndexer.load(value_path)
                vector_indexer = SemanticVectorIndexer.load(
                    faiss_dir,
                    model_path=vector_model_path,
                    embedder=embedder,
                )
                if embed_gpu_memory_utilization is not None:
                    vector_indexer.gpu_memory_utilization = float(
                        embed_gpu_memory_utilization
                    )
                raw_loaded = _read_json(raw_path)
                raw_profile = raw_loaded if isinstance(raw_loaded, dict) else None
                return {
                    "metadata": metadata,
                    "raw_profile": raw_profile,
                    "value_indexer": value_indexer,
                    "vector_indexer": vector_indexer,
                    "cache_dir": c_dir,
                    "from_cache": True,
                }
            except (OSError, ValueError, TypeError, RuntimeError, sqlite3.Error):
                if value_indexer is not None:
                    value_indexer.close()
                if llm_engine is None:
                    raise
            except BaseException:
                if value_indexer is not None:
                    value_indexer.close()
                raise

    if llm_engine is None:
        raise ValueError(
            "llm_engine is required to build split calendar artifacts when cache is missing "
            "or force_rebuild=True."
        )

    raw_profile, metadata = _summarize_split_calendar(cal_path, c_dir, llm_engine)
    return _build_split_calendar_indexes(
        cal_path=cal_path,
        cache_dir=c_dir,
        raw_profile=raw_profile,
        metadata=metadata,
        vector_model_path=vector_model_path,
        embedder=embedder,
        embed_gpu_memory_utilization=embed_gpu_memory_utilization,
    )


class ProfilingOrchestrator:
    """Central orchestrator coordinating ingestion, cleaning, profiling, and dual indexing.

    By default, SemanticVectorIndexer indexes only database column profiles and skips
    chunking/embedding README.md and rulebook.md (controlled by index_readme and
    index_rulebook). Business README.md is still passed to ProfileLLMSummarizer for
    accurate Vietnamese column semantic summaries.
    """

    def __init__(
        self,
        business_dir: str | Path,
        llm_engine: LLMEngineProtocol | Any | None = None,
        rulebook_path: str | Path | None = None,
        embedder: Any | None = None,
        vector_model_path: str = DEFAULT_EMBED_MODEL_PATH,
        embed_gpu_memory_utilization: float | None = DEFAULT_EMBED_GPU_UTIL,
        cache_dir: str | Path | None = None,
        db_path: str | Path | None = None,
        calendar_path: str | Path | None = None,
        calendar_artifacts: CalendarArtifacts | None = None,
        calendar_metadata: dict[str, ProcessedColumnMetadata] | None = None,
        clean_db: bool = True,
        index_rulebook: bool = False,
        index_readme: bool = False,
    ) -> None:
        """Initialize ProfilingOrchestrator.

        Args:
            business_dir: Directory containing business tabular files and optional README.md.
            llm_engine: Optional LLM engine conforming to LLMEngineProtocol. May be None
                when reloading an existing valid cache from disk.
            rulebook_path: Optional path to dataset split rulebook.md.
            embedder: Optional pre-initialized embedder instance for FAISS indexing.
            vector_model_path: Embedding model path or HuggingFace repo ID.
            embed_gpu_memory_utilization: GPU memory fraction for vLLM pooling embedder.
            cache_dir: Cache directory for metadata and indexes
                (defaults to DEFAULT_PROFILE_CACHE_DIR / cache_<biz_name>).
            db_path: Optional pre-ingested SQLite database path. Cleaned in-place when
                clean_db=True, matching RawDatabaseProfiler's contract.
            calendar_path: Optional path to split calendar.csv. Auto-discovered if omitted.
            calendar_artifacts: Optional precomputed split-level CalendarArtifacts to avoid
                redundant calendar LLM calls and vector re-encoding across businesses.
            calendar_metadata: Optional precomputed split-level calendar metadata mapping
                used during Phase 1 summarization before calendar indexes are built.
            clean_db: If True, runs DatabaseCleaner in-place before raw profiling.
            index_rulebook: If True, chunks and embeds rulebook.md into FAISS. Defaults to False.
            index_readme: If True, chunks and embeds README.md into FAISS. Defaults to False.
        """
        self.business_dir = Path(business_dir).resolve()
        self.llm_engine = llm_engine
        self.rulebook_path = Path(rulebook_path).resolve() if rulebook_path else None
        self.embedder = embedder
        self.vector_model_path = vector_model_path
        self.embed_gpu_memory_utilization = embed_gpu_memory_utilization
        self.calendar_artifacts = calendar_artifacts
        self.calendar_metadata = (
            calendar_metadata
            if calendar_metadata is not None
            else (
                calendar_artifacts["metadata"]
                if calendar_artifacts is not None
                else None
            )
        )
        self.clean_db = bool(clean_db)
        self.index_rulebook = bool(index_rulebook)
        self.index_readme = bool(index_readme)

        cal_candidate = self.business_dir.parent.parent / "calendar.csv"
        self.calendar_path: Path | None = (
            Path(calendar_path).resolve()
            if calendar_path
            else (cal_candidate.resolve() if cal_candidate.is_file() else None)
        )

        if cache_dir is not None:
            self.cache_dir = Path(cache_dir).resolve()
        else:
            biz_name = self.business_dir.name or "default"
            self.cache_dir = (DEFAULT_PROFILE_CACHE_DIR / f"cache_{biz_name}").resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.db_path: Path | None = Path(db_path).resolve() if db_path else None
        self.raw_profile: DatabaseProfile | None = None
        self._pipeline_result: ProfilingResult | None = None

    def close(self) -> None:
        """Close the cached HybridValueIndexer connection if open."""
        if self._pipeline_result is not None:
            self._pipeline_result["value_indexer"].close()
            self._pipeline_result = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def _manifest_path(self) -> Path:
        return self.cache_dir / "cache_manifest.json"

    def _metadata_path(self) -> Path:
        return self.cache_dir / "metadata_profile.json"

    def _raw_profile_path(self) -> Path:
        return self.cache_dir / "raw_profile.json"

    def _value_index_path(self) -> Path:
        return self.cache_dir / "value_index.sqlite"

    def _faiss_dir(self) -> Path:
        return self.cache_dir / "faiss_index"

    def has_valid_cache(self) -> bool:
        """Return True if disk cache exists and matches the current configuration."""
        manifest = _read_json(self._manifest_path())
        if not isinstance(manifest, dict):
            return False
        if manifest.get("format_version") != PROFILE_CACHE_FORMAT_VERSION:
            return False
        if manifest.get("vector_model_path") != self.vector_model_path:
            return False
        if bool(manifest.get("index_rulebook")) != self.index_rulebook:
            return False
        if bool(manifest.get("index_readme")) != self.index_readme:
            return False

        return (
            self._metadata_path().is_file()
            and self._value_index_path().is_file()
            and _is_valid_faiss_dir(self._faiss_dir())
        )

    def _resolve_existing_db_path(self, manifest: dict[str, Any] | None = None) -> Path | None:
        """Locate an existing SQLite DB without triggering ingestion."""
        if self.db_path is not None and self.db_path.is_file():
            return self.db_path

        if manifest and isinstance(manifest.get("db_path"), str):
            manifest_db = Path(manifest["db_path"])
            if manifest_db.is_file():
                self.db_path = manifest_db.resolve()
                return self.db_path

        cached_db = self.cache_dir / f"{self.business_dir.name}.db"
        if cached_db.is_file():
            self.db_path = cached_db.resolve()
            return self.db_path

        return None

    def _get_or_ingest_db_path(self) -> Path:
        """Return an existing SQLite DB path or ingest business tabular files into SQLite."""
        existing = self._resolve_existing_db_path()
        if existing is not None:
            return existing

        created_db = ingest_business(
            business_dir=self.business_dir,
            output_dir=self.cache_dir,
            create_views=True,
            calendar_path=self.calendar_path,
        )
        self.db_path = Path(created_db).resolve()
        return self.db_path

    def _can_reuse_calendar_value_index(self, has_calendar_table: bool) -> bool:
        if not has_calendar_table or self.calendar_artifacts is None:
            return False
        cal_val = self.calendar_artifacts.get("value_indexer")
        return cal_val is not None and not getattr(cal_val, "_closed", False)

    def _can_reuse_calendar_vector_index(self, has_calendar_table: bool) -> bool:
        if not has_calendar_table or self.calendar_artifacts is None:
            return False
        cal_vec = self.calendar_artifacts.get("vector_indexer")
        return (
            cal_vec is not None
            and cal_vec.model_path == self.vector_model_path
        )

    def _store_result(self, result: ProfilingResult) -> ProfilingResult:
        """Replace cached in-memory result while closing any previous value indexer."""
        if (
            self._pipeline_result is not None
            and self._pipeline_result["value_indexer"] is not result["value_indexer"]
        ):
            self._pipeline_result["value_indexer"].close()
        self._pipeline_result = result
        return result

    def _load_from_disk_cache(self) -> ProfilingResult | None:
        """Attempt to load all persisted artifacts from disk cache."""
        manifest = _read_json(self._manifest_path())
        metadata = _read_json(self._metadata_path())
        if not isinstance(manifest, dict) or not isinstance(metadata, dict):
            return None

        value_indexer: HybridValueIndexer | None = None
        try:
            value_indexer = HybridValueIndexer.load(self._value_index_path())
            vector_indexer = SemanticVectorIndexer.load(
                self._faiss_dir(),
                model_path=self.vector_model_path,
                embedder=self.embedder,
            )
            if self.embed_gpu_memory_utilization is not None:
                vector_indexer.gpu_memory_utilization = float(
                    self.embed_gpu_memory_utilization
                )
        except (OSError, ValueError, TypeError, RuntimeError, sqlite3.Error):
            if value_indexer is not None:
                value_indexer.close()
            if self.llm_engine is None:
                raise
            return None
        except BaseException:
            if value_indexer is not None:
                value_indexer.close()
            raise

        raw_loaded = _read_json(self._raw_profile_path())
        raw_profile = raw_loaded if isinstance(raw_loaded, dict) else None
        self.raw_profile = raw_profile

        resolved_db = self._resolve_existing_db_path(manifest)
        if self.embedder is None and vector_indexer._embedder is not None:
            self.embedder = vector_indexer._embedder

        result: ProfilingResult = {
            "metadata": metadata,
            "raw_profile": raw_profile,
            "value_indexer": value_indexer,
            "vector_indexer": vector_indexer,
            "db_path": resolved_db,
            "cache_dir": self.cache_dir,
            "from_cache": True,
        }
        return self._store_result(result)

    def prepare_metadata(
        self,
    ) -> tuple[Path, DatabaseProfile, dict[str, ProcessedColumnMetadata]]:
        """Execute Phase 1: ingestion/cleaning, raw profiling, and LLM summarization."""
        if self.llm_engine is None:
            raise ValueError(
                f"llm_engine is required to build profiling artifacts for "
                f"'{self.business_dir.name}' when cache is missing or force_rebuild=True."
            )

        # Invalidate any prior manifest before overwriting artifacts to prevent mixed cache on interruption
        self._manifest_path().unlink(missing_ok=True)

        db_path = self._get_or_ingest_db_path()

        raw_profiler = RawDatabaseProfiler(
            db_path=db_path,
            clean_db=self.clean_db,
            calendar_path=self.calendar_path,
        )
        raw_profile = raw_profiler.profile_database()
        self.raw_profile = raw_profile
        _write_json_atomic(self._raw_profile_path(), raw_profile)

        readme_text = load_business_readme(self.business_dir)
        summarizer = ProfileLLMSummarizer(self.llm_engine)

        has_calendar_table = "calendar" in raw_profile.get("tables", {})
        precomputed_minimal: dict[str, str] = {}
        if has_calendar_table:
            if self.calendar_metadata is not None:
                for col_key, col_meta in self.calendar_metadata.items():
                    minimal = col_meta.get("minimal_profile")
                    if isinstance(minimal, str) and minimal.strip():
                        precomputed_minimal[col_key] = minimal
            else:
                cal_sub_profile: DatabaseProfile = {
                    "tables": {"calendar": raw_profile["tables"]["calendar"]},
                    "undocumented_joins": [],
                    "cleaning_report": None,
                }
                cal_meta = summarizer.summarize_calendar(cal_sub_profile)
                for col_key, col_meta in cal_meta.items():
                    minimal = col_meta.get("minimal_profile")
                    if isinstance(minimal, str) and minimal.strip():
                        precomputed_minimal[col_key] = minimal

        processed_metadata = summarizer.generate_profiles(
            raw_profile,
            readme_text,
            precomputed_minimal_profiles=precomputed_minimal or None,
        )
        _write_json_atomic(self._metadata_path(), processed_metadata)
        return db_path, raw_profile, processed_metadata

    def build_indexes(
        self,
        processed_metadata: dict[str, ProcessedColumnMetadata],
        raw_profile: DatabaseProfile | None = None,
        db_path: Path | None = None,
    ) -> ProfilingResult:
        """Execute Phase 2: build HybridValueIndexer + SemanticVectorIndexer and commit manifest."""
        resolved_db = db_path or self._resolve_existing_db_path()
        if resolved_db is not None:
            self.db_path = resolved_db
        if raw_profile is not None:
            self.raw_profile = raw_profile

        has_calendar_table = (
            "calendar" in raw_profile.get("tables", {})
            if isinstance(raw_profile, dict)
            else any(k.startswith("calendar.") for k in processed_metadata)
        )
        reuse_cal_val = self._can_reuse_calendar_value_index(has_calendar_table)
        reuse_cal_vec = self._can_reuse_calendar_vector_index(has_calendar_table)

        cal_keys = (
            set(self.calendar_artifacts["metadata"].keys())
            if self.calendar_artifacts is not None
            else set()
        )
        biz_only_metadata = (
            {k: v for k, v in processed_metadata.items() if k not in cal_keys}
            if (reuse_cal_val or reuse_cal_vec)
            else processed_metadata
        )

        value_indexer = HybridValueIndexer()
        try:
            value_indexer.build_index(
                biz_only_metadata if reuse_cal_val else processed_metadata
            )
            if reuse_cal_val and self.calendar_artifacts is not None:
                value_indexer.merge(self.calendar_artifacts["value_indexer"])
            value_indexer.save(self._value_index_path())

            rulebook_text = (
                _read_text_file(self.rulebook_path) if self.index_rulebook else ""
            )
            vector_readme_text = (
                load_business_readme(self.business_dir) if self.index_readme else ""
            )

            vector_indexer = SemanticVectorIndexer(
                model_path=self.vector_model_path,
                embedder=self.embedder,
                gpu_memory_utilization=self.embed_gpu_memory_utilization,
            )
            vector_indexer.build_index(
                processed_metadata=(
                    biz_only_metadata if reuse_cal_vec else processed_metadata
                ),
                rulebook_text=rulebook_text,
                readme_text=vector_readme_text,
            )
            if reuse_cal_vec and self.calendar_artifacts is not None:
                vector_indexer.merge(self.calendar_artifacts["vector_indexer"])
            vector_indexer.save(self._faiss_dir())
        except BaseException:
            value_indexer.close()
            raise

        if self.embedder is None and vector_indexer._embedder is not None:
            self.embedder = vector_indexer._embedder

        manifest = {
            "format_version": PROFILE_CACHE_FORMAT_VERSION,
            "business_id": self.business_dir.name,
            "db_path": str(resolved_db) if resolved_db is not None else None,
            "vector_model_path": self.vector_model_path,
            "index_rulebook": self.index_rulebook,
            "index_readme": self.index_readme,
            "column_count": len(processed_metadata),
            "value_count": value_indexer.indexed_count,
            "vector_doc_count": len(vector_indexer.doc_map),
        }
        _write_json_atomic(self._manifest_path(), manifest)

        result: ProfilingResult = {
            "metadata": processed_metadata,
            "raw_profile": self.raw_profile,
            "value_indexer": value_indexer,
            "vector_indexer": vector_indexer,
            "db_path": resolved_db,
            "cache_dir": self.cache_dir,
            "from_cache": False,
        }
        return self._store_result(result)

    def run_pipeline(self, force_rebuild: bool = False) -> ProfilingResult:
        """Execute or load the profiling and dual-indexing pipeline for this business.

        Args:
            force_rebuild: If True, regenerates all artifacts even if cached on disk.

        Returns:
            ProfilingResult dictionary with metadata, raw_profile, value_indexer,
            vector_indexer, db_path, cache_dir, and from_cache.
        """
        if not force_rebuild and self._pipeline_result is not None:
            return self._pipeline_result

        if not force_rebuild and self.has_valid_cache():
            loaded = self._load_from_disk_cache()
            if loaded is not None:
                return loaded

        db_path, raw_profile, processed_metadata = self.prepare_metadata()
        return self.build_indexes(
            processed_metadata=processed_metadata,
            raw_profile=raw_profile,
            db_path=db_path,
        )

    def query_values(self, entity_text: str, top_k: int = 5) -> list[ValueMatch]:
        """Query literal mentions against indexed column values with full match scores."""
        pipeline = self.run_pipeline()
        return pipeline["value_indexer"].query_matches(entity_text, top_k=top_k)

    def query_literals(self, entity_text: str, top_k: int = 5) -> list[tuple[str, str]]:
        """Query literal mentions returning (primary_col_key, raw_val) tuples."""
        pipeline = self.run_pipeline()
        return pipeline["value_indexer"].query_literal(entity_text, top_k=top_k)

    def lookup_value(
        self,
        entity_text: str,
        threshold: float = DEFAULT_VALUE_LOOKUP_THRESHOLD,
        top_k: int = 10,
    ) -> set[str]:
        """Return unique table.column keys matching entity_text at or above threshold."""
        pipeline = self.run_pipeline()
        return pipeline["value_indexer"].lookup_value(
            entity_text,
            threshold=threshold,
            top_k=top_k,
        )

    def search_columns(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Search top semantically matching database columns using FAISS."""
        pipeline = self.run_pipeline()
        return pipeline["vector_indexer"].search_columns(query, top_k=top_k)

    def search_rules(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Search top semantically matching rulebook clauses (empty if index_rulebook=False)."""
        pipeline = self.run_pipeline()
        return pipeline["vector_indexer"].search_rules(query, top_k=top_k)

    def search_readme(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Search top semantically matching README sections (empty if index_readme=False)."""
        pipeline = self.run_pipeline()
        return pipeline["vector_indexer"].search_readme(query, top_k=top_k)


def profile_split(
    split: str | Path = "train",
    biz_id: str | None = None,
    output_dir: str | Path | None = None,
    db_dir: str | Path | None = None,
    local: bool = False,
    model: str | None = None,
    vector_model_path: str = DEFAULT_EMBED_MODEL_PATH,
    embed_gpu_memory_utilization: float | None = DEFAULT_EMBED_GPU_UTIL,
    force_rebuild: bool = False,
    llm_engine: LLMEngineProtocol | Any | None = None,
    embedder: Any | None = None,
    clean_db: bool = True,
    index_rulebook: bool = False,
    index_readme: bool = False,
) -> dict[str, Any]:
    """Run two-phase profiling and dual indexing across one business or a dataset split.

    Executes in two GPU-isolated phases to avoid LLM + embedding VRAM contention:
      - Phase 1: Ingestion/cleaning, raw profiling, and LLM summarization for calendar
        and all uncached businesses, followed by shutting down the owned vLLM LLM
        engine and clearing CUDA memory.
      - Phase 2: HybridValueIndexer + SemanticVectorIndexer construction for calendar
        and all rebuilt businesses using the embedding model alone, closing every
        SQLite value indexer deterministically.
    """
    t_start = time.perf_counter()

    paths = resolve_split_paths(split, require_questions=False)
    split_dir: Path = paths["split_dir"]
    data_dir: Path = paths["data_dir"]
    rulebook_path: Path = paths["rulebook_path"]
    cal_path: Path | None = paths["calendar_path"]

    if biz_id:
        single_dir = resolve_biz_dir(data_dir, biz_id)
        if single_dir is None or not single_dir.is_dir():
            raise FileNotFoundError(
                f"Business directory not found for '{biz_id}' in {data_dir}"
            )
        biz_dirs = [single_dir]
    else:
        biz_dirs = sorted(
            [d for d in data_dir.iterdir() if d.is_dir()],
            key=lambda p: p.name,
        )
        if not biz_dirs:
            raise FileNotFoundError(f"No business directories found in {data_dir}")

    base_cache_dir = (
        Path(output_dir).resolve()
        if output_dir is not None
        else (DEFAULT_PROFILE_CACHE_DIR / split_dir.name).resolve()
    )
    base_cache_dir.mkdir(parents=True, exist_ok=True)
    resolved_db_dir = Path(db_dir).resolve() if db_dir is not None else None

    cal_cache_dir = base_cache_dir / "cache_calendar"
    has_calendar = bool(cal_path and cal_path.is_file())

    def _resolve_external_db(biz_name: str) -> Path | None:
        if resolved_db_dir is None:
            return None
        candidate = resolved_db_dir / f"{biz_name}.db"
        return candidate if candidate.is_file() else None

    # Determine which targets require rebuilding vs reloading from disk cache
    cal_needs_rebuild = bool(
        has_calendar
        and (force_rebuild or not _is_calendar_cache_valid(cal_cache_dir, vector_model_path))
    )
    biz_needs_rebuild: dict[str, bool] = {}
    for b_dir in biz_dirs:
        if force_rebuild:
            biz_needs_rebuild[b_dir.name] = True
            continue
        probe = ProfilingOrchestrator(
            business_dir=b_dir,
            llm_engine=None,
            rulebook_path=rulebook_path,
            vector_model_path=vector_model_path,
            cache_dir=base_cache_dir / f"cache_{b_dir.name}",
            db_path=_resolve_external_db(b_dir.name),
            calendar_path=cal_path if has_calendar else None,
            clean_db=clean_db,
            index_rulebook=index_rulebook,
            index_readme=index_readme,
        )
        biz_needs_rebuild[b_dir.name] = not probe.has_valid_cache()

    needs_llm = cal_needs_rebuild or any(biz_needs_rebuild.values())

    print(
        f"Initializing profiling for {split_dir.name} "
        f"({len(biz_dirs)} business(es), output={base_cache_dir})..."
    )

    cal_raw_profile: DatabaseProfile | None = None
    cal_metadata: dict[str, ProcessedColumnMetadata] | None = None
    phase1_biz_data: dict[
        str, tuple[Path, DatabaseProfile, dict[str, ProcessedColumnMetadata], float]
    ] = {}

    # Phase 1: Raw profiling + LLM summarization (LLM only on GPU)
    if needs_llm:
        owned_engine: Any | None = None
        active_engine = llm_engine
        if active_engine is None:
            owned_engine = create_engine(local=local, mode="summarize", model=model)
            active_engine = owned_engine

        try:
            if has_calendar and cal_path is not None:
                if cal_needs_rebuild:
                    t_cal = time.perf_counter()
                    cal_raw_profile, cal_metadata = _summarize_split_calendar(
                        cal_path, cal_cache_dir, active_engine
                    )
                    print(
                        f"[Phase 1] Calendar summarized in {time.perf_counter() - t_cal:.2f}s "
                        f"({len(cal_metadata)} columns)."
                    )
                else:
                    loaded_cal_meta = _read_json(
                        cal_cache_dir / "calendar_metadata_profile.json"
                    )
                    if isinstance(loaded_cal_meta, dict):
                        cal_metadata = loaded_cal_meta

            rebuild_dirs = [d for d in biz_dirs if biz_needs_rebuild[d.name]]
            for idx, b_dir in enumerate(rebuild_dirs, 1):
                t_b1 = time.perf_counter()
                b_cache = base_cache_dir / f"cache_{b_dir.name}"
                print(
                    f"[Phase 1 {idx}/{len(rebuild_dirs)}] Summarizing {b_dir.name}..."
                )
                with ProfilingOrchestrator(
                    business_dir=b_dir,
                    llm_engine=active_engine,
                    rulebook_path=rulebook_path,
                    vector_model_path=vector_model_path,
                    embed_gpu_memory_utilization=embed_gpu_memory_utilization,
                    cache_dir=b_cache,
                    db_path=_resolve_external_db(b_dir.name),
                    calendar_path=cal_path if has_calendar else None,
                    calendar_metadata=cal_metadata,
                    clean_db=clean_db,
                    index_rulebook=index_rulebook,
                    index_readme=index_readme,
                ) as orchestrator:
                    b_db, b_raw, b_meta = orchestrator.prepare_metadata()
                elapsed_p1 = time.perf_counter() - t_b1
                phase1_biz_data[b_dir.name] = (b_db, b_raw, b_meta, elapsed_p1)
                print(
                    f"     Summarized {len(b_meta)} columns in {elapsed_p1:.2f}s."
                )
        finally:
            if owned_engine is not None:
                _release_llm_engine(owned_engine)
                owned_engine = None
                active_engine = None
                print("[Phase 1] Released LLM engine memory before embedding phase.")

    # Phase 2: Dual indexing (HybridValueIndexer + SemanticVectorIndexer; embedder only on GPU)
    active_embedder = embedder
    calendar_artifacts: CalendarArtifacts | None = None
    total_columns = 0
    total_values = 0
    total_vector_docs = 0
    cache_hits = 0
    rebuilt = 0
    business_summaries: dict[str, dict[str, Any]] = {}

    try:
        if has_calendar and cal_path is not None:
            t_cal2 = time.perf_counter()
            if cal_needs_rebuild and cal_metadata is not None:
                calendar_artifacts = _build_split_calendar_indexes(
                    cal_path=cal_path,
                    cache_dir=cal_cache_dir,
                    raw_profile=cal_raw_profile,
                    metadata=cal_metadata,
                    vector_model_path=vector_model_path,
                    embedder=active_embedder,
                    embed_gpu_memory_utilization=embed_gpu_memory_utilization,
                )
            else:
                calendar_artifacts = profile_split_calendar(
                    calendar_path=cal_path,
                    llm_engine=None,
                    embedder=active_embedder,
                    vector_model_path=vector_model_path,
                    embed_gpu_memory_utilization=embed_gpu_memory_utilization,
                    cache_dir=cal_cache_dir,
                    force_rebuild=False,
                )
            if (
                active_embedder is None
                and calendar_artifacts["vector_indexer"]._embedder is not None
            ):
                active_embedder = calendar_artifacts["vector_indexer"]._embedder
            cal_status = "cached" if calendar_artifacts["from_cache"] else "rebuilt"
            print(
                f"[Phase 2] Calendar ({cal_status}) ready in {time.perf_counter() - t_cal2:.2f}s "
                f"({len(calendar_artifacts['metadata'])} columns, "
                f"{calendar_artifacts['value_indexer'].indexed_count} values, "
                f"{len(calendar_artifacts['vector_indexer'].doc_map)} docs)."
            )

        for idx, b_dir in enumerate(biz_dirs, 1):
            t_b2 = time.perf_counter()
            b_cache = base_cache_dir / f"cache_{b_dir.name}"
            print(f"[Phase 2 {idx}/{len(biz_dirs)}] Indexing {b_dir.name}...")

            with ProfilingOrchestrator(
                business_dir=b_dir,
                llm_engine=None,
                rulebook_path=rulebook_path,
                embedder=active_embedder,
                vector_model_path=vector_model_path,
                embed_gpu_memory_utilization=embed_gpu_memory_utilization,
                cache_dir=b_cache,
                db_path=_resolve_external_db(b_dir.name),
                calendar_path=cal_path if has_calendar else None,
                calendar_artifacts=calendar_artifacts,
                clean_db=clean_db,
                index_rulebook=index_rulebook,
                index_readme=index_readme,
            ) as orchestrator:
                if b_dir.name in phase1_biz_data:
                    b_db, b_raw, b_meta, elapsed_p1 = phase1_biz_data[b_dir.name]
                    pipe = orchestrator.build_indexes(
                        processed_metadata=b_meta,
                        raw_profile=b_raw,
                        db_path=b_db,
                    )
                else:
                    elapsed_p1 = 0.0
                    pipe = orchestrator.run_pipeline(force_rebuild=False)

                if active_embedder is None and orchestrator.embedder is not None:
                    active_embedder = orchestrator.embedder

                col_cnt = len(pipe["metadata"])
                val_cnt = pipe["value_indexer"].indexed_count
                vec_cnt = len(pipe["vector_indexer"].doc_map)
                was_cached = pipe["from_cache"]

                total_columns += col_cnt
                total_values += val_cnt
                total_vector_docs += vec_cnt
                if was_cached:
                    cache_hits += 1
                else:
                    rebuilt += 1

                elapsed_b = elapsed_p1 + (time.perf_counter() - t_b2)
                status = "cached" if was_cached else "rebuilt"
                business_summaries[b_dir.name] = {
                    "cache_dir": b_cache,
                    "db_path": pipe["db_path"],
                    "columns": col_cnt,
                    "values": val_cnt,
                    "vector_docs": vec_cnt,
                    "from_cache": was_cached,
                    "elapsed_seconds": elapsed_b,
                }
                print(
                    f"     Done ({status}) in {elapsed_b:.2f}s "
                    f"({col_cnt} columns, {val_cnt} values, {vec_cnt} docs)."
                )
    finally:
        if calendar_artifacts is not None:
            calendar_artifacts["value_indexer"].close()

    elapsed_total = time.perf_counter() - t_start
    print(
        f"Split profiling completed for {len(biz_dirs)} business(es) in {elapsed_total:.2f}s "
        f"(rebuilt={rebuilt}, cached={cache_hits}):"
    )
    print(f"  - Total metadata columns: {total_columns}")
    print(f"  - Total indexed values:   {total_values}")
    print(f"  - Total FAISS documents:  {total_vector_docs}")
    print(f"  - Average per business:   {elapsed_total / len(biz_dirs):.2f}s")

    return {
        "split": split_dir.name,
        "output_dir": base_cache_dir,
        "businesses": business_summaries,
        "total_columns": total_columns,
        "total_values": total_values,
        "total_vector_docs": total_vector_docs,
        "cache_hits": cache_hits,
        "rebuilt": rebuilt,
        "elapsed_seconds": elapsed_total,
    }


__all__ = [
    "CalendarArtifacts",
    "ProfilingOrchestrator",
    "ProfilingResult",
    "profile_split",
    "profile_split_calendar",
    "resolve_biz_dir",
]
