"""Unit and integration tests for ProfilingOrchestrator, calendar caching, and profiling CLI."""

from __future__ import annotations

import hashlib
import json
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import zaic_2026_datamate.constants as const_mod
import zaic_2026_datamate.profiling as prof_pkg
import zaic_2026_datamate.profiling.cli as cli_mod
import zaic_2026_datamate.profiling.profile_manager as pm_mod
from zaic_2026_datamate.constants import DEFAULT_CALENDAR_README
from zaic_2026_datamate.ingestion import ingest_business
from zaic_2026_datamate.profiling.profile_manager import (
    ProfilingOrchestrator,
    profile_split,
    profile_split_calendar,
    resolve_biz_dir,
)
from zaic_2026_datamate.profiling.profile_summarizer import ProfileLLMSummarizer
from zaic_2026_datamate.profiling.vector_indexer import SemanticVectorIndexer


def _hashed_bow_vector(text: str, dimension: int = 64) -> np.ndarray:
    """Create a deterministic token-bag float32 unit vector for offline tests."""
    vec = np.zeros(dimension, dtype=np.float32)
    tokens = [tok for tok in text.casefold().split() if tok]
    if not tokens:
        vec[0] = 1.0
        return vec
    for tok in tokens:
        digest = hashlib.md5(tok.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], byteorder="little") % dimension
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    else:
        vec[0] = 1.0
    return vec


class _StubSummarizeEngine:
    """Deterministic LLM stub conforming to LLMEngineProtocol (scoped to tests only)."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.summarized_columns: list[str] = []

    def generate(
        self,
        prompts: list[str] | str | list[list[dict[str, str]]],
        max_tokens: int | None = None,
        temperature: float = 0.0,
        stop: list[str] | None = None,
        seed: int | None = None,
        thinking_token_budget: int | None = None,
        mode: str | None = None,
        enable_thinking: bool | None = None,
        **kwargs: Any,
    ) -> list[str] | str:
        self.calls.append(
            {
                "prompts": prompts,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "mode": mode,
                "enable_thinking": enable_thinking,
            }
        )
        if isinstance(prompts, str):
            return "Tóm tắt thử nghiệm."

        outs: list[str] = []
        for item in prompts:
            user_text = item[-1]["content"] if isinstance(item, list) else str(item)
            tbl_name = "tbl"
            col_name = "col"
            if 'Bảng: "' in user_text:
                tbl_name = user_text.split('Bảng: "')[1].split('"')[0]
            if 'Cột: "' in user_text:
                col_name = user_text.split('Cột: "')[1].split('"')[0]
            self.summarized_columns.append(f"{tbl_name}.{col_name}")
            outs.append(
                f'Cột "{col_name}" thuộc bảng "{tbl_name}" phục vụ phân tích nghiệp vụ.'
            )
        return outs


class _StubEmbedder:
    """Deterministic dense embedder stub (scoped to tests only)."""

    def __init__(self, dimension: int = 64) -> None:
        self.dimension = dimension
        self.call_count = 0
        self.encoded_texts: list[str] = []

    def encode(
        self,
        sentences: list[str] | str,
        batch_size: int | None = None,
        max_length: int | None = None,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        _ = (batch_size, max_length, kwargs)
        self.call_count += 1
        inputs = [sentences] if isinstance(sentences, str) else list(sentences)
        self.encoded_texts.extend(inputs)
        if not inputs:
            vecs = np.zeros((0, self.dimension), dtype=np.float32)
        else:
            vecs = np.vstack(
                [_hashed_bow_vector(text, self.dimension) for text in inputs]
            ).astype(np.float32)
        return {"dense_vecs": vecs}


def _create_synthetic_split(root: Path, biz_names: list[str] | None = None) -> dict[str, Any]:
    """Create a realistic minimal competition split directory with CSVs, README, rulebook, and calendar."""
    split_dir = root / "mini_split"
    data_dir = split_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    cal_path = split_dir / "calendar.csv"
    cal_path.write_text(
        "date,weekday,lunar_day,lunar_month,lunar_year,lunar_leap,holiday\n"
        "2025-01-01,3,2,12,2024,0,Tết Dương lịch\n"
        "2025-01-02,4,3,12,2024,0,Ngày thường\n"
        "2025-01-29,3,1,1,2025,0,Tết Nguyên Đán\n",
        encoding="utf-8",
    )

    rulebook_path = split_dir / "rulebook.md"
    rulebook_path.write_text(
        "# Quy tắc tính toán\n\n"
        "## Doanh thu thuần\n"
        "Doanh thu thuần bằng tổng thành tiền trừ chiết khấu thương mại.\n\n"
        "## Ngày lễ\n"
        "Luôn nối bảng giao dịch với bảng calendar theo ngày dương lịch.\n",
        encoding="utf-8",
    )

    names = biz_names or ["shop_001"]
    biz_dirs: dict[str, Path] = {}
    for idx, name in enumerate(names, 1):
        b_dir = data_dir / name
        b_dir.mkdir(parents=True, exist_ok=True)
        (b_dir / "README.md").write_text(
            f"# Cửa hàng {name}\n\n"
            "## Mô tả nghiệp vụ\n"
            "Bảng orders lưu đơn bán hàng gồm mã đơn, ngày bán, tên sản phẩm và doanh thu VNĐ.\n",
            encoding="utf-8",
        )
        (b_dir / "orders.csv").write_text(
            "order_id,order_date,product_name,revenue\n"
            f"HD{idx:02d}1,2025-01-01,Cà phê sữa đá,45000\n"
            f"HD{idx:02d}2,2025-01-02,Trà đào cam sả,55000\n"
            f"HD{idx:02d}3,2025-01-29,Bánh mì thịt nướng,35000\n",
            encoding="utf-8",
        )
        biz_dirs[name] = b_dir

    return {
        "split_dir": split_dir,
        "data_dir": data_dir,
        "calendar_path": cal_path,
        "rulebook_path": rulebook_path,
        "biz_dirs": biz_dirs,
    }


def test_no_mock_classes_or_removed_flags_in_production_modules() -> None:
    """Verify production modules stay mock-free, __all__ is sorted, and CLI has exact 9 flags."""
    assert not hasattr(pm_mod, "MockLLMEngine")
    assert not hasattr(pm_mod, "MockEmbedder")
    assert not hasattr(cli_mod, "MockLLMEngine")
    assert not hasattr(cli_mod, "MockEmbedder")

    assert pm_mod.__all__ == sorted(pm_mod.__all__)
    assert prof_pkg.__all__ == sorted(prof_pkg.__all__)
    assert const_mod.__all__ == sorted(const_mod.__all__)

    parser = cli_mod.build_parser()
    option_dests = {
        action.dest for action in parser._actions if action.dest != "help"
    }
    assert option_dests == {
        "split",
        "biz_id",
        "output_dir",
        "db_dir",
        "local",
        "model",
        "linear_backend",
        "vector_model_path",
        "force_rebuild",
    }
    all_flags = {
        opt for action in parser._actions for opt in action.option_strings
    }
    assert "--mock" not in all_flags
    assert "--base-dir" not in all_flags
    assert "--stage" not in all_flags


def test_summarizer_reuses_precomputed_minimal_profiles() -> None:
    """Verify ProfileLLMSummarizer skips LLM calls for precomputed columns while composing maximal profiles."""
    engine = _StubSummarizeEngine()
    summarizer = ProfileLLMSummarizer(engine)
    db_profile: dict[str, Any] = {
        "tables": {
            "orders": {
                "row_count": 2,
                "is_view": False,
                "is_unified_view": False,
                "source_tables": [],
                "note": None,
                "columns": {
                    "order_date": {
                        "sqlite_type": "TEXT",
                        "null_count": 0,
                        "distinct_count": 2,
                        "is_unique": True,
                        "min_val": "2025-01-01",
                        "max_val": "2025-01-02",
                        "min_str_len": 10,
                        "max_str_len": 10,
                        "data_format": "ISO_DATE",
                        "is_json": False,
                        "is_fixed_length": True,
                        "is_free_text": False,
                        "top_10_samples": {"2025-01-01": 1, "2025-01-02": 1},
                        "sample_values": ["2025-01-01", "2025-01-02"],
                        "cleaned_from": None,
                        "unparsed_count": 0,
                    },
                },
            },
            "calendar": {
                "row_count": 2,
                "is_view": False,
                "is_unified_view": False,
                "source_tables": [],
                "note": None,
                "columns": {
                    "date": {
                        "sqlite_type": "TEXT",
                        "null_count": 0,
                        "distinct_count": 2,
                        "is_unique": True,
                        "min_val": "2025-01-01",
                        "max_val": "2025-01-02",
                        "min_str_len": 10,
                        "max_str_len": 10,
                        "data_format": "ISO_DATE",
                        "is_json": False,
                        "is_fixed_length": True,
                        "is_free_text": False,
                        "top_10_samples": {"2025-01-01": 1, "2025-01-02": 1},
                        "sample_values": ["2025-01-01", "2025-01-02"],
                        "cleaned_from": None,
                        "unparsed_count": 0,
                    },
                },
            },
        },
        "undocumented_joins": [
            {
                "col1": "orders.order_date",
                "col2": "calendar.date",
                "containment": 1.0,
                "jaccard": 1.0,
                "resemblance": 1.0,
                "overlap_count": 2,
                "is_col1_unique": False,
                "is_col2_unique": True,
            }
        ],
        "cleaning_report": None,
    }

    precomputed = {"calendar.date": 'Cột "date" lưu ngày Dương lịch dùng để tra cứu.'}
    meta = summarizer.generate_profiles(
        db_profile,
        business_readme="Đơn hàng bán lẻ.",
        precomputed_minimal_profiles=precomputed,
    )

    assert engine.summarized_columns == ["orders.order_date"]
    assert meta["calendar.date"]["minimal_profile"] == precomputed["calendar.date"]
    assert any(j["target"] == "calendar.date" for j in meta["orders.order_date"]["join_candidates"])
    assert any(j["target"] == "orders.order_date" for j in meta["calendar.date"]["join_candidates"])

    # When all columns are precomputed, zero LLM calls occur
    engine_zero = _StubSummarizeEngine()
    summarizer_zero = ProfileLLMSummarizer(engine_zero)
    all_precomputed = {
        "orders.order_date": 'Cột "order_date" lưu ngày đặt hàng.',
        "calendar.date": 'Cột "date" lưu ngày Dương lịch.',
    }
    meta_zero = summarizer_zero.generate_profiles(
        db_profile,
        business_readme="",
        precomputed_minimal_profiles=all_precomputed,
    )
    assert len(engine_zero.calls) == 0
    assert set(meta_zero.keys()) == {"orders.order_date", "calendar.date"}


def test_orchestrator_end_to_end_column_only_indexing(tmp_path: Path) -> None:
    """Verify full pipeline skips README/rulebook embedding by default while using README for LLM summaries."""
    env = _create_synthetic_split(tmp_path)
    engine = _StubSummarizeEngine()
    embedder = _StubEmbedder()
    cache_dir = tmp_path / "cache_shop_001"

    with ProfilingOrchestrator(
        business_dir=env["biz_dirs"]["shop_001"],
        llm_engine=engine,
        rulebook_path=env["rulebook_path"],
        embedder=embedder,
        cache_dir=cache_dir,
        calendar_path=env["calendar_path"],
    ) as orch:
        res = orch.run_pipeline()

        assert res["from_cache"] is False
        assert res["db_path"] is not None and res["db_path"].is_file()
        assert orch.db_path == res["db_path"]
        assert (cache_dir / "raw_profile.json").is_file()
        assert (cache_dir / "metadata_profile.json").is_file()
        assert (cache_dir / "value_index.sqlite").is_file()
        assert (cache_dir / "faiss_index" / "index.faiss").is_file()
        assert (cache_dir / "cache_manifest.json").is_file()

        # Verify README.md WAS used in LLM prompt for business columns, and calendar used DEFAULT_CALENDAR_README
        system_prompts = [
            msg_list[0]["content"]
            for call in engine.calls
            for msg_list in call["prompts"]
        ]
        assert any("Bảng orders lưu đơn bán hàng" in p for p in system_prompts)
        assert any(DEFAULT_CALENDAR_README in p for p in system_prompts)

        # Verify FAISS contains ONLY column documents (zero rulebook, zero readme)
        doc_types = {doc["type"] for doc in res["vector_indexer"].doc_map}
        assert doc_types == {"column"}

        # Column semantic search works
        col_hits = orch.search_columns("product_name Cà phê sữa đá", top_k=3)
        assert len(col_hits) > 0
        assert any(hit["key"] == "orders.product_name" for hit in col_hits)

        # Value literal search works (diacritic-stripped and fuzzy)
        val_matches = orch.query_values("Ca phe sua da", top_k=3)
        assert len(val_matches) > 0
        assert val_matches[0].raw_val == "Cà phê sữa đá"
        assert val_matches[0].col_key == "orders.product_name"
        assert orch.query_literals("Tra dao cam sa", top_k=1)[0] == (
            "orders.product_name",
            "Trà đào cam sả",
        )
        assert "orders.product_name" in orch.lookup_value("Banh mi thit nuong")

        # Join discovery between business date and calendar.date is preserved
        assert any(
            j["target"] == "calendar.date"
            for j in res["metadata"]["orders.order_date"]["join_candidates"]
        )

    # Exiting context manager closes underlying HybridValueIndexer SQLite connection
    with pytest.raises(RuntimeError, match="closed"):
        res["value_indexer"].query_matches("Cà phê sữa đá")


def test_orchestrator_disk_cache_hit_and_manifest_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cache reload requires no LLM/GPU, restores db_path, and invalidates on config mismatch."""
    env = _create_synthetic_split(tmp_path)
    cache_dir = tmp_path / "cache_biz"
    engine = _StubSummarizeEngine()
    embedder = _StubEmbedder()

    with ProfilingOrchestrator(
        business_dir=env["biz_dirs"]["shop_001"],
        llm_engine=engine,
        rulebook_path=env["rulebook_path"],
        embedder=embedder,
        cache_dir=cache_dir,
        calendar_path=env["calendar_path"],
    ) as orch1:
        res1 = orch1.run_pipeline()
        expected_db = res1["db_path"]

    # Reload from disk with llm_engine=None and embedder=None; ensure vLLM loader is never called
    def _fail_load_embedder(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("_load_embedding_model must not be called during disk cache reload")

    monkeypatch.setattr(SemanticVectorIndexer, "_load_embedding_model", _fail_load_embedder)

    with ProfilingOrchestrator(
        business_dir=env["biz_dirs"]["shop_001"],
        llm_engine=None,
        rulebook_path=env["rulebook_path"],
        embedder=None,
        cache_dir=cache_dir,
        calendar_path=env["calendar_path"],
    ) as orch2:
        assert orch2.has_valid_cache() is True
        res2 = orch2.run_pipeline()
        assert res2["from_cache"] is True
        assert res2["db_path"] == expected_db
        assert orch2.db_path == expected_db
        assert set(res2["metadata"].keys()) == set(res1["metadata"].keys())
        assert res2["value_indexer"].indexed_count == res1["value_indexer"].indexed_count
        assert len(res2["vector_indexer"].doc_map) == len(res1["vector_indexer"].doc_map)

    # Config mismatch (vector_model_path changed) invalidates cache
    with ProfilingOrchestrator(
        business_dir=env["biz_dirs"]["shop_001"],
        llm_engine=None,
        rulebook_path=env["rulebook_path"],
        embedder=embedder,
        vector_model_path="different/embed-model",
        cache_dir=cache_dir,
        calendar_path=env["calendar_path"],
    ) as orch_mismatch:
        assert orch_mismatch.has_valid_cache() is False
        with pytest.raises(ValueError, match="llm_engine is required"):
            orch_mismatch.run_pipeline()

    # Missing index.faiss invalidates cache and triggers clean rebuild
    (cache_dir / "faiss_index" / "index.faiss").unlink()
    engine2 = _StubSummarizeEngine()
    with ProfilingOrchestrator(
        business_dir=env["biz_dirs"]["shop_001"],
        llm_engine=engine2,
        rulebook_path=env["rulebook_path"],
        embedder=embedder,
        cache_dir=cache_dir,
        calendar_path=env["calendar_path"],
    ) as orch_rebuild:
        assert orch_rebuild.has_valid_cache() is False
        res_rebuilt = orch_rebuild.run_pipeline()
        assert res_rebuilt["from_cache"] is False
        assert len(engine2.calls) > 0


def test_orchestrator_reuses_external_db_path(tmp_path: Path) -> None:
    """Verify pre-ingested db_path is reused directly without duplicating the DB inside cache_dir."""
    env = _create_synthetic_split(tmp_path)
    external_db_dir = tmp_path / "pre_ingested"
    external_db = ingest_business(
        env["biz_dirs"]["shop_001"],
        output_dir=external_db_dir,
        create_views=True,
        calendar_path=env["calendar_path"],
    )
    cache_dir = tmp_path / "cache_ext"

    with ProfilingOrchestrator(
        business_dir=env["biz_dirs"]["shop_001"],
        llm_engine=_StubSummarizeEngine(),
        embedder=_StubEmbedder(),
        cache_dir=cache_dir,
        db_path=external_db,
        calendar_path=env["calendar_path"],
    ) as orch:
        res = orch.run_pipeline()
        assert res["db_path"] == external_db.resolve()
        assert not (cache_dir / "shop_001.db").exists()


def test_profile_split_calendar_caching_and_zero_redundant_work(tmp_path: Path) -> None:
    """Verify split calendar cache persists all artifacts and avoids calendar LLM/embedder work per business."""
    env = _create_synthetic_split(tmp_path)
    cal_cache_dir = tmp_path / "cache_calendar"

    cal_engine = _StubSummarizeEngine()
    cal_embedder = _StubEmbedder()
    cal_art = profile_split_calendar(
        calendar_path=env["calendar_path"],
        llm_engine=cal_engine,
        embedder=cal_embedder,
        cache_dir=cal_cache_dir,
    )
    try:
        assert cal_art["from_cache"] is False
        assert (cal_cache_dir / "calendar_raw_profile.json").is_file()
        assert (cal_cache_dir / "calendar_metadata_profile.json").is_file()
        assert (cal_cache_dir / "calendar_value_index.sqlite").is_file()
        assert (cal_cache_dir / "calendar_faiss_index" / "index.faiss").is_file()
        assert (cal_cache_dir / "cache_manifest.json").is_file()
        assert len(cal_engine.summarized_columns) == 7
        assert all(c.startswith("calendar.") for c in cal_engine.summarized_columns)

        # Reload from cache with llm_engine=None and verify 0 embedder calls
        probe_embedder = _StubEmbedder()
        cal_cached = profile_split_calendar(
            calendar_path=env["calendar_path"],
            llm_engine=None,
            embedder=probe_embedder,
            cache_dir=cal_cache_dir,
        )
        try:
            assert cal_cached["from_cache"] is True
            assert probe_embedder.call_count == 0
            assert set(cal_cached["metadata"].keys()) == set(cal_art["metadata"].keys())

            # Pass calendar_artifacts to business orchestrator -> 0 LLM & 0 embedder calls for calendar.*
            biz_engine = _StubSummarizeEngine()
            biz_embedder = _StubEmbedder()
            with ProfilingOrchestrator(
                business_dir=env["biz_dirs"]["shop_001"],
                llm_engine=biz_engine,
                embedder=biz_embedder,
                cache_dir=tmp_path / "cache_shop_001",
                calendar_path=env["calendar_path"],
                calendar_artifacts=cal_cached,
            ) as orch:
                res = orch.run_pipeline()
                assert not any(
                    col.startswith("calendar.") for col in biz_engine.summarized_columns
                )
                assert not any(
                    "Bảng calendar," in txt for txt in biz_embedder.encoded_texts
                )
                # Calendar metadata, joins, value index, and vector index are all merged
                assert "calendar.date" in res["metadata"]
                assert any(
                    j["target"] == "calendar.date"
                    for j in res["metadata"]["orders.order_date"]["join_candidates"]
                )
                assert "calendar.holiday" in orch.lookup_value("Tet Nguyen Dan")
                assert any(
                    doc["key"] == "calendar.holiday"
                    for doc in res["vector_indexer"].doc_map
                )
                assert {doc["type"] for doc in res["vector_indexer"].doc_map} == {"column"}
        finally:
            cal_cached["value_indexer"].close()
    finally:
        cal_art["value_indexer"].close()


def test_resolve_biz_dir_data_agnostic(tmp_path: Path) -> None:
    """Verify business directory resolution works across arbitrary prefixes without hardcoding."""
    data_dir = tmp_path / "data"
    (data_dir / "biz_101").mkdir(parents=True)
    (data_dir / "dev_001").mkdir(parents=True)
    (data_dir / "shop_042").mkdir(parents=True)

    assert resolve_biz_dir(data_dir, "biz_101") == (data_dir / "biz_101").resolve()
    assert resolve_biz_dir(data_dir, "dev_001") == (data_dir / "dev_001").resolve()
    assert resolve_biz_dir(data_dir, "101") == (data_dir / "biz_101").resolve()
    assert resolve_biz_dir(data_dir, "1") == (data_dir / "dev_001").resolve()
    assert resolve_biz_dir(data_dir, "42") == (data_dir / "shop_042").resolve()
    assert resolve_biz_dir(data_dir, "999") is None
    assert resolve_biz_dir(data_dir, "   ") is None

    # Ambiguous numeric suffix across two prefixes returns None
    (data_dir / "biz_001").mkdir(parents=True)
    assert resolve_biz_dir(data_dir, "1") is None
    assert resolve_biz_dir(data_dir, "biz_001") == (data_dir / "biz_001").resolve()

    # Path traversal and nonexistent data_dir return None safely
    assert resolve_biz_dir(data_dir, "..") is None
    assert resolve_biz_dir(data_dir, str(tmp_path)) is None
    assert resolve_biz_dir(data_dir, "biz_101/..") is None
    assert resolve_biz_dir(tmp_path / "does_not_exist", "101") is None
    assert resolve_biz_dir(tmp_path / "does_not_exist", "biz_101") is None


def test_corrupted_faiss_recovery_and_interrupted_rebuild_manifest_invalidation(
    tmp_path: Path,
) -> None:
    """Verify corrupted FAISS cache recovers safely without handle leaks and interrupted rebuilds invalidate manifest."""
    env = _create_synthetic_split(tmp_path)
    cache_dir = tmp_path / "cache_corrupt"
    cal_cache_dir = tmp_path / "cache_cal_corrupt"
    embedder = _StubEmbedder()

    # 1. Build valid business cache and calendar cache
    with ProfilingOrchestrator(
        business_dir=env["biz_dirs"]["shop_001"],
        llm_engine=_StubSummarizeEngine(),
        embedder=embedder,
        cache_dir=cache_dir,
        calendar_path=env["calendar_path"],
    ) as orch:
        orch.run_pipeline()

    cal_art = profile_split_calendar(
        calendar_path=env["calendar_path"],
        llm_engine=_StubSummarizeEngine(),
        embedder=embedder,
        cache_dir=cal_cache_dir,
    )
    cal_art["value_indexer"].close()

    # 2. Corrupt index.faiss in both caches (triggers RuntimeError from faiss.read_index)
    (cache_dir / "faiss_index" / "index.faiss").write_bytes(b"corrupted-faiss-bytes")
    (cal_cache_dir / "calendar_faiss_index" / "index.faiss").write_bytes(b"corrupted-faiss-bytes")

    # With llm_engine=None: raises RuntimeError cleanly (without leaving open state)
    with (
        ProfilingOrchestrator(
            business_dir=env["biz_dirs"]["shop_001"],
            llm_engine=None,
            embedder=embedder,
            cache_dir=cache_dir,
            calendar_path=env["calendar_path"],
        ) as orch_no_llm,
        pytest.raises(RuntimeError),
    ):
        orch_no_llm.run_pipeline()

    with pytest.raises(RuntimeError):
        profile_split_calendar(
            calendar_path=env["calendar_path"],
            llm_engine=None,
            embedder=embedder,
            cache_dir=cal_cache_dir,
        )

    # With llm_engine provided: falls back cleanly and rebuilds valid caches
    with ProfilingOrchestrator(
        business_dir=env["biz_dirs"]["shop_001"],
        llm_engine=_StubSummarizeEngine(),
        embedder=embedder,
        cache_dir=cache_dir,
        calendar_path=env["calendar_path"],
    ) as orch_recover:
        res_rec = orch_recover.run_pipeline()
        assert res_rec["from_cache"] is False
        assert orch_recover.has_valid_cache() is True

    cal_recovered = profile_split_calendar(
        calendar_path=env["calendar_path"],
        llm_engine=_StubSummarizeEngine(),
        embedder=embedder,
        cache_dir=cal_cache_dir,
    )
    try:
        assert cal_recovered["from_cache"] is False
    finally:
        cal_recovered["value_indexer"].close()

    # 3. Interrupted force_rebuild invalidates previous cache_manifest.json before failing
    class _FailingEmbedder:
        dimension = 64

        def encode(self, sentences: list[str] | str, **kwargs: Any) -> dict[str, np.ndarray]:
            _ = (sentences, kwargs)
            raise RuntimeError("Simulated GPU OOM during embedding")

    with ProfilingOrchestrator(
        business_dir=env["biz_dirs"]["shop_001"],
        llm_engine=_StubSummarizeEngine(),
        embedder=_FailingEmbedder(),
        cache_dir=cache_dir,
        calendar_path=env["calendar_path"],
    ) as orch_fail:
        assert orch_fail.has_valid_cache() is True
        with pytest.raises(RuntimeError, match="Simulated GPU OOM"):
            orch_fail.run_pipeline(force_rebuild=True)
        assert orch_fail.has_valid_cache() is False
        assert not (cache_dir / "cache_manifest.json").exists()

    with pytest.raises(RuntimeError, match="Simulated GPU OOM"):
        profile_split_calendar(
            calendar_path=env["calendar_path"],
            llm_engine=_StubSummarizeEngine(),
            embedder=_FailingEmbedder(),
            cache_dir=cal_cache_dir,
            force_rebuild=True,
        )
    assert not (cal_cache_dir / "cache_manifest.json").exists()


def test_profile_split_and_cli_main_lazy_llm_and_force_rebuild(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CLI main() runs split profiling, skips LLM on cache hit, and supports --biz-id/--force-rebuild."""
    env = _create_synthetic_split(tmp_path, biz_names=["shop_001", "shop_002"])
    out_dir = tmp_path / "profile_out"
    db_dir = tmp_path / "dbs"
    for name, b_dir in env["biz_dirs"].items():
        ingest_business(
            b_dir,
            output_dir=db_dir,
            create_views=True,
            calendar_path=env["calendar_path"],
        )

    created_engines: list[_StubSummarizeEngine] = []
    shared_embedder = _StubEmbedder()

    def _fake_create_engine(**kwargs: Any) -> _StubSummarizeEngine:
        eng = _StubSummarizeEngine()
        created_engines.append(eng)
        return eng

    def _fake_load_embedder(self: SemanticVectorIndexer, model_path: str, use_fp16: bool | None) -> _StubEmbedder:
        _ = (self, model_path, use_fp16)
        return shared_embedder

    monkeypatch.setattr(pm_mod, "create_engine", _fake_create_engine)
    monkeypatch.setattr(SemanticVectorIndexer, "_load_embedding_model", _fake_load_embedder)

    # First run: builds calendar once + both businesses
    cli_mod.main(
        [
            "--split",
            str(env["split_dir"]),
            "--output-dir",
            str(out_dir),
            "--db-dir",
            str(db_dir),
            "--local",
        ]
    )
    assert len(created_engines) == 1
    cal_cols = [c for c in created_engines[0].summarized_columns if c.startswith("calendar.")]
    assert len(cal_cols) == 7  # Calendar summarized ONCE across the entire 2-business split

    for name in ("shop_001", "shop_002"):
        doc_map = json.loads(
            (out_dir / f"cache_{name}" / "faiss_index" / "doc_map.json").read_text(encoding="utf-8")
        )
        assert {d["type"] for d in doc_map} == {"column"}
        assert (out_dir / f"cache_{name}" / "value_index.sqlite").is_file()

    # Second run (no --force-rebuild): full cache hit -> create_engine NOT called again
    summary_cached = profile_split(
        split=env["split_dir"],
        output_dir=out_dir,
        db_dir=db_dir,
    )
    assert len(created_engines) == 1
    assert summary_cached["cache_hits"] == 2
    assert summary_cached["rebuilt"] == 0

    # Third run: --biz-id 2 --force-rebuild rebuilds only shop_002
    cli_mod.main(
        [
            "--split",
            str(env["split_dir"]),
            "--biz-id",
            "2",
            "--output-dir",
            str(out_dir),
            "--db-dir",
            str(db_dir),
            "--force-rebuild",
        ]
    )
    assert len(created_engines) == 2
    assert any(c.startswith("orders.") for c in created_engines[1].summarized_columns)

    # Missing biz_id exits cleanly with code 1
    with pytest.raises(SystemExit) as exc_info:
        cli_mod.main(["--split", str(env["split_dir"]), "--biz-id", "missing_999"])
    assert exc_info.value.code == 1


def test_profile_split_two_phase_ordering_and_llm_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Phase 1 finishes all LLM calls and releases owned LLM before Phase 2 loads the embedder."""
    env = _create_synthetic_split(tmp_path, biz_names=["shop_001", "shop_002"])
    out_dir = tmp_path / "two_phase_out"
    events: list[str] = []
    shutdown_called = {"count": 0}

    class _TrackedLLMEngine(_StubSummarizeEngine):
        def __init__(self) -> None:
            super().__init__()
            self.llm = type(
                "_FakeVLLM",
                (),
                {
                    "llm_engine": type(
                        "_FakeEngine",
                        (),
                        {
                            "engine_core": type(
                                "_FakeCore",
                                (),
                                {
                                    "shutdown": staticmethod(
                                        lambda: shutdown_called.__setitem__(
                                            "count", shutdown_called["count"] + 1
                                        )
                                    )
                                },
                            )()
                        },
                    )()
                },
            )()

        def generate(self, prompts: Any, **kwargs: Any) -> list[str] | str:
            events.append("llm_generate")
            return super().generate(prompts, **kwargs)

    class _TrackedEmbedder(_StubEmbedder):
        def encode(self, sentences: list[str] | str, **kwargs: Any) -> dict[str, np.ndarray]:
            events.append("embed_encode")
            return super().encode(sentences, **kwargs)

    tracked_embedder = _TrackedEmbedder()
    orig_release = pm_mod._release_llm_engine
    llm_refs: list[weakref.ref[Any]] = []

    def _make_engine(**kwargs: Any) -> _TrackedLLMEngine:
        _ = kwargs
        eng = _TrackedLLMEngine()
        llm_refs.append(weakref.ref(eng.llm))
        return eng

    def _spy_release(engine: Any) -> None:
        events.append("release_llm")
        orig_release(engine)
        # Verify the underlying llm instance is already GC'd before _release_llm_engine returns
        assert llm_refs and llm_refs[-1]() is None

    monkeypatch.setattr(pm_mod, "create_engine", _make_engine)
    monkeypatch.setattr(pm_mod, "_release_llm_engine", _spy_release)
    monkeypatch.setattr(
        SemanticVectorIndexer,
        "_load_embedding_model",
        lambda self, model_path, use_fp16: (events.append("load_embedder"), tracked_embedder)[1],
    )

    summary = profile_split(split=env["split_dir"], output_dir=out_dir)

    assert summary["rebuilt"] == 2
    assert summary["cache_hits"] == 0
    assert shutdown_called["count"] == 1
    assert "release_llm" in events
    assert "load_embedder" in events

    release_idx = events.index("release_llm")
    load_embed_idx = events.index("load_embedder")
    last_llm_idx = max(i for i, ev in enumerate(events) if ev == "llm_generate")
    first_embed_idx = min(i for i, ev in enumerate(events) if ev == "embed_encode")

    # Strict phase separation: all LLM calls -> release_llm -> load_embedder -> all embed calls
    assert last_llm_idx < release_idx < load_embed_idx < first_embed_idx

    # Caller-provided external llm_engine must NOT be released by profile_split
    events.clear()
    ext_engine = _TrackedLLMEngine()
    profile_split(
        split=env["split_dir"],
        output_dir=tmp_path / "two_phase_ext_engine",
        llm_engine=ext_engine,
        embedder=tracked_embedder,
    )
    assert "release_llm" not in events
    assert hasattr(ext_engine, "llm")


def test_profile_split_forwards_linear_backend_and_uses_cache_v3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify profile_split forwards linear_backend, records summary_model, and invalidates v2 caches."""
    import zaic_2026_datamate.profiling.profile_manager as pm_mod
    from zaic_2026_datamate.constants import (
        DEFAULT_SUMMARY_MODEL,
        PROFILE_CACHE_FORMAT_VERSION,
    )

    assert PROFILE_CACHE_FORMAT_VERSION == 3

    env = _create_synthetic_split(tmp_path, biz_names=["shop_001"])
    out_dir = tmp_path / "cache_lb"
    captured: list[dict[str, Any]] = []

    def _spy_create_engine(**kwargs: Any) -> _StubSummarizeEngine:
        captured.append(dict(kwargs))
        eng = _StubSummarizeEngine()
        eng.model_name = kwargs.get("model") or DEFAULT_SUMMARY_MODEL  # type: ignore[attr-defined]
        return eng

    monkeypatch.setattr(pm_mod, "create_engine", _spy_create_engine)
    monkeypatch.setattr(pm_mod, "_release_llm_engine", lambda eng: None)

    summary = profile_split(
        split=env["split_dir"],
        biz_id="shop_001",
        output_dir=out_dir,
        linear_backend="flashinfer",
        embedder=_StubEmbedder(),
    )

    assert summary["rebuilt"] == 1
    assert len(captured) == 1
    assert captured[0]["mode"] == "summarize"
    assert captured[0]["linear_backend"] == "flashinfer"

    manifest_path = out_dir / "cache_shop_001" / "cache_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["format_version"] == 3
    assert manifest["summary_model"] == DEFAULT_SUMMARY_MODEL

    # Downgrade manifest to stale v2 -> next run must invalidate and rebuild automatically
    manifest["format_version"] = 2
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    summary_rebuilt = profile_split(
        split=env["split_dir"],
        biz_id="shop_001",
        output_dir=out_dir,
        embedder=_StubEmbedder(),
    )
    assert summary_rebuilt["rebuilt"] == 1
    assert summary_rebuilt["cache_hits"] == 0
    refreshed_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert refreshed_manifest["format_version"] == 3


