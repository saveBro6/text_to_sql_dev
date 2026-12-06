"""Unit and integration tests for SemanticVectorIndexer and Markdown chunking."""

from __future__ import annotations

import hashlib
import json
import sys
import unicodedata
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

import zaic_2026_datamate.profiling.vector_indexer as vi_mod
from zaic_2026_datamate.constants import (
    DEFAULT_EMBED_BATCH_SIZE,
    DEFAULT_EMBED_GPU_UTIL,
    DEFAULT_EMBED_MAX_LENGTH,
    DEFAULT_EMBED_MODEL_PATH,
    DEFAULT_EMBEDDING_DIM,
)
from zaic_2026_datamate.profiling.vector_indexer import (
    EmbedderProtocol,
    SemanticVectorIndexer,
    clear_embedder_cache,
    get_embedder_cache_size,
    parse_markdown_hierarchical,
    recursive_split_paragraph,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_RULEBOOK_PATH = REPO_ROOT / "dataset" / "train" / "rulebook.md"
REAL_DEV001_README_PATH = (
    REPO_ROOT / "dataset" / "public_test" / "data" / "dev_001" / "README.md"
)


def _hashed_bow_vector(text: str, dimension: int) -> np.ndarray:
    """Create a deterministic token-bag float32 vector for reproducible cosine ranking."""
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


class _StubEmbedder:
    """Deterministic test double implementing EmbedderProtocol (scoped to tests only)."""

    def __init__(
        self,
        dimension: int = 64,
        return_dict: bool = True,
        expose_dimension: bool = True,
    ) -> None:
        self._dim = dimension
        self.return_dict = return_dict
        self.call_count = 0
        self.calls: list[dict[str, Any]] = []
        if expose_dimension:
            self.dimension = dimension

    def encode(
        self,
        sentences: list[str] | str,
        batch_size: int | None = None,
        max_length: int | None = None,
        **kwargs: Any,
    ) -> dict[str, np.ndarray] | np.ndarray:
        self.call_count += 1
        inputs = [sentences] if isinstance(sentences, str) else list(sentences)
        self.calls.append({
            "sentences": inputs,
            "batch_size": batch_size,
            "max_length": max_length,
            "kwargs": kwargs,
        })
        if not inputs:
            vecs = np.zeros((0, self._dim), dtype=np.float32)
        else:
            vecs = np.vstack([_hashed_bow_vector(t, self._dim) for t in inputs]).astype(
                np.float32
            )
        if self.return_dict:
            return {"dense_vecs": vecs}
        return vecs


class _StubVLLMEmbedder:
    """Test double mimicking vLLM pooling LLM.embed() outputs and kwargs."""

    def __init__(
        self,
        dimension: int = 64,
        output_mode: str = "outputs_embedding",
    ) -> None:
        self._dim = dimension
        self.output_mode = output_mode
        self.call_count = 0
        self.calls: list[dict[str, Any]] = []

    def embed(
        self,
        texts: list[str],
        use_tqdm: bool = True,
        tokenization_kwargs: dict[str, Any] | None = None,
    ) -> list[Any]:
        self.call_count += 1
        self.calls.append({
            "texts": list(texts),
            "use_tqdm": use_tqdm,
            "tokenization_kwargs": tokenization_kwargs,
        })
        results: list[Any] = []
        for text in texts:
            vec = _hashed_bow_vector(text, self._dim).tolist()
            if self.output_mode == "outputs_embedding":
                results.append(SimpleNamespace(outputs=SimpleNamespace(embedding=vec)))
            elif self.output_mode == "outputs_data":
                results.append(SimpleNamespace(outputs=SimpleNamespace(data=vec)))
            elif self.output_mode == "direct_embedding":
                results.append(SimpleNamespace(embedding=vec))
            else:
                results.append(SimpleNamespace(unexpected=vec))
        return results


class _MinimalVLLMEmbedder:
    """Minimal embed() stub accepting only positional texts to verify TypeError fallback."""

    def __init__(self, dimension: int = 32) -> None:
        self._dim = dimension
        self.call_count = 0

    def embed(self, texts: list[str]) -> list[Any]:
        self.call_count += 1
        return [
            SimpleNamespace(embedding=_hashed_bow_vector(t, self._dim).tolist())
            for t in texts
        ]


def test_production_module_hygiene_and_exports() -> None:
    """Verify no MockEmbedder or local fallback helpers exist and __all__ is sorted."""
    assert not hasattr(vi_mod, "MockEmbedder")
    assert not hasattr(vi_mod, "get_embedding_model_candidates")
    assert vi_mod.__all__ == sorted(vi_mod.__all__)
    assert isinstance(_StubEmbedder(), EmbedderProtocol)


def test_load_embedding_model_direct_path_fp16_and_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify vllm.LLM receives direct model_path, runner='pooling', dtype, and cache works."""
    clear_embedder_cache()
    assert get_embedder_cache_size() == 0

    llm_calls: list[dict[str, Any]] = []

    class _FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            llm_calls.append(kwargs)
            self.kwargs = kwargs

    fake_vllm = ModuleType("vllm")
    fake_vllm.LLM = _FakeLLM  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setenv("EMBEDDING_MODEL_PATH", "/should/be/ignored/model")

    indexer_fp16 = SemanticVectorIndexer(use_fp16=True)
    engine_1 = indexer_fp16.embedder
    assert len(llm_calls) == 1
    assert llm_calls[0] == {
        "model": DEFAULT_EMBED_MODEL_PATH,
        "runner": "pooling",
        "dtype": "half",
        "max_model_len": DEFAULT_EMBED_MAX_LENGTH,
        "gpu_memory_utilization": DEFAULT_EMBED_GPU_UTIL,
        "enforce_eager": True,
        "trust_remote_code": True,
    }
    assert get_embedder_cache_size() == 1

    # Cache hit on identical configuration
    indexer_fp16_again = SemanticVectorIndexer(use_fp16=True, gpu_memory_utilization=None)
    assert indexer_fp16_again.embedder is engine_1
    assert len(llm_calls) == 1

    # Different dtype misses cache and loads float32
    indexer_fp32 = SemanticVectorIndexer(use_fp16=False)
    engine_2 = indexer_fp32.embedder
    assert engine_2 is not engine_1
    assert len(llm_calls) == 2
    assert llm_calls[1]["dtype"] == "float32"
    assert get_embedder_cache_size() == 2

    clear_embedder_cache()
    assert get_embedder_cache_size() == 0


def test_load_embedding_model_auto_dtype_from_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify use_fp16=None selects 'half' on CUDA and 'float32' on CPU."""
    clear_embedder_cache()
    llm_calls: list[dict[str, Any]] = []

    class _FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            llm_calls.append(kwargs)

    fake_vllm = ModuleType("vllm")
    fake_vllm.LLM = _FakeLLM  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    cuda_available = {"value": True}
    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: cuda_available["value"])  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    _ = SemanticVectorIndexer(use_fp16=None).embedder
    assert llm_calls[-1]["dtype"] == "half"

    cuda_available["value"] = False
    _ = SemanticVectorIndexer(use_fp16=None).embedder
    assert llm_calls[-1]["dtype"] == "float32"

    clear_embedder_cache()


def test_encode_texts_vllm_embed_kwargs_and_output_variants() -> None:
    """Verify .embed() kwargs, fallback, and all supported output object shapes."""
    vllm_stub = _StubVLLMEmbedder(dimension=48, output_mode="outputs_embedding")
    indexer = SemanticVectorIndexer(embedder=vllm_stub, max_length=2048)

    vecs = indexer._encode_texts(["doanh thu bán hàng", "công nợ khách hàng"])
    assert vecs.shape == (2, 48)
    assert vecs.dtype == np.float32
    assert vecs.flags["C_CONTIGUOUS"]
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)

    last_call = vllm_stub.calls[-1]
    assert last_call["use_tqdm"] is False
    assert last_call["tokenization_kwargs"] == {
        "truncation": True,
        "max_length": 2048,
    }

    for mode in ("outputs_data", "direct_embedding"):
        stub = _StubVLLMEmbedder(dimension=16, output_mode=mode)
        idx = SemanticVectorIndexer(embedder=stub)
        out = idx._encode_texts(["test"])
        assert out.shape == (1, 16)

    bad_stub = _StubVLLMEmbedder(dimension=16, output_mode="unknown")
    bad_idx = SemanticVectorIndexer(embedder=bad_stub)
    with pytest.raises(ValueError, match="Unrecognized vLLM embedder output format"):
        bad_idx._encode_texts(["bad"])

    minimal_stub = _MinimalVLLMEmbedder(dimension=32)
    min_idx = SemanticVectorIndexer(embedder=minimal_stub)
    min_out = min_idx._encode_texts(["fallback"])
    assert min_out.shape == (1, 32)


def test_encode_texts_encode_variants_and_errors() -> None:
    """Verify .encode() handles dict, ndarray, SentenceTransformer signature, and errors."""
    dict_stub = _StubEmbedder(dimension=32, return_dict=True)
    idx_dict = SemanticVectorIndexer(embedder=dict_stub, batch_size=16, max_length=512)
    vecs = idx_dict._encode_texts(["một", "hai"])
    assert vecs.shape == (2, 32)
    assert dict_stub.calls[-1]["batch_size"] == 16
    assert dict_stub.calls[-1]["max_length"] == 512
    assert "return_dense" not in dict_stub.calls[-1]["kwargs"]

    array_stub = _StubEmbedder(dimension=24, return_dict=False)
    idx_arr = SemanticVectorIndexer(embedder=array_stub)
    vecs_arr = idx_arr._encode_texts(["một"])
    assert vecs_arr.shape == (1, 24)

    # SentenceTransformer-like signature that rejects max_length and returns unnormalized 1D
    class _SentenceTransformerStub:
        def encode(self, sentences: list[str], batch_size: int = 32) -> np.ndarray:
            assert batch_size == 8
            return np.array([3.0, 4.0], dtype=np.float32)

    idx_st = SemanticVectorIndexer(embedder=_SentenceTransformerStub(), batch_size=8)
    vecs_st = idx_st._encode_texts(["single"])
    assert vecs_st.shape == (1, 2)
    assert np.allclose(vecs_st[0], [0.6, 0.8], atol=1e-5)

    # Empty input skips embedder
    empty_vecs = idx_dict._encode_texts([])
    assert empty_vecs.shape == (0, 32)

    # Unsupported embedder raises TypeError
    idx_invalid = SemanticVectorIndexer(embedder=object())
    with pytest.raises(TypeError, match="does not support 'embed' or 'encode'"):
        idx_invalid._encode_texts(["abc"])


def test_parse_markdown_nfc_code_blocks_and_h3_flush() -> None:
    """Verify NFC normalization, fenced code ignoring, H1 exclusion, and H3 flushing."""
    nfd_heading = unicodedata.normalize("NFD", "Cà phê")
    nfd_body = unicodedata.normalize("NFD", "Giá bán tính theo đơn vị cơ bản.")
    md = (
        "# Tài liệu gốc H1\n\n"
        "## 6. Theo ngành\n"
        "Luật chung của mục ngành.\n\n"
        "```sql\n"
        "# Comment inside code block must not become H1\n\n"
        "SELECT * FROM orders;\n"
        "```\n\n"
        "```inline_fence```\n\n"
        f"### {nfd_heading}\n"
        f"{nfd_body}\n\n"
        "### Nhà thuốc\n"
        "Thuốc kê đơn tính theo danh mục.\n"
    )
    chunks = parse_markdown_hierarchical(md, min_chunk_chars=500)

    # No H1 title dilution and no code block leakage
    for chunk in chunks:
        assert "Tài liệu gốc H1" not in chunk
        assert "SELECT * FROM orders" not in chunk
        assert "Comment inside code block" not in chunk
        assert "inline_fence" not in chunk
        assert chunk == unicodedata.normalize("NFC", chunk)

    # H3 sections must remain completely separated despite high min_chunk_chars
    coffee_chunks = [c for c in chunks if "Cà phê" in c]
    pharma_chunks = [c for c in chunks if "Nhà thuốc" in c]
    assert len(coffee_chunks) == 1
    assert len(pharma_chunks) == 1
    assert "Nhà thuốc" not in coffee_chunks[0]
    assert "Cà phê" not in pharma_chunks[0]
    assert coffee_chunks[0].startswith("[Mục: 6. Theo ngành > Cà phê]")
    assert pharma_chunks[0].startswith("[Mục: 6. Theo ngành > Nhà thuốc]")


def test_parse_markdown_table_splitting_thresholds_and_strict_separator() -> None:
    """Verify table row decomposition with default threshold=1 and intact mode for larger threshold."""
    md = (
        "## Luật bảng\n"
        "| Luật | Mặc định | Ghi chú |\n"
        "| :--- | :---: | ---: |\n"
        "| Size L | Kết thúc bằng (L) | Không phân biệt hoa thường |\n\n"
        "Dòng chứa | dấu --- gạch | không phải bảng.\n"
    )

    split_chunks = parse_markdown_hierarchical(md)
    assert any(
        c == "[Mục: Luật bảng] Luật: Size L -> Mặc định: Kết thúc bằng (L); Ghi chú: Không phân biệt hoa thường"
        for c in split_chunks
    )
    assert any("không phải bảng" in c for c in split_chunks)

    intact_chunks = parse_markdown_hierarchical(md, min_table_rows_for_split=3)
    assert any("| :--- | :---: | ---: |" in c for c in intact_chunks)


def test_nested_bullet_parent_context_preservation_synthetic() -> None:
    """Verify long nested bullet lists repeat their parent bullet on every split sub-chunk."""
    parent = "- **Quy đổi đơn vị**: số lượng ghi theo đơn vị của dòng:"
    children = [
        f"  - Sản phẩm số {idx:02d}: 1 thùng = {12 + idx} chai"
        for idx in range(1, 25)
    ]
    md = "## Quy ước\n- Dữ liệu đến cuối tháng.\n" + parent + "\n" + "\n".join(children)

    chunks = parse_markdown_hierarchical(md, max_chars=260, min_chunk_chars=50)
    conversion_chunks = [c for c in chunks if "Sản phẩm số" in c]
    assert len(conversion_chunks) >= 3
    for chunk in conversion_chunks:
        assert chunk.startswith("[Mục: Quy ước] " + parent)
    # Standalone bullet is preserved
    assert any("Dữ liệu đến cuối tháng." in c for c in chunks)

    # Direct call to recursive_split_paragraph also preserves parent bullet
    direct = recursive_split_paragraph(parent + "\n" + "\n".join(children), max_chars=240)
    assert len(direct) >= 3
    assert all(c.startswith(parent) for c in direct)


@pytest.mark.skipif(not REAL_RULEBOOK_PATH.is_file(), reason="Real rulebook.md not present")
def test_parse_markdown_real_rulebook_section_6() -> None:
    """Verify Section 6 H3 subsections in real rulebook.md stay isolated and cleanly decomposed."""
    text = REAL_RULEBOOK_PATH.read_text(encoding="utf-8")
    chunks = parse_markdown_hierarchical(text)

    cafe_chunks = [c for c in chunks if "[Mục: 6. Theo ngành > Cà phê]" in c]
    pharma_chunks = [c for c in chunks if "[Mục: 6. Theo ngành > Nhà thuốc]" in c]
    vlxd_chunks = [
        c for c in chunks if "[Mục: 6. Theo ngành > Vật liệu xây dựng]" in c
    ]

    assert len(cafe_chunks) == 1
    assert len(pharma_chunks) == 4
    assert len(vlxd_chunks) == 1
    for c in cafe_chunks + pharma_chunks + vlxd_chunks:
        assert "|---|" not in c
        assert "Luật:" in c and "-> Mặc định:" in c
    assert all("Nhà thuốc" not in c and "Vật liệu xây dựng" not in c for c in cafe_chunks)
    assert all("Cà phê" not in c and "Vật liệu xây dựng" not in c for c in pharma_chunks)


@pytest.mark.skipif(
    not REAL_DEV001_README_PATH.is_file(), reason="Real dev_001/README.md not present"
)
def test_parse_markdown_real_dev001_readme_nested_bullets() -> None:
    """Verify long unit-conversion bullet list in dev_001/README.md preserves parent bullet."""
    text = REAL_DEV001_README_PATH.read_text(encoding="utf-8")
    chunks = parse_markdown_hierarchical(text)

    parent_phrase = "- **Quy đổi đơn vị**: số lượng ghi theo đơn vị của dòng:"
    unit_chunks = [c for c in chunks if "1 thùng =" in c or "1 lốc =" in c]
    assert len(unit_chunks) >= 3
    for chunk in unit_chunks:
        assert parent_phrase in chunk
        assert chunk.startswith("[Mục: Quy ước] ")
    # First and last products are both present
    assert any("Coca Cola 330ml" in c for c in unit_chunks)
    assert any("Nhang Quảng Trí bó" in c for c in unit_chunks)


def test_build_index_input_shapes_vietnamese_template_and_dim_reconciliation() -> None:
    """Verify all 3 metadata input shapes, exact Vietnamese template, and dynamic dim sync."""
    long_sample = "Giá trị mẫu rất dài vượt quá bốn mươi ký tự để kiểm tra không bị cắt ngắn"
    flat_meta = {
        "ban_hang.Giá bán": {
            "minimal_profile": 'Cột "Giá bán" biểu thị đơn giá bán lẻ.',
            "maximal_profile": "Fallback maximal profile",
            "table_name": "ban_hang",
            "col_name": "Giá bán",
            "data_format": "INTEGER",
            "top_10_samples": {long_sample: 120, "": 5, "10000": 90},
            "sample_values": ["SHOULD_NOT_APPEAR"],
        },
        "ban_hang.Ghi chú": {
            "minimal_profile": "Cột ghi chú không có dấu chấm cuối",
            "table_name": "ban_hang",
            "col_name": "Ghi chú",
            "data_format": "STRING",
            "top_10_samples": {},
            "sample_values": ["IGNORED_FALLBACK_SAMPLE"],
        },
        "ban_hang.Mã SP": {
            "maximal_profile": "Mã sản phẩm duy nhất..",
            "top_10_samples": ["SP001", "   ", "SP002"],
        },
    }

    # Test lazy-like dimension reconciliation: start with default 1024, attach 48-d stub
    stub = _StubEmbedder(dimension=48, expose_dimension=False)
    indexer = SemanticVectorIndexer(embedder=None)
    assert indexer.dimension == DEFAULT_EMBEDDING_DIM
    indexer._embedder = stub

    count = indexer.build_index(flat_meta)
    assert count == 3
    assert indexer.dimension == 48
    assert indexer.index.d == 48
    assert indexer.index.ntotal == 3

    doc_by_key = {d["key"]: d for d in indexer.doc_map}
    assert doc_by_key["ban_hang.Giá bán"]["content"] == (
        f'Bảng ban_hang, cột Giá bán. Cột "Giá bán" biểu thị đơn giá bán lẻ. '
        f"Ví dụ: {long_sample}, 10000."
    )
    assert "SHOULD_NOT_APPEAR" not in doc_by_key["ban_hang.Giá bán"]["content"]
    assert set(doc_by_key["ban_hang.Giá bán"].keys()) == {
        "type",
        "key",
        "content",
        "table_name",
        "col_name",
        "data_format",
    }

    # No fallback to sample_values when top_10_samples is empty
    assert (
        doc_by_key["ban_hang.Ghi chú"]["content"]
        == "Bảng ban_hang, cột Ghi chú. Cột ghi chú không có dấu chấm cuối."
    )
    assert "IGNORED_FALLBACK_SAMPLE" not in doc_by_key["ban_hang.Ghi chú"]["content"]

    # Double periods normalized and list top_10_samples supported
    assert (
        doc_by_key["ban_hang.Mã SP"]["content"]
        == "Bảng ban_hang, cột Mã SP. Mã sản phẩm duy nhất. Ví dụ: SP001, SP002."
    )

    # Shape 2: {"metadata_profile": ...} and {"raw_profile": {"tables": ...}}
    idx_wrapped = SemanticVectorIndexer(embedder=_StubEmbedder(dimension=32))
    assert idx_wrapped.build_index({"metadata_profile": flat_meta}) == 3

    raw_profile = {
        "raw_profile": {
            "tables": {
                "don_hang": {
                    "columns": {
                        "ma_don": {
                            "minimal_profile": "Mã đơn hàng.",
                            "top_10_samples": {"DH01": 10},
                        }
                    }
                }
            }
        }
    }
    assert idx_wrapped.build_index(raw_profile) == 1
    assert idx_wrapped.doc_map[0]["key"] == "don_hang.ma_don"
    assert idx_wrapped.doc_map[0]["table_name"] == "don_hang"
    assert idx_wrapped.doc_map[0]["col_name"] == "ma_don"

    # Shape 3: DatabaseProfile with top-level "tables"
    db_profile = {
        "tables": {
            "khach_hang": {
                "columns": {
                    "ten_kh": {"maximal_profile": "Tên khách hàng."},
                }
            }
        }
    }
    assert idx_wrapped.build_index(db_profile) == 1
    assert idx_wrapped.doc_map[0]["key"] == "khach_hang.ten_kh"


def test_search_methods_and_single_pass_search_by_types() -> None:
    """Verify search_columns/rules/readme, shallow-copy safety, NFC query, and 1-pass search_by_types."""
    stub = _StubEmbedder(dimension=64)
    indexer = SemanticVectorIndexer(embedder=stub)

    meta = {
        "ban_hang.doanh_thu": {
            "minimal_profile": "Doanh thu bán hàng tính theo đơn vị tiền Việt Nam.",
            "top_10_samples": {"500000": 10},
        },
        "ban_hang.khach_hang": {
            "minimal_profile": "Tên khách hàng mua hàng tại cửa hàng.",
            "top_10_samples": {"Chị Lan": 5},
        },
    }
    rulebook = (
        "## 1. Đơn hàng và doanh thu\n"
        "| Luật | Mặc định |\n"
        "|---|---|\n"
        "| Doanh thu | Chỉ tính đơn không huỷ và không trả hàng |\n"
        "| Công nợ | Tính các đơn ghi nợ còn lại |\n"
    )
    readme = (
        "## Quy ước\n"
        "Cửa hàng bán cà phê và đồ uống mang đi với đơn vị ly.\n"
    )

    total = indexer.build_index(meta, rulebook_text=rulebook, readme_text=readme)
    assert total == 5

    # NFD query matches NFC indexed content
    nfd_query = unicodedata.normalize("NFD", "doanh thu đơn không huỷ")
    cols = indexer.search_columns(nfd_query, top_k=2)
    rules = indexer.search_rules(nfd_query, top_k=1)
    readmes = indexer.search_readme("cà phê đồ uống", top_k=1)

    assert len(cols) == 2
    assert all(item["type"] == "column" and "score" in item for item in cols)
    assert len(rules) == 1
    assert rules[0]["type"] == "rulebook"
    assert len(readmes) == 1
    assert readmes[0]["type"] == "readme"

    # Mutating returned dict does not mutate doc_map
    cols[0]["content"] = "MUTATED"
    assert all(d["content"] != "MUTATED" for d in indexer.doc_map)

    # Empty query returns []
    assert indexer.search_columns("   ") == []

    # search_by_types encodes the query EXACTLY ONCE
    calls_before = stub.call_count
    grouped = indexer.search_by_types(
        "doanh thu bán hàng cà phê",
        {"column": 1, "rulebook": 2, "readme": 1, "nonexistent": 3},
    )
    assert stub.call_count == calls_before + 1
    assert len(grouped["column"]) == 1
    assert len(grouped["rulebook"]) == 2
    assert len(grouped["readme"]) == 1
    assert grouped["nonexistent"] == []


def test_merge_zero_embedder_calls_dedup_and_dimension_guard() -> None:
    """Verify merge() uses reconstruct_n with 0 embedder calls, dedups by (type, key), and guards dim."""
    stub_a = _StubEmbedder(dimension=64)
    stub_b = _StubEmbedder(dimension=64)

    idx_a = SemanticVectorIndexer(embedder=stub_a)
    idx_b = SemanticVectorIndexer(embedder=stub_b)

    idx_a.build_index(
        {"ban_hang.ngay": {"minimal_profile": "Ngày bán hàng."}},
        rulebook_text="## 1. Luật\n| Luật | Mặc định |\n|---|---|\n| A | Quy tắc A |\n",
    )
    idx_b.build_index(
        {
            "ban_hang.ngay": {"minimal_profile": "Trùng key cột phải bỏ qua."},
            "calendar.date": {"minimal_profile": "Ngày dương lịch tra cứu."},
        },
        rulebook_text="## 1. Luật\n| Luật | Mặc định |\n|---|---|\n| A | Trùng rule_0 |\n",
        readme_text="## Lịch\nBảng lịch âm dương Việt Nam.\n",
    )

    calls_a_before = stub_a.call_count
    calls_b_before = stub_b.call_count

    added = idx_a.merge(idx_b)
    # Added calendar.date + readme_0; skipped duplicate column ban_hang.ngay & rulebook rule_0
    assert added == 2
    assert stub_a.call_count == calls_a_before
    assert stub_b.call_count == calls_b_before
    assert idx_a.index.ntotal == 4
    assert len(idx_a.doc_map) == 4

    # Same key under a different doc_type is NOT treated as duplicate
    idx_c = SemanticVectorIndexer(embedder=_StubEmbedder(dimension=64))
    idx_c.build_index({"rule_0": {"minimal_profile": "Cột trùng tên key với rule_0."}})
    assert idx_a.merge(idx_c) == 1
    assert idx_a.index.ntotal == 5

    # Merging into an empty target adopts source dimension with 0 embedder calls
    empty_stub = _StubEmbedder(dimension=128)
    empty_target = SemanticVectorIndexer(embedder=empty_stub)
    empty_calls_before = empty_stub.call_count
    adopted = empty_target.merge(idx_b)
    assert adopted == idx_b.index.ntotal
    assert empty_target.dimension == 64
    assert empty_target.index.d == 64
    assert empty_stub.call_count == empty_calls_before

    # Mismatched dimensions raise ValueError when both indexes are non-empty
    idx_other_dim = SemanticVectorIndexer(embedder=_StubEmbedder(dimension=32))
    idx_other_dim.build_index({"t.c": {"minimal_profile": "Khác chiều."}})
    with pytest.raises(ValueError, match="mismatched dimensions"):
        idx_a.merge(idx_other_dim)


def test_save_and_load_roundtrip_and_corruption_guards(tmp_path: Path) -> None:
    """Verify save/load persistence, metadata restoration, missing files, and corruption checks."""
    stub = _StubEmbedder(dimension=48)
    indexer = SemanticVectorIndexer(
        model_path="custom/vn-embed-model",
        embedder=stub,
        batch_size=16,
        max_length=1024,
    )
    indexer.build_index(
        {"sales.amount": {"minimal_profile": "Tổng tiền đơn hàng."}},
        readme_text="## Giới thiệu\nDữ liệu bán lẻ.\n",
    )

    save_dir = tmp_path / "vector_store"
    indexer.save(save_dir)

    assert (save_dir / "index.faiss").is_file()
    assert (save_dir / "doc_map.json").is_file()
    assert (save_dir / "vector_meta.json").is_file()

    meta_json = json.loads((save_dir / "vector_meta.json").read_text(encoding="utf-8"))
    assert meta_json == {
        "dimension": 48,
        "model_path": "custom/vn-embed-model",
        "max_length": 1024,
        "batch_size": 16,
        "total_docs": 2,
    }

    # Load without overrides restores saved model_path, max_length, batch_size, and dimension
    loaded = SemanticVectorIndexer.load(save_dir, embedder=stub)
    assert loaded.model_path == "custom/vn-embed-model"
    assert loaded.max_length == 1024
    assert loaded.batch_size == 16
    assert loaded.dimension == 48
    assert loaded.index.ntotal == 2
    assert loaded.doc_map == indexer.doc_map

    orig_hits = indexer.search_columns("Tổng tiền đơn hàng", top_k=1)
    loaded_hits = loaded.search_columns("Tổng tiền đơn hàng", top_k=1)
    assert loaded_hits[0]["key"] == orig_hits[0]["key"]
    assert np.isclose(loaded_hits[0]["score"], orig_hits[0]["score"], atol=1e-6)

    # Explicit model_path override works
    loaded_override = SemanticVectorIndexer.load(
        save_dir,
        model_path=DEFAULT_EMBED_MODEL_PATH,
        embedder=stub,
    )
    assert loaded_override.model_path == DEFAULT_EMBED_MODEL_PATH
    assert DEFAULT_EMBED_BATCH_SIZE == 32

    # Missing files raise FileNotFoundError
    with pytest.raises(FileNotFoundError, match="FAISS index file not found"):
        SemanticVectorIndexer.load(tmp_path / "missing_dir")

    missing_doc_dir = tmp_path / "missing_doc_map"
    indexer.save(missing_doc_dir)
    (missing_doc_dir / "doc_map.json").unlink()
    with pytest.raises(FileNotFoundError, match="Doc map file not found"):
        SemanticVectorIndexer.load(missing_doc_dir)

    # Corrupted doc_map length vs FAISS ntotal raises ValueError
    corrupted_dir = tmp_path / "corrupted"
    indexer.save(corrupted_dir)
    (corrupted_dir / "doc_map.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted vector index"):
        SemanticVectorIndexer.load(corrupted_dir, embedder=stub)
