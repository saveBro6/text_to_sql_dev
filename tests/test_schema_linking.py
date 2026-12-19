"""Unit and integration tests for Task-Aligned Schema Linking (offline, deterministic)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from zaic_2026_datamate.constants import (
    DATA_INSTRUCTION_SEPARATION_DIRECTIVE,
    DEFAULT_LINKING_MAX_RETRIES,
    DEFAULT_LINKING_MAX_TOKENS,
    SCHEMA_LINKING_SYSTEM_PROMPT,
)
from zaic_2026_datamate.profiling.value_indexer import HybridValueIndexer
from zaic_2026_datamate.profiling.vector_indexer import SemanticVectorIndexer
from zaic_2026_datamate.schema_linking.cli import build_parser
from zaic_2026_datamate.schema_linking.column_signals import (
    get_full_distinct_values,
    is_status_column,
)
from zaic_2026_datamate.schema_linking.context_builder import (
    SchemaContextBuilder,
    _is_pure_temporal_phrase,
    extract_readme_business_notes,
    parse_case_spec,
)
from zaic_2026_datamate.schema_linking.task_aligned_linker import (
    TaskAlignedSchemaLinker,
    task_aligned_schema_linking,
)


class _DeterministicEmbedder:
    """Deterministic hashed bag-of-words embedder for offline FAISS tests."""

    def __init__(self, dimension: int = 64) -> None:
        self.dimension = dimension

    def _vec(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        tokens = [tok for tok in text.casefold().split() if tok]
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], byteorder="little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec

    def encode(
        self,
        sentences: list[str] | str,
        batch_size: int | None = None,
        max_length: int | None = None,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        _ = (batch_size, max_length, kwargs)
        inputs = [sentences] if isinstance(sentences, str) else list(sentences)
        if not inputs:
            return {"dense_vecs": np.zeros((0, self.dimension), dtype=np.float32)}
        vecs = np.vstack([self._vec(t) for t in inputs]).astype(np.float32)
        return {"dense_vecs": vecs}


class _StubSQLEngine:
    """Deterministic stub LLM engine recording batched calls and returning scripted SQL."""

    def __init__(self, wave_responses: list[list[str]] | None = None) -> None:
        self.wave_responses = wave_responses or []
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        prompts: Any,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        stop: list[str] | None = None,
        seed: int | None = None,
        enable_thinking: bool | None = None,
        **kwargs: Any,
    ) -> list[str]:
        wave_idx = len(self.calls)
        prompt_list = list(prompts) if isinstance(prompts, list) else [prompts]
        self.calls.append({
            "prompts": prompt_list,
            "batch_size": len(prompt_list),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stop": stop,
            "seed": seed,
            "enable_thinking": enable_thinking,
            "kwargs": kwargs,
        })
        if wave_idx < len(self.wave_responses):
            scripted = self.wave_responses[wave_idx]
            if len(scripted) >= len(prompt_list):
                return list(scripted[: len(prompt_list)])
            return [*scripted, *(["SELECT 1;"] * (len(prompt_list) - len(scripted)))]
        return ['SELECT T1."order_id" FROM "orders" AS T1;' for _ in prompt_list]


def _make_col_meta(
    table: str,
    col: str,
    *,
    sqlite_type: str = "TEXT",
    data_format: str = "STRING",
    minimal: str = "",
    maximal: str = "",
    is_unique: bool = False,
    is_free_text: bool = False,
    samples: list[str] | None = None,
    join_candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create a realistic ProcessedColumnMetadata dictionary for testing."""
    vals = samples or []
    return {
        "minimal_profile": minimal or f'Cột "{col}" thuộc bảng "{table}".',
        "maximal_profile": maximal or f'Cột "{col}" thuộc bảng "{table}" (chi tiết).',
        "table_name": table,
        "col_name": col,
        "sqlite_type": sqlite_type,
        "data_format": data_format,
        "cleaned_from": None,
        "unparsed_count": 0,
        "is_json": False,
        "is_fixed_length": data_format == "FIXED_CODE",
        "is_free_text": is_free_text,
        "min_str_len": None,
        "max_str_len": None,
        "null_count": 0,
        "distinct_count": len(set(vals)) or 10,
        "is_unique": is_unique,
        "min_val": None,
        "max_val": None,
        "top_10_samples": {v: 1 for v in vals[:10]},
        "sample_values": vals,
        "join_candidates": join_candidates or [],
    }


def _build_sample_schema() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build a multi-table Vietnamese SMB schema with joins and a bridge table."""
    metadata: dict[str, dict[str, Any]] = {
        "orders.order_id": _make_col_meta(
            "orders",
            "order_id",
            sqlite_type="TEXT",
            data_format="FIXED_CODE",
            minimal='Cột "order_id" là mã đơn hàng.',
            is_unique=True,
            samples=["DH001", "DH002"],
            join_candidates=[{"target": "order_items.order_id", "containment": 1.0}],
        ),
        "orders.order_date": _make_col_meta(
            "orders",
            "order_date",
            sqlite_type="TEXT",
            data_format="ISO_DATE",
            minimal='Cột "order_date" là ngày đặt đơn.',
            samples=["2026-05-01", "2026-05-02"],
        ),
        "orders.status": _make_col_meta(
            "orders",
            "status",
            sqlite_type="TEXT",
            data_format="STRING",
            minimal='Cột "status" là trạng thái đơn hàng.',
            samples=["Hoàn thành", "Đã hủy", "Đang giao"],
        ),
        "orders.customer_name": _make_col_meta(
            "orders",
            "customer_name",
            sqlite_type="TEXT",
            data_format="STRING",
            minimal='Cột "customer_name" là tên khách hàng.',
            samples=["Nguyễn Văn An", "Trần Thị Bình"],
        ),
        "order_items.item_line_id": _make_col_meta(
            "order_items",
            "item_line_id",
            sqlite_type="INTEGER",
            data_format="INTEGER",
            minimal='Cột "item_line_id" là khóa dòng chi tiết.',
            is_unique=True,
        ),
        "order_items.order_id": _make_col_meta(
            "order_items",
            "order_id",
            sqlite_type="TEXT",
            data_format="FIXED_CODE",
            minimal='Cột "order_id" liên kết đến bảng orders.',
            samples=["DH001", "DH002"],
            join_candidates=[{"target": "orders.order_id", "containment": 1.0}],
        ),
        "order_items.product_code": _make_col_meta(
            "order_items",
            "product_code",
            sqlite_type="TEXT",
            data_format="FIXED_CODE",
            minimal='Cột "product_code" là mã sản phẩm bán.',
            samples=["SP01", "SP02"],
            join_candidates=[{"target": "products.product_code", "containment": 1.0}],
        ),
        "order_items.line_revenue": _make_col_meta(
            "order_items",
            "line_revenue",
            sqlite_type="REAL",
            data_format="REAL",
            minimal='Cột "line_revenue" là thành tiền dòng hàng.',
        ),
        "products.product_code": _make_col_meta(
            "products",
            "product_code",
            sqlite_type="TEXT",
            data_format="FIXED_CODE",
            minimal='Cột "product_code" là mã duy nhất của sản phẩm.',
            is_unique=True,
            samples=["SP01", "SP02"],
        ),
        "products.product_name": _make_col_meta(
            "products",
            "product_name",
            sqlite_type="TEXT",
            data_format="STRING",
            minimal='Cột "product_name" là tên mặt hàng sản phẩm.',
            samples=["Trà sữa trân châu (L)", "Cà phê sữa đá (M)"],
        ),
        "products.category": _make_col_meta(
            "products",
            "category",
            sqlite_type="TEXT",
            data_format="STRING",
            minimal='Cột "category" là nhóm hàng hóa.',
            samples=["Đồ uống giải khát", "Cà phê rang xay"],
        ),
    }

    raw_profile: dict[str, Any] = {
        "tables": {
            "orders": {"row_count": 50, "is_view": False, "is_unified_view": False, "source_tables": [], "columns": {}},
            "order_items": {"row_count": 120, "is_view": False, "is_unified_view": False, "source_tables": [], "columns": {}},
            "products": {"row_count": 20, "is_view": False, "is_unified_view": False, "source_tables": [], "columns": {}},
        },
        "undocumented_joins": [
            {
                "col1": "order_items.order_id",
                "col2": "orders.order_id",
                "containment": 1.0,
                "jaccard": 0.95,
                "resemblance": 0.95,
                "overlap_count": 50,
            },
            {
                "col1": "order_items.product_code",
                "col2": "products.product_code",
                "containment": 1.0,
                "jaccard": 0.9,
                "resemblance": 0.9,
                "overlap_count": 20,
            },
        ],
    }
    return metadata, raw_profile


def _build_indexers(
    metadata: dict[str, Any],
) -> tuple[HybridValueIndexer, SemanticVectorIndexer]:
    """Build real HybridValueIndexer and SemanticVectorIndexer backed by deterministic embedder."""
    val_idx = HybridValueIndexer()
    val_idx.build_index(metadata)

    vec_idx = SemanticVectorIndexer(
        model_path="stub-embedder",
        embedder=_DeterministicEmbedder(dimension=64),
    )
    vec_idx.build_index(processed_metadata=metadata)
    return val_idx, vec_idx


# 1. parse_case_spec tests


def test_parse_case_spec_defaults_and_formats() -> None:
    assert parse_case_spec(None) == ["c", "e"]
    assert parse_case_spec("") == ["c", "e"]
    assert parse_case_spec("   ") == ["c", "e"]
    assert parse_case_spec("ce") == ["c", "e"]
    assert parse_case_spec("c,e") == ["c", "e"]
    assert parse_case_spec("abcde") == ["a", "b", "c", "d", "e"]
    assert parse_case_spec("case_c") == ["c"]
    assert parse_case_spec("case_c, case_e") == ["c", "e"]
    assert parse_case_spec(["case_c", "case_e"]) == ["c", "e"]
    assert parse_case_spec(("e", "c", "e")) == ["e", "c"]
    assert parse_case_spec({"e", "c"}) == ["c", "e"]


@pytest.mark.parametrize("bad_spec", ["z", "cz", "case_x", [], ["x"], "a,f"])
def test_parse_case_spec_invalid_raises(bad_spec: Any) -> None:
    with pytest.raises(ValueError):
        parse_case_spec(bad_spec)


# 2. extract_readme_business_notes tests


def test_extract_readme_business_notes_filters_listings_and_keeps_conventions() -> None:
    readme = """# Dữ liệu cửa hàng

Sổ chi tiết bán hàng: mỗi dòng là một dòng sản phẩm, thông tin đơn lặp lại.

## File
- `orders.xlsx`
- `products.csv`

## Tệp dữ liệu
- `inventory.csv`

## Cột trong `orders.xlsx`
- **order_id**: mã đơn
- **status**: trạng thái

## Bảng
- orders
- products

## Quy ước
- Doanh thu không tính đơn có trạng thái "Đã hủy".
- 1 thùng = 24 lon.

## Quy ước bảng giá
- Giá bán áp dụng theo thời điểm đặt hàng.

## Ghi chú
- Dữ liệu cập nhật đến 31/08/2026.
"""
    filtered = extract_readme_business_notes(readme)
    assert "mỗi dòng là một dòng sản phẩm" in filtered
    assert "1 thùng = 24 lon" in filtered
    assert "## Quy ước bảng giá" in filtered
    assert "## Ghi chú" in filtered
    assert "## File" not in filtered
    assert "## Tệp dữ liệu" not in filtered
    assert "## Cột trong" not in filtered
    assert "## Bảng" not in filtered

    bounded = extract_readme_business_notes(readme, max_chars=80)
    assert len(bounded) <= 80


def test_filtered_readme_notes_appear_in_both_case_c_and_case_e_system_messages() -> None:
    metadata, raw_profile = _build_sample_schema()
    val_idx, vec_idx = _build_indexers(metadata)
    try:
        readme = (
            "# Dữ liệu shop\n\n"
            "## File\n- `orders.csv`\n\n"
            "## Cột trong `orders.csv`\n- **order_id**: mã\n\n"
            "## Quy ước\n- Chỉ tính đơn Hoàn thành.\n"
        )
        builder = SchemaContextBuilder(enable_small_db_fast_path=False)
        variants = builder.build_variants(
            question="Tổng doanh thu của Trà sữa trân châu?",
            processed_metadata=metadata,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            raw_profile=raw_profile,
            business_readme=readme,
            cases="ce",
        )
        assert [v.case_name for v in variants] == ["case_c", "case_e"]
        for v in variants:
            sys_msg = v.messages[0]["content"]
            assert SCHEMA_LINKING_SYSTEM_PROMPT in sys_msg
            assert DATA_INSTRUCTION_SEPARATION_DIRECTIVE in sys_msg
            assert "Chỉ tính đơn Hoàn thành." in sys_msg
            assert "## File" in sys_msg
            assert "## Cột trong" in sys_msg
    finally:
        val_idx.close()


# 3. Prefix Caching invariant & clean DDL tests


def test_prefix_caching_invariant_across_questions_and_clean_ddl_format() -> None:
    metadata, raw_profile = _build_sample_schema()
    val_idx, vec_idx = _build_indexers(metadata)
    try:
        readme = "## Quy ước\n- Luôn loại đơn đã hủy.\n"
        builder = SchemaContextBuilder(enable_small_db_fast_path=False)

        v_q1 = builder.build_variants(
            question="Tổng doanh thu tháng 5/2026 là bao nhiêu?",
            processed_metadata=metadata,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            raw_profile=raw_profile,
            as_of_date="2026-05-31",
            business_readme=readme,
            cases="ce",
        )
        v_q2 = builder.build_variants(
            question="Khách hàng Nguyễn Văn An mua bao nhiêu đơn?",
            processed_metadata=metadata,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            raw_profile=raw_profile,
            as_of_date="2026-06-15",
            business_readme=readme,
            cases="ce",
        )

        # Case c system prompt (including full SQLite DDL) MUST be byte-for-byte identical
        assert v_q1[0].messages[0]["content"] == v_q2[0].messages[0]["content"]
        assert "CREATE TABLE" in v_q1[0].messages[0]["content"]

        # Case e system prompt is byte-for-byte identical; focused DDL lives in user message
        assert v_q1[1].messages[0]["content"] == v_q2[1].messages[0]["content"]
        assert "CREATE TABLE" in v_q1[1].messages[1]["content"]

        # Verify no XML wrapper tags in rendered prompts
        for variant in (*v_q1, *v_q2):
            assert "<database_schema>" not in variant.formatted_prompt
            assert "<output>" not in variant.formatted_prompt
    finally:
        val_idx.close()


# 4. as_of_date & full rulebook injection tests (non-fast-path / large DB)


def test_as_of_date_and_full_rulebook_in_system_when_normal_path() -> None:
    metadata, raw_profile = _build_sample_schema()
    val_idx, vec_idx = _build_indexers(metadata)
    rulebook = """# Rulebook

Mọi câu hỏi dùng as_of_date làm ngày hôm nay.

## 1. Đơn hàng và doanh thu
- Đơn tính vào doanh thu là đơn không hủy và không trả hàng.
- Tỉ lệ đơn hủy tính trên mọi đơn đặt trong kỳ.

## 2. Công nợ
- Tuổi nợ tính từ ngày đặt hàng.
- Đơn COD không phải khách nợ.

## 3. Kho và tồn kho
- Giá trị hàng tồn kho tính theo giá vốn đơn vị cơ bản.
"""
    try:
        builder = SchemaContextBuilder(enable_small_db_fast_path=False)
        variants = builder.build_variants(
            question="Tỉ lệ đơn hủy trong tháng này là bao nhiêu?",
            processed_metadata=metadata,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            raw_profile=raw_profile,
            as_of_date="2026-06-24",
            rulebook_text=rulebook,
            cases="ce",
        )
        case_c, case_e = variants
        assert "Ngày tham chiếu (as_of_date): 2026-06-24" in case_c.messages[1]["content"]
        assert "Ngày tham chiếu (as_of_date): 2026-06-24" in case_e.messages[1]["content"]
        assert "Quy tắc nghiệp vụ (Rulebook):" not in case_c.messages[0]["content"]
        assert "Quy tắc nghiệp vụ (Rulebook):" in case_e.messages[0]["content"]
        assert "Kho và tồn kho" in case_e.messages[0]["content"]
        assert "Quy tắc nghiệp vụ liên quan:" not in case_e.messages[1]["content"]
        assert case_e.extra_metadata["rulebook_in_system"] is True
        assert case_e.rulebook_context == rulebook.strip()
    finally:
        val_idx.close()


# 5. Small-DB Fast Path tests


def test_small_db_fast_path_collapses_ce_and_respects_threshold() -> None:
    metadata, raw_profile = _build_sample_schema()  # 11 columns total
    val_idx, vec_idx = _build_indexers(metadata)
    try:
        # 11 <= 25 -> collapses ("c", "e") to single case_e with full_schema + maximal_profile
        small_builder = SchemaContextBuilder(
            small_db_max_cols=25,
            enable_small_db_fast_path=True,
        )
        fast_variants = small_builder.build_variants(
            question="Doanh thu của 'Trà sữa trân châu (L)' là bao nhiêu?",
            processed_metadata=metadata,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            raw_profile=raw_profile,
            cases="ce",
        )
        assert len(fast_variants) == 1
        assert fast_variants[0].case_name == "case_e"
        assert fast_variants[0].profile_type == "maximal_profile"
        assert fast_variants[0].schema_cols == set(metadata.keys())
        assert fast_variants[0].extra_metadata.get("small_db_fast_path") is True
        assert any(
            g["canonical_value"] == "Trà sữa trân châu (L)"
            for g in fast_variants[0].grounded_literals
        )

        # 11 > 5 -> keeps both case_c and case_e
        large_builder = SchemaContextBuilder(
            small_db_max_cols=5,
            enable_small_db_fast_path=True,
        )
        two_variants = large_builder.build_variants(
            question="Doanh thu là bao nhiêu?",
            processed_metadata=metadata,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            raw_profile=raw_profile,
            cases="ce",
        )
        assert [v.case_name for v in two_variants] == ["case_c", "case_e"]
        assert all(not v.extra_metadata.get("small_db_fast_path") for v in two_variants)
    finally:
        val_idx.close()


# 6. Unified view preference tests


def test_unified_view_preference_hides_constituent_source_tables() -> None:
    metadata: dict[str, dict[str, Any]] = {
        "sales_all.order_id": _make_col_meta(
            "sales_all", "order_id", data_format="FIXED_CODE", samples=["HD01"]
        ),
        "sales_all.product_name": _make_col_meta(
            "sales_all", "product_name", samples=["Bánh mì thịt"]
        ),
        "sales_2025.order_id": _make_col_meta(
            "sales_2025", "order_id", data_format="FIXED_CODE", samples=["HD01"]
        ),
        "sales_2025.product_name": _make_col_meta(
            "sales_2025", "product_name", samples=["Bánh mì thịt"]
        ),
        "sales_2026.order_id": _make_col_meta(
            "sales_2026", "order_id", data_format="FIXED_CODE", samples=["HD02"]
        ),
        "sales_2026.product_name": _make_col_meta(
            "sales_2026", "product_name", samples=["Bánh mì thịt"]
        ),
    }
    raw_profile: dict[str, Any] = {
        "tables": {
            "sales_all": {
                "row_count": 200,
                "is_view": True,
                "is_unified_view": True,
                "source_tables": ["sales_2025", "sales_2026"],
                "columns": {},
            },
            "sales_2025": {
                "row_count": 100,
                "is_view": False,
                "is_unified_view": False,
                "source_tables": [],
                "columns": {},
            },
            "sales_2026": {
                "row_count": 100,
                "is_view": False,
                "is_unified_view": False,
                "source_tables": [],
                "columns": {},
            },
        },
        "undocumented_joins": [],
    }
    val_idx, vec_idx = _build_indexers(metadata)
    try:
        builder = SchemaContextBuilder(prefer_unified_views=True)
        all_cols = builder.get_all_tables_and_columns(metadata, raw_profile=raw_profile)
        assert all_cols == {"sales_all.order_id", "sales_all.product_name"}

        focused = builder.retrieve_focused_context(
            question="Bán bao nhiêu 'Bánh mì thịt'?",
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            processed_metadata=metadata,
            raw_profile=raw_profile,
        )
        assert all(not c.startswith(("sales_2025.", "sales_2026.")) for c in focused.focused_cols)
        assert "sales_all.product_name" in focused.focused_cols

        all_cols_unfiltered = builder.get_all_tables_and_columns(
            metadata,
            raw_profile=raw_profile,
            prefer_unified_views=False,
        )
        assert "sales_2025.order_id" in all_cols_unfiltered
        assert "sales_2026.order_id" in all_cols_unfiltered
    finally:
        val_idx.close()


# 7. TaskAlignedSchemaLinker tests


def test_linker_column_and_value_canonical_mismatch_retries_and_deterministic_kwargs() -> None:
    metadata, raw_profile = _build_sample_schema()
    val_idx, vec_idx = _build_indexers(metadata)
    try:
        # Wave 0:
        #   - Q1 (column mismatch): filters on orders.customer_name = 'Đồ uống giải khát'
        #     (actual DB column is products.category!)
        #   - Q2 (value canonical mismatch): filters on products.product_name = 'Tra sua tran chau L'
        #     (right column, but missing Vietnamese accents / parentheses vs 'Trà sữa trân châu (L)'!)
        # Wave 1 (single batched retry wave for both questions):
        #   - Q1 revised SQL uses products.category = 'Đồ uống giải khát'
        #   - Q2 revised SQL uses products.product_name = 'Trà sữa trân châu (L)'
        stub_llm = _StubSQLEngine(
            wave_responses=[
                [
                    'SELECT T1."order_id" FROM "orders" AS T1 WHERE T1."customer_name" = \'Đồ uống giải khát\';',
                    'SELECT T1."product_code" FROM "products" AS T1 WHERE T1."product_name" = \'Tra sua tran chau L\';',
                ],
                [
                    'SELECT T1."product_code" FROM "products" AS T1 WHERE T1."category" = \'Đồ uống giải khát\';',
                    'SELECT T1."product_code" FROM "products" AS T1 WHERE T1."product_name" = \'Trà sữa trân châu (L)\';',
                ],
            ]
        )
        builder = SchemaContextBuilder(small_db_max_cols=25, enable_small_db_fast_path=True)
        linker = TaskAlignedSchemaLinker(
            llm_engine=stub_llm,
            context_builder=builder,
            max_retries=1,
        )

        results = linker.link_batch(
            [
                {"id": "q1", "question": "Sản phẩm nhóm Đồ uống giải khát?", "as_of_date": "2026-06-01"},
                {"id": "q2", "question": "Mã của Trà sữa trân châu L?", "as_of_date": "2026-06-01"},
            ],
            processed_metadata=metadata,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            raw_profile=raw_profile,
            cases="ce",
        )

        # Exactly 2 batched LLM calls: Wave 0 (size 2) + Wave 1 retry (size 2)
        assert len(stub_llm.calls) == 2
        assert stub_llm.calls[0]["batch_size"] == 2
        assert stub_llm.calls[1]["batch_size"] == 2

        # Verify deterministic decoding kwargs on every wave without structured_outputs
        for call in stub_llm.calls:
            assert call["temperature"] == 0.0
            assert call["enable_thinking"] is False
            assert call["max_tokens"] == DEFAULT_LINKING_MAX_TOKENS
            assert "structured_outputs" not in call["kwargs"]

        # Verify retry prompts contain canonical DB value hints
        retry_q1_user = stub_llm.calls[1]["prompts"][0][1]["content"]
        retry_q2_user = stub_llm.calls[1]["prompts"][1][1]["content"]
        assert "products.category" in retry_q1_user
        assert "Đồ uống giải khát" in retry_q1_user
        assert "Trà sữa trân châu (L)" in retry_q2_user

        # Verify consolidated results
        assert results[0].total_retries == 1
        assert results[0].llm_calls == 2
        assert results[0].small_db_fast_path is True
        assert "products.category" in results[0].canonical_schema

        assert results[1].total_retries == 1
        assert results[1].llm_calls == 2
        assert "products.product_name" in results[1].canonical_schema
        assert any(
            g["canonical_value"] == "Trà sữa trân châu (L)"
            for g in results[1].grounded_literals
        )

        # Verify max_retries=0 prevents retry wave
        no_retry_llm = _StubSQLEngine(
            wave_responses=[
                [
                    'SELECT T1."order_id" FROM "orders" AS T1 WHERE T1."customer_name" = \'Đồ uống giải khát\';',
                ]
            ]
        )
        no_retry_linker = TaskAlignedSchemaLinker(
            llm_engine=no_retry_llm,
            context_builder=builder,
            max_retries=0,
        )
        res_no_retry = no_retry_linker.link_schema(
            question="Nhóm Đồ uống giải khát?",
            processed_metadata=metadata,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            raw_profile=raw_profile,
        )
        assert len(no_retry_llm.calls) == 1
        assert res_no_retry.total_retries == 0
        assert res_no_retry.llm_calls == 1
    finally:
        val_idx.close()


def test_preserve_linking_keys_bridge_table_closure_and_metadata_first() -> None:
    metadata, raw_profile = _build_sample_schema()
    # Add an extra non-unique non-key column that should NOT be preserved via hardcoded names
    metadata["orders.sohoadon_note"] = _make_col_meta(
        "orders",
        "sohoadon_note",
        sqlite_type="TEXT",
        data_format="STRING",
        is_unique=False,
    )
    metadata["orders.sohoadon"] = _make_col_meta(
        "orders",
        "sohoadon",
        sqlite_type="TEXT",
        data_format="STRING",
        is_unique=False,
    )
    # Add a unique business identifier column whose name doesn't contain id/code
    metadata["products.sku_barcode"] = _make_col_meta(
        "products",
        "sku_barcode",
        sqlite_type="TEXT",
        data_format="STRING",
        is_unique=True,
    )
    # Add a unique REAL measure that must NOT be treated as a key
    metadata["products.unit_price"] = _make_col_meta(
        "products",
        "unit_price",
        sqlite_type="REAL",
        data_format="REAL",
        is_unique=True,
    )

    linker = TaskAlignedSchemaLinker(llm_engine=_StubSQLEngine())

    # Only 'orders.order_date' and 'products.product_name' are referenced:
    # 'orders' and 'products' are disconnected unless bridged via 1-hop 'order_items'!
    preserved = linker.preserve_linking_keys(
        linked_fields={"orders.order_date", "products.product_name"},
        raw_profile=raw_profile,
        processed_metadata=metadata,
    )

    # 1-hop bridge table 'order_items' and its join keys MUST be added!
    assert "order_items.order_id" in preserved
    assert "orders.order_id" in preserved
    assert "order_items.product_code" in preserved
    assert "products.product_code" in preserved
    assert "order_items.item_line_id" in preserved

    # Metadata-first unique STRING key preserved; REAL unique column excluded
    assert "products.sku_barcode" in preserved
    assert "products.unit_price" not in preserved

    # Non-unique dataset-specific column name is NOT hardcoded
    assert "orders.sohoadon" not in preserved
    assert "orders.sohoadon_note" not in preserved


def test_atomic_cache_persistence_profiling_result_and_sql_gen_format(
    tmp_path: Path,
) -> None:
    metadata, raw_profile = _build_sample_schema()
    val_idx, vec_idx = _build_indexers(metadata)
    try:
        stub_llm = _StubSQLEngine(
            wave_responses=[
                [
                    (
                        'SELECT SUM(T2."line_revenue") FROM "orders" AS T1 '
                        'JOIN "order_items" AS T2 ON T1."order_id" = T2."order_id" '
                        'JOIN "products" AS T3 ON T2."product_code" = T3."product_code" '
                        "WHERE T3.\"product_name\" = 'Trà sữa trân châu (L)';"
                    )
                ]
            ]
        )
        profiling_result = {
            "metadata": metadata,
            "raw_profile": raw_profile,
            "value_indexer": val_idx,
            "vector_indexer": vec_idx,
            "db_path": None,
            "cache_dir": tmp_path,
            "from_cache": True,
        }
        linker = TaskAlignedSchemaLinker(llm_engine=stub_llm, max_retries=1)
        result = linker.link_schema(
            question="Doanh thu 'Trà sữa trân châu (L)'?",
            profiling_result=profiling_result,
            as_of_date="2026-06-10",
            cache_dir=tmp_path,
            question_id="q_test_01",
        )

        # Atomic cache files written and valid JSON
        latest_file = tmp_path / "schema_linking_result.json"
        qid_file = tmp_path / "schema_linking_result_q_test_01.json"
        assert latest_file.is_file()
        assert qid_file.is_file()

        loaded = json.loads(qid_file.read_text(encoding="utf-8"))
        assert loaded["question_id"] == "q_test_01"
        assert loaded["as_of_date"] == "2026-06-10"
        assert loaded["llm_calls"] == 1
        assert loaded["small_db_fast_path"] is True
        assert "order_items.line_revenue" in loaded["canonical_schema"]

        # format_for_sql_generation forwards grounded_literals into -- Grounded Values:
        ddl_for_sql = result.format_for_sql_generation(metadata, raw_profile=raw_profile)
        assert "CREATE TABLE" in ddl_for_sql
        assert "-- Grounded Values:" in ddl_for_sql
        grounded_section = ddl_for_sql.split("-- Grounded Values:", 1)[1]
        assert "Trà sữa trân châu (L)" in grounded_section
        assert '"products"."product_name"' in grounded_section

        # Functional wrapper returns quoted schema set
        quoted_set = task_aligned_schema_linking(
            question="Doanh thu 'Trà sữa trân châu (L)'?",
            llm_engine=_StubSQLEngine(
                wave_responses=[['SELECT T1."order_id" FROM "orders" AS T1;']]
            ),
            profiling_result=profiling_result,
        )
        assert 'orders."order_id"' in quoted_set
    finally:
        val_idx.close()


def test_cli_parser_defaults_and_no_mock_classes_in_production_modules() -> None:
    """Verify CLI defaults, absence of mock classes/--mock flag, and sorted __all__ exports."""
    import zaic_2026_datamate.constants as const_mod
    import zaic_2026_datamate.schema_linking as sl_pkg
    import zaic_2026_datamate.schema_linking.ast_parser as ast_mod
    import zaic_2026_datamate.schema_linking.cli as cli_mod
    import zaic_2026_datamate.schema_linking.context_builder as cb_mod
    import zaic_2026_datamate.schema_linking.ddl_formatter as ddl_mod
    import zaic_2026_datamate.schema_linking.post_processor as pp_mod
    import zaic_2026_datamate.schema_linking.task_aligned_linker as linker_mod

    for mod in (sl_pkg, ast_mod, cli_mod, cb_mod, ddl_mod, pp_mod, linker_mod):
        for attr in dir(mod):
            assert "mock" not in attr.lower(), (
                f"Unexpected mock symbol {attr} in {mod.__name__}"
            )

    assert const_mod.__all__ == sorted(const_mod.__all__)
    assert sl_pkg.__all__ == sorted(sl_pkg.__all__)
    assert ast_mod.__all__ == sorted(ast_mod.__all__)
    assert cb_mod.__all__ == sorted(cb_mod.__all__)
    assert ddl_mod.__all__ == sorted(ddl_mod.__all__)
    assert pp_mod.__all__ == sorted(pp_mod.__all__)
    assert linker_mod.__all__ == sorted(linker_mod.__all__)

    parser = build_parser()
    all_flags = {opt for action in parser._actions for opt in action.option_strings}
    assert "--mock" not in all_flags

    args = parser.parse_args(["--biz-id", "biz_101"])
    assert args.split == "train"
    assert args.biz_id == "biz_101"
    assert args.cases == "ce"
    assert args.num_questions == 1
    assert args.max_retries == DEFAULT_LINKING_MAX_RETRIES
    assert args.no_small_db_fast_path is False
    assert args.local is False


def test_column_only_vector_index_skips_embedder_for_missing_doc_types() -> None:
    """Verify column-only FAISS skips encoding/loading embedder on missing doc_types and Small-DB Fast Path."""
    metadata, raw_profile = _build_sample_schema()
    val_idx = HybridValueIndexer()
    val_idx.build_index(metadata)

    class _CountingEmbedder(_DeterministicEmbedder):
        def __init__(self) -> None:
            super().__init__(dimension=64)
            self.encode_calls = 0

        def encode(
            self,
            sentences: list[str] | str,
            batch_size: int | None = None,
            max_length: int | None = None,
            **kwargs: Any,
        ) -> dict[str, np.ndarray]:
            self.encode_calls += 1
            return super().encode(
                sentences, batch_size=batch_size, max_length=max_length, **kwargs
            )

    embedder = _CountingEmbedder()
    vec_idx = SemanticVectorIndexer(model_path="stub-embedder", embedder=embedder)
    vec_idx.build_index(processed_metadata=metadata)
    build_calls = embedder.encode_calls
    assert build_calls >= 1

    try:
        # Direct calls for missing doc_types must short-circuit with zero encode calls
        assert vec_idx.search_by_types("doanh thu", {"rulebook": 3, "readme": 2}) == {
            "rulebook": [],
            "readme": [],
        }
        assert embedder.encode_calls == build_calls

        # Small-DB Fast Path build_variants must also trigger zero encode calls
        builder = SchemaContextBuilder(small_db_max_cols=25, enable_small_db_fast_path=True)
        variants = builder.build_variants(
            question="Số đơn hàng quý 4/2025 là bao nhiêu?",
            processed_metadata=metadata,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            raw_profile=raw_profile,
            rulebook_text="## Doanh thu\nChỉ tính đơn không hủy.",
            cases="ce",
        )
        assert len(variants) == 1
        assert variants[0].extra_metadata["small_db_fast_path"] is True
        assert embedder.encode_calls == build_calls
    finally:
        val_idx.close()


def test_unquoted_value_grounding_guards_and_subspan_suppression() -> None:
    """Verify length coverage guard and greedy span suppression on unquoted questions."""
    metadata: dict[str, dict[str, Any]] = {
        "items.name": _make_col_meta(
            "items",
            "name",
            samples=["Thuốc lá Vinataba", "Thuốc lá Jet"],
        ),
        "items.unit": _make_col_meta(
            "items",
            "unit",
            samples=["bao", "gói"],
        ),
    }
    val_idx = HybridValueIndexer()
    val_idx.build_index(metadata)
    try:
        builder = SchemaContextBuilder()

        unquoted_ctx = builder.retrieve_focused_context(
            question="thang 2/2026 mat hang Thuoc la Vinataba thu ve bao nhieu tien",
            value_indexer=val_idx,
            vector_indexer=None,
            processed_metadata=metadata,
        )
        unquoted_vals = {g["canonical_value"] for g in unquoted_ctx.grounded_literals}
        assert unquoted_vals == {"Thuốc lá Vinataba"}

        quoted_ctx = builder.retrieve_focused_context(
            question="Đơn vị tính 'bao' bán bao nhiêu?",
            value_indexer=val_idx,
            vector_indexer=None,
            processed_metadata=metadata,
        )
        quoted_vals = {g["canonical_value"] for g in quoted_ctx.grounded_literals}
        assert "bao" in quoted_vals
    finally:
        val_idx.close()


def test_sql_probe_hallucinated_literals_excluded_from_grounded_literals() -> None:
    """Verify hallucinated SQL literals and secondary fuzzy neighbors do not pollute grounded_literals."""
    metadata, raw_profile = _build_sample_schema()
    metadata["orders.unit"] = _make_col_meta(
        "orders",
        "unit",
        samples=["lốc", "lon"],
    )
    val_idx, vec_idx = _build_indexers(metadata)
    try:
        stub_llm = _StubSQLEngine(
            wave_responses=[
                [
                    (
                        'SELECT COUNT(DISTINCT T1."order_id") FROM "orders" AS T1 '
                        "WHERE T1.\"status\" = 'Hoàn thành' AND T1.\"unit\" = 'lốc';"
                    ),
                    (
                        'SELECT T1."product_code" FROM "products" AS T1 '
                        "WHERE T1.\"product_name\" = 'Tra sua tran chau L';"
                    ),
                ]
            ]
        )
        linker = TaskAlignedSchemaLinker(llm_engine=stub_llm, max_retries=0)
        results = linker.link_batch(
            [
                {"id": "q_clean", "question": "Số đơn hàng quý 4/2025 là bao nhiêu?"},
                {"id": "q_entity", "question": "Mã của Trà sữa trân châu L?"},
            ],
            processed_metadata=metadata,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            raw_profile=raw_profile,
            cases="ce",
        )

        # Hallucinated 'Hoàn thành', 'lốc', and secondary 'lon' must not leak into grounded_literals
        assert results[0].grounded_literals == []
        ddl_clean = results[0].format_for_sql_generation(metadata, raw_profile=raw_profile)
        assert "-- Grounded Values:" not in ddl_clean

        # Question-grounded entity keeps only its exact canonical value without secondary noise
        entity_vals = {g["canonical_value"] for g in results[1].grounded_literals}
        assert entity_vals == {"Trà sữa trân châu (L)"}
    finally:
        val_idx.close()


def test_is_pure_temporal_phrase_classifier() -> None:
    """Verify pure temporal classifier catches time spans while sparing entities and districts."""
    for temporal in (
        "tháng 4/2026",
        "tháng 4 năm 2026",
        "quý 2/2025",
        "Q4/2025",
        "trong tháng 4/2026",
        "từ tháng 1/2026",
        "hôm nay",
        "hôm qua",
        "tháng trước",
        "quý này",
        "năm ngoái",
        "ngày 15/03/2026",
        "15/03/2026",
        "2026-04-01",
    ):
        assert _is_pure_temporal_phrase(temporal), f"Expected temporal: {temporal}"

    for non_temporal in (
        "Bánh trung thu 2026",
        "Bia Tiger lon",
        "gói cước tháng 4",
        "Q1",
        "Q7",
        "doanh thu tháng 4/2026",
        "",
    ):
        assert not _is_pure_temporal_phrase(non_temporal), (
            f"Unexpected temporal classification: {non_temporal}"
        )


def test_temporal_unquoted_ngrams_do_not_pollute_grounded_literals() -> None:
    """Verify pure temporal unquoted n-grams are skipped while entities and quoted phrases remain grounded."""
    metadata: dict[str, dict[str, Any]] = {
        "sales.item_name": _make_col_meta(
            "sales",
            "item_name",
            samples=["Tổng tháng 4/2026", "Bia Tiger lon", "Bánh trung thu 2026"],
        ),
        "sales.note": _make_col_meta(
            "sales",
            "note",
            samples=["Khuyến mãi tháng 4/2026"],
        ),
    }
    val_idx = HybridValueIndexer()
    val_idx.build_index(metadata)
    try:
        builder = SchemaContextBuilder()

        # Pure temporal question should not match 'Tổng tháng 4/2026' or 'Khuyến mãi tháng 4/2026'
        temporal_ctx = builder.retrieve_focused_context(
            question="Doanh thu tháng 4/2026 bao nhiêu?",
            value_indexer=val_idx,
            vector_indexer=None,
            processed_metadata=metadata,
        )
        assert temporal_ctx.grounded_literals == []

        # Real entity with a year still grounds accurately while temporal span is skipped
        entity_ctx = builder.retrieve_focused_context(
            question="Doanh thu Bánh trung thu 2026 trong tháng 4/2026 là bao nhiêu?",
            value_indexer=val_idx,
            vector_indexer=None,
            processed_metadata=metadata,
        )
        entity_vals = {g["canonical_value"] for g in entity_ctx.grounded_literals}
        assert entity_vals == {"Bánh trung thu 2026"}

        # Explicit quoted pure temporal phrase remains exempt from unquoted temporal filters
        quoted_temporal_ctx = builder.retrieve_focused_context(
            question="Tìm dòng 'tháng 4/2026' trong bảng",
            value_indexer=val_idx,
            vector_indexer=None,
            processed_metadata=metadata,
        )
        quoted_temporal_vals = {
            g["canonical_value"] for g in quoted_temporal_ctx.grounded_literals
        }
        assert "Tổng tháng 4/2026" in quoted_temporal_vals

        # Explicit quoted full literal also remains grounded
        quoted_ctx = builder.retrieve_focused_context(
            question="Tìm dòng 'Tổng tháng 4/2026' trong bảng",
            value_indexer=val_idx,
            vector_indexer=None,
            processed_metadata=metadata,
        )
        quoted_vals = {g["canonical_value"] for g in quoted_ctx.grounded_literals}
        assert "Tổng tháng 4/2026" in quoted_vals
    finally:
        val_idx.close()


def test_preserve_linking_keys_keeps_value_based_status_columns() -> None:
    """Verify low-cardinality status columns are preserved regardless of column naming."""
    linker = TaskAlignedSchemaLinker(llm_engine=None)
    raw_profile = {
        "tables": {
            "SoBanHang": {
                "columns": {
                    "Mã đơn": {"sqlite_type": "TEXT", "data_format": "FIXED_CODE", "distinct_count": 500},
                    "Kết quả": {
                        "sqlite_type": "TEXT",
                        "data_format": "STRING",
                        "distinct_count": 4,
                        "top_10_samples": {"Xong": 400, "Đã hủy": 50, "Đổi trả": 30, "Đang giao": 20},
                    },
                    "Ghi chú TT": {
                        "sqlite_type": "TEXT",
                        "data_format": "STRING",
                        "distinct_count": 3,
                        "top_10_samples": {"Thành công": 450, "khách hủy": 30, "trả hàng": 20},
                    },
                    "Tên hàng": {
                        "sqlite_type": "TEXT",
                        "data_format": "STRING",
                        "distinct_count": 5,
                        "top_10_samples": {"Cà phê": 200, "Trà đào": 150, "Sữa tươi": 100},
                    },
                    "Thành tiền": {"sqlite_type": "INTEGER", "data_format": "INTEGER", "distinct_count": 100},
                }
            }
        }
    }
    preserved = linker.preserve_linking_keys(
        linked_fields={"SoBanHang.Thành tiền"},
        raw_profile=raw_profile,
        processed_metadata={},
    )
    assert "SoBanHang.Kết quả" in preserved
    assert "SoBanHang.Ghi chú TT" in preserved
    assert "SoBanHang.Tên hàng" not in preserved


def test_column_signals_get_full_distinct_values() -> None:
    """Verify get_full_distinct_values returns frequency-ordered complete sets and None otherwise."""
    col_meta = {
        "data_format": "STRING",
        "distinct_count": 3,
        "top_10_samples": {"Đã hủy": 20, "Hoàn thành": 500, "Đổi trả": 50},
    }
    assert is_status_column("Trạng thái", col_meta) is True
    assert get_full_distinct_values(col_meta) == ["Hoàn thành", "Đổi trả", "Đã hủy"]

    # Fallback to raw_col_meta and sample_values
    assert get_full_distinct_values(
        {},
        {"distinct_count": 2, "sample_values": ["Hoàn thành", "Đã hủy"]},
    ) == ["Hoàn thành", "Đã hủy"]

    # Incomplete samples -> None
    assert get_full_distinct_values(
        {"distinct_count": 4, "top_10_samples": {"Hoàn thành": 100, "Đã hủy": 10}}
    ) is None

    # Distinct count out of bounds or invalid type -> None
    assert get_full_distinct_values(
        {"distinct_count": 11, "sample_values": [f"v{i}" for i in range(11)]}
    ) is None
    assert get_full_distinct_values(
        {"distinct_count": 1, "top_10_samples": {"Xong": 100}}
    ) is None
    assert get_full_distinct_values({"distinct_count": True, "sample_values": ["a"]}) is None


def test_small_db_fast_path_full_rulebook_in_system_and_description() -> None:
    """Verify fast path injects full rulebook before README in system message and sets description."""
    metadata, raw_profile = _build_sample_schema()
    val_idx, vec_idx = _build_indexers(metadata)
    readme = "# Shop\n## Quy ước nghiệp vụ\n- Doanh thu tính bằng VNĐ."
    full_rulebook = (
        "## 1. Doanh thu\nBỏ đơn hủy và đơn trả.\n\n"
        "## 2. Thời gian\nDịp Tết tra bảng calendar.\n\n"
        "## 5. Kho\nLãi ròng trừ chi phí."
    )
    try:
        builder = SchemaContextBuilder(small_db_max_cols=25, enable_small_db_fast_path=True)
        variants = builder.build_variants(
            question="Doanh thu của 'Trà sữa trân châu (L)' là bao nhiêu?",
            processed_metadata=metadata,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            raw_profile=raw_profile,
            business_readme=readme,
            rulebook_text=full_rulebook,
            cases="ce",
        )
        assert len(variants) == 1
        v = variants[0]
        sys_msg = v.messages[0]["content"]
        usr_msg = v.messages[1]["content"]

        assert "Quy tắc nghiệp vụ (Rulebook):" in sys_msg
        assert "## 5. Kho\nLãi ròng trừ chi phí." in sys_msg
        assert "Quy ước nghiệp vụ (từ README):" in sys_msg
        assert sys_msg.index("Quy tắc nghiệp vụ (Rulebook):") < sys_msg.index(
            "Quy ước nghiệp vụ (từ README):"
        )
        assert "Quy tắc nghiệp vụ liên quan:" not in usr_msg
        assert "Giá trị khớp trong CSDL:" in usr_msg
        assert v.extra_metadata.get("rulebook_in_system") is True
        assert (
            v.description
            == "full_schema, maximal_profile, readme, full_rulebook, grounded_values"
        )

        # Empty rulebook_text leaves rulebook absent from both system and user messages
        empty_variants = builder.build_variants(
            question="Doanh thu quý 4 là bao nhiêu?",
            processed_metadata=metadata,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            raw_profile=raw_profile,
            business_readme="",
            rulebook_text="",
            cases="ce",
        )
        empty_v = empty_variants[0]
        assert empty_v.extra_metadata.get("rulebook_in_system") is False
        assert "Quy tắc nghiệp vụ (Rulebook):" not in empty_v.messages[0]["content"]
        assert "Quy tắc nghiệp vụ liên quan:" not in empty_v.messages[1]["content"]
        assert empty_v.description == "full_schema, maximal_profile"
    finally:
        val_idx.close()


def test_variant_descriptions_and_to_dict_serialization() -> None:
    """Verify per-case descriptions reflect active components and serialize into variant_traces."""
    metadata, raw_profile = _build_sample_schema()
    val_idx, vec_idx = _build_indexers(metadata)
    readme = "# Shop\n## Quy ước\n- Giá chưa gồm VAT."
    rulebook = "## 1. Doanh thu\nBỏ đơn hủy."
    try:
        builder = SchemaContextBuilder(enable_small_db_fast_path=False)
        variants = builder.build_variants(
            question="Doanh thu của 'Trà sữa trân châu (L)'?",
            processed_metadata=metadata,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            raw_profile=raw_profile,
            business_readme=readme,
            rulebook_text=rulebook,
            cases="ace",
        )
        by_name = {v.case_name: v for v in variants}
        assert (
            by_name["case_a"].description
            == "focused_schema, minimal_profile, top_5_values, status_distinct_values"
        )
        assert (
            by_name["case_c"].description
            == "full_schema, minimal_profile, top_5_values, status_distinct_values, readme"
        )
        assert (
            by_name["case_e"].description
            == "focused_schema, maximal_profile, readme, full_rulebook, grounded_values"
        )

        # Verify to_dict persists description on every variant_trace entry
        stub_llm = _StubSQLEngine(
            wave_responses=[
                [
                    'SELECT SUM(T1."amount") FROM "orders" AS T1;',
                    'SELECT SUM(T1."amount") FROM "orders" AS T1;',
                ]
            ]
        )
        linker = TaskAlignedSchemaLinker(
            llm_engine=stub_llm,
            context_builder=builder,
            max_retries=0,
        )
        result = linker.link_schema(
            question="Doanh thu của 'Trà sữa trân châu (L)'?",
            processed_metadata=metadata,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            raw_profile=raw_profile,
            business_readme=readme,
            rulebook_text=rulebook,
            cases="ce",
        )
        serialized = result.to_dict(question_id="q_desc")
        traces_by_case = {t["case_name"]: t for t in serialized["variant_traces"]}
        assert (
            traces_by_case["case_c"]["description"]
            == "full_schema, minimal_profile, top_5_values, status_distinct_values, readme"
        )
        assert (
            traces_by_case["case_e"]["description"]
            == "focused_schema, maximal_profile, readme, full_rulebook, grounded_values"
        )
    finally:
        val_idx.close()


def test_small_db_fast_path_retry_preserves_rulebook_in_system() -> None:
    """Verify retry wave keeps full rulebook in system message for small-DB fast path."""
    metadata, raw_profile = _build_sample_schema()
    val_idx, vec_idx = _build_indexers(metadata)
    rulebook = "## 1. Doanh thu\nBỏ đơn hủy và đơn trả."
    try:
        stub_llm = _StubSQLEngine(
            wave_responses=[
                [
                    (
                        'SELECT T1."order_id" FROM "orders" AS T1 '
                        "WHERE T1.\"status\" = 'Trà sữa trân châu (L)';"
                    )
                ],
                [
                    (
                        'SELECT T1."product_id" FROM "products" AS T1 '
                        "WHERE T1.\"product_name\" = 'Trà sữa trân châu (L)';"
                    )
                ],
            ]
        )
        builder = SchemaContextBuilder(small_db_max_cols=25, enable_small_db_fast_path=True)
        linker = TaskAlignedSchemaLinker(
            llm_engine=stub_llm,
            context_builder=builder,
            max_retries=1,
        )
        result = linker.link_schema(
            question="Thông tin 'Trà sữa trân châu (L)'?",
            processed_metadata=metadata,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            raw_profile=raw_profile,
            rulebook_text=rulebook,
            cases="ce",
        )
        assert result.total_retries == 1
        assert len(stub_llm.calls) == 2
        retry_msgs = stub_llm.calls[1]["prompts"][0]
        assert "Quy tắc nghiệp vụ (Rulebook):" in retry_msgs[0]["content"]
        assert "Quy tắc nghiệp vụ liên quan:" not in retry_msgs[1]["content"]
    finally:
        val_idx.close()


def test_large_db_30_cols_case_e_injects_full_rulebook_in_system() -> None:
    """Verify a >25-column DB (non-fast-path) injects full rulebook in case_e system message."""
    large_meta = {
        f"don_hang.col_{i}": {
            "data_format": "TEXT",
            "minimal_profile": f"Cột dữ liệu số {i}",
            "maximal_profile": f"Cột dữ liệu số {i}",
            "top_10_samples": {f"val_{i}": 1},
        }
        for i in range(30)
    }
    val_idx, vec_idx = _build_indexers(large_meta)
    full_rulebook = (
        "## 1. Doanh thu\nBỏ đơn hủy.\n\n"
        "## 5. Kho\nTính giá vốn bình quân.\n\n"
        "## 9. Đáp án\nLàm tròn 2 chữ số."
    )
    try:
        builder = SchemaContextBuilder(small_db_max_cols=25, enable_small_db_fast_path=True)
        variants = builder.build_variants(
            question="Tổng doanh thu là bao nhiêu?",
            processed_metadata=large_meta,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            rulebook_text=full_rulebook,
            cases="ce",
        )
        assert len(variants) == 2
        case_c, case_e = variants
        assert case_c.extra_metadata["small_db_fast_path"] is False
        assert case_e.extra_metadata["small_db_fast_path"] is False
        assert case_c.extra_metadata["rulebook_in_system"] is False
        assert case_e.extra_metadata["rulebook_in_system"] is True
        assert "Quy tắc nghiệp vụ (Rulebook):" not in case_c.messages[0]["content"]
        assert full_rulebook in case_e.messages[0]["content"]
        assert "Quy tắc nghiệp vụ liên quan:" not in case_e.messages[1]["content"]
        assert "full_rulebook" in case_e.description
    finally:
        val_idx.close()


def test_small_db_fast_path_preserves_all_active_columns_and_skips_empty() -> None:
    """Verify small_db_fast_path never drops active columns (including parenthesized/keyword names) while skipping EMPTY."""
    metadata, raw_profile = _build_sample_schema()
    metadata["orders.empty_note"] = _make_col_meta(
        "orders",
        "empty_note",
        data_format="EMPTY",
        samples=[],
    )
    metadata["orders.Đơn vị (tính)"] = _make_col_meta(
        "orders",
        "Đơn vị (tính)",
        data_format="STRING",
        samples=["gói", "thùng"],
    )
    metadata["orders.Date order"] = _make_col_meta(
        "orders",
        "Date order",
        data_format="ISO_DATE",
        samples=["2026-06-01"],
    )
    val_idx, vec_idx = _build_indexers(metadata)
    try:
        # Stub SQL only references 2 columns (omitting e.g. orders.total_amount and special-char cols)
        stub_llm = _StubSQLEngine(
            wave_responses=[
                ['SELECT T1."order_id" FROM "orders" AS T1 WHERE T1."status" = \'Hoàn thành\';']
            ]
        )
        builder = SchemaContextBuilder(small_db_max_cols=25, enable_small_db_fast_path=True)
        linker = TaskAlignedSchemaLinker(
            llm_engine=stub_llm,
            context_builder=builder,
            max_retries=0,
        )
        results = linker.link_batch(
            [{"id": "q_small", "question": "Tổng doanh thu?", "as_of_date": "2026-06-01"}],
            processed_metadata=metadata,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            raw_profile=raw_profile,
            cases="ce",
        )
        res = results[0]
        assert res.small_db_fast_path is True
        expected_active = {k for k, v in metadata.items() if v.get("data_format") != "EMPTY"}
        assert expected_active.issubset(res.canonical_schema)
        assert "orders.Đơn vị (tính)" in res.canonical_schema
        assert "orders.Date order" in res.canonical_schema
        assert "orders.empty_note" not in res.canonical_schema
    finally:
        val_idx.close()


def test_low_cardinality_unigram_grounding_and_small_table_expansion() -> None:
    """Verify exact low-cardinality unigram grounding (holidays/short enums) and small-table sibling expansion."""
    metadata, raw_profile = _build_sample_schema()
    # Add a 7-column calendar lookup table and a low-cardinality unit column
    cal_cols = {
        "date": ("ISO_DATE", "TEXT", 1461, ["2025-01-29", "2026-02-17"]),
        "weekday": ("INTEGER", "INTEGER", 7, ["1", "2", "3"]),
        "lunar_day": ("INTEGER", "INTEGER", 30, ["1", "2", "23"]),
        "lunar_month": ("INTEGER", "INTEGER", 12, ["1", "12"]),
        "lunar_year": ("INTEGER", "INTEGER", 5, ["2025", "2026"]),
        "lunar_leap": ("INTEGER", "INTEGER", 2, ["0", "1"]),
        "holiday": (
            "STRING",
            "TEXT",
            7,
            ["Tết", "30/4", "1/5", "2/9", "Giỗ tổ", "Trung thu", "Tết Dương lịch"],
        ),
    }
    for cname, (fmt, stype, dist, samples) in cal_cols.items():
        meta_entry = _make_col_meta(
            "calendar",
            cname,
            sqlite_type=stype,
            data_format=fmt,
            samples=samples,
        )
        meta_entry["distinct_count"] = dist
        metadata[f"calendar.{cname}"] = meta_entry

    unit_meta = _make_col_meta(
        "order_items",
        "unit",
        data_format="STRING",
        samples=["lon", "con", "quả", "bình", "bao", "phần", "cây"],
    )
    unit_meta["distinct_count"] = 7
    metadata["order_items.unit"] = unit_meta

    val_idx = HybridValueIndexer()
    val_idx.build_index(metadata)
    try:
        builder = SchemaContextBuilder()

        # 1. Accented holiday unigram ('tết') grounds calendar.holiday AND expands all 7 calendar cols
        ctx_tet = builder.retrieve_focused_context(
            question="check giùm doanh thu tết năm nay so với tết năm trước",
            value_indexer=val_idx,
            vector_indexer=None,
            processed_metadata=metadata,
            raw_profile=raw_profile,
        )
        assert any(
            g["column"] == "calendar.holiday" and g["canonical_value"] == "Tết"
            for g in ctx_tet.grounded_literals
        )
        for cname in cal_cols:
            assert f"calendar.{cname}" in ctx_tet.focused_cols

        # 2. Numeric/slash holiday token ('1/5', '30/4', '2/9') matches exactly, while '1.5' and '02/09/2026' do not
        ctx_slash = builder.retrieve_focused_context(
            question="doanh thu dịp 30/4 và 1/5 là bao nhiêu?",
            value_indexer=val_idx,
            vector_indexer=None,
            processed_metadata=metadata,
            raw_profile=raw_profile,
        )
        matched_vals = {
            g["canonical_value"]
            for g in ctx_slash.grounded_literals
            if g["column"] == "calendar.holiday"
        }
        assert {"30/4", "1/5"}.issubset(matched_vals)

        ctx_decimal = builder.retrieve_focused_context(
            question="từ ngày 02/09/2026 tăng giá 1.5 lần",
            value_indexer=val_idx,
            vector_indexer=None,
            processed_metadata=metadata,
            raw_profile=raw_profile,
        )
        assert not any(g["column"] == "calendar.holiday" for g in ctx_decimal.grounded_literals)

        # 3. Diacritic homographs & Vietnamese interrogative bigrams do not false-match unit values
        ctx_no_fp = builder.retrieve_focused_context(
            question="công nợ lớn nhất bán qua điện thoại còn mấy, trung bình là bao nhiêu phần trăm?",
            value_indexer=val_idx,
            vector_indexer=None,
            processed_metadata=metadata,
            raw_profile=raw_profile,
        )
        assert not any(g["column"] == "order_items.unit" for g in ctx_no_fp.grounded_literals)

        # 4. Unaccented question matches 'tet' -> 'Tết' while skipping ambiguous function words ('con', 'lon')
        ctx_unacc = builder.retrieve_focused_context(
            question="doanh thu tet nam nay con bao nhieu lon",
            value_indexer=val_idx,
            vector_indexer=None,
            processed_metadata=metadata,
            raw_profile=raw_profile,
        )
        assert any(
            g["column"] == "calendar.holiday" and g["canonical_value"] == "Tết"
            for g in ctx_unacc.grounded_literals
        )
        assert not any(g["column"] == "order_items.unit" for g in ctx_unacc.grounded_literals)
    finally:
        val_idx.close()


def test_task_aligned_linker_forwards_repetition_penalty_and_isolates_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify repetition_penalty is passed to LLM and per-question exceptions do not abort link_batch."""
    from zaic_2026_datamate.constants import DEFAULT_LINKING_REPETITION_PENALTY

    metadata, raw_profile = _build_sample_schema()
    val_idx, vec_idx = _build_indexers(metadata)
    recorded_kwargs: list[dict[str, Any]] = []

    class _PenaltyCapturingEngine:
        def generate(
            self,
            prompts: Any,
            max_tokens: int | None = None,
            temperature: float = 0.0,
            repetition_penalty: float = 1.0,
            seed: int | None = None,
            enable_thinking: bool = False,
            stop: list[str] | None = None,
        ) -> list[str]:
            recorded_kwargs.append({
                "repetition_penalty": repetition_penalty,
                "temperature": temperature,
                "seed": seed,
            })
            return [
                'SELECT T1."order_id" FROM "orders" AS T1 WHERE T1."status" = \'Hoàn thành\';'
                for _ in prompts
            ]

    try:
        linker = TaskAlignedSchemaLinker(
            llm_engine=_PenaltyCapturingEngine(),
            context_builder=SchemaContextBuilder(enable_small_db_fast_path=True),
            max_retries=0,
        )

        orig_build = linker.context_builder.build_variants

        def _flaky_build_variants(**kwargs: Any) -> Any:
            if "BOOM" in str(kwargs.get("question", "")):
                raise RuntimeError("synthetic variant error")
            return orig_build(**kwargs)

        monkeypatch.setattr(linker.context_builder, "build_variants", _flaky_build_variants)

        results = linker.link_batch(
            [
                {"id": "q_bad", "question": "BOOM trigger", "as_of_date": "2026-06-01"},
                {"id": "q_good", "question": "Tổng doanh thu?", "as_of_date": "2026-06-01"},
            ],
            processed_metadata=metadata,
            value_indexer=val_idx,
            vector_indexer=vec_idx,
            raw_profile=raw_profile,
            cases="ce",
        )
        assert len(results) == 2
        assert results[0].final_linked_schema == set()
        assert "orders.order_id" in results[1].canonical_schema
        assert recorded_kwargs
        assert recorded_kwargs[0]["repetition_penalty"] == DEFAULT_LINKING_REPETITION_PENALTY
    finally:
        val_idx.close()




