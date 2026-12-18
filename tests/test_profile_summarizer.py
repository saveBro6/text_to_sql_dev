"""Unit and integration tests for dual-mode VLLMEngine and ProfileLLMSummarizer."""

from __future__ import annotations

import inspect
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

import zaic_2026_datamate.profiling.profile_summarizer as ps_mod
from zaic_2026_datamate.constants import (
    DEFAULT_CALENDAR_README,
    DEFAULT_LOCAL_GPU_UTIL,
    DEFAULT_LOCAL_MODEL,
    DEFAULT_MAX_README_CHARS,
    DEFAULT_PROD_GPU_UTIL,
    DEFAULT_PROD_MODEL,
    DEFAULT_REASONING_END_STR,
    DEFAULT_REASONING_PARSER,
    DEFAULT_REASONING_START_STR,
    DEFAULT_SQL_LLM_MAX_LENGTH,
    DEFAULT_SQL_MAX_TOKENS,
    DEFAULT_SUMMARY_GPU_UTIL,
    DEFAULT_SUMMARY_LLM_MAX_LENGTH,
    DEFAULT_SUMMARY_MAX_SAMPLE_CHARS,
    DEFAULT_SUMMARY_MAX_TOKENS,
    DEFAULT_SUMMARY_MODEL,
    MINIMAL_PROFILE_SYSTEM_PROMPT,
)
from zaic_2026_datamate.profiling.profile_summarizer import (
    LLMEngineProtocol,
    ProfileLLMSummarizer,
    VLLMEngine,
    _clean_minimal_summary,
    _strip_thinking_blocks,
    create_engine,
    load_business_readme,
)
from zaic_2026_datamate.profiling.raw_profiler import RawDatabaseProfiler


class _StubSummarizeEngine:
    """Lightweight test double conforming to LLMEngineProtocol (scoped to tests only)."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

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
                "stop": stop,
                "seed": seed,
                "thinking_token_budget": thinking_token_budget,
                "mode": mode,
                "enable_thinking": enable_thinking,
                "kwargs": kwargs,
            }
        )
        if isinstance(prompts, str):
            return self.responses[0] if self.responses else "Tóm tắt thử nghiệm."
        if self.responses is not None:
            return self.responses[: len(prompts)]

        outs: list[str] = []
        for item in prompts:
            user_text = item[-1]["content"] if isinstance(item, list) else str(item)
            col_name = "col"
            tbl_name = "tbl"
            if 'Bảng: "' in user_text:
                tbl_name = user_text.split('Bảng: "')[1].split('"')[0]
            if 'Cột: "' in user_text:
                col_name = user_text.split('Cột: "')[1].split('"')[0]
            outs.append(f'Cột "{col_name}" thuộc bảng {tbl_name} dùng cho phân tích nghiệp vụ.')
        return outs


def _make_fake_vllm_outputs(texts: list[str]) -> list[Any]:
    return [SimpleNamespace(outputs=[SimpleNamespace(text=t)]) for t in texts]


def test_no_mock_llm_engine_in_production_module() -> None:
    """Verify MockLLMEngine and mock factory flag are absent from production code."""
    assert not hasattr(ps_mod, "MockLLMEngine")
    sig = inspect.signature(create_engine)
    assert "mock" not in sig.parameters


def test_vllm_engine_summarize_mode_disables_reasoning_and_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mode='summarize' omits ReasoningConfig, uses 8192 max_len, and disables thinking via chat()."""
    import vllm

    fake_llm_instance = MagicMock()
    fake_llm_instance.chat.return_value = _make_fake_vllm_outputs(
        ['<think>suy luận thừa</think>\nCột "ma_sp" lưu mã sản phẩm.']
    )
    fake_llm_cls = MagicMock(return_value=fake_llm_instance)
    captured_sampling: list[dict[str, Any]] = []

    def _fake_sampling_params(**kwargs: Any) -> dict[str, Any]:
        captured_sampling.append(kwargs)
        return kwargs

    monkeypatch.setattr(vllm, "LLM", fake_llm_cls)
    monkeypatch.setattr(vllm, "SamplingParams", _fake_sampling_params)

    engine = VLLMEngine(mode="summarize")
    assert isinstance(engine, LLMEngineProtocol)
    assert engine.mode == "summarize"
    assert engine.max_model_len == DEFAULT_SUMMARY_LLM_MAX_LENGTH == 8192
    assert engine.reasoning_config is None

    init_kwargs = fake_llm_cls.call_args.kwargs
    assert init_kwargs["max_model_len"] == 8192
    assert "reasoning_config" not in init_kwargs

    messages = [
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "user"},
        ]
    ]
    out = engine.generate(messages, thinking_token_budget=512)
    assert out == ['Cột "ma_sp" lưu mã sản phẩm.']

    assert len(captured_sampling) == 1
    assert captured_sampling[0]["max_tokens"] == DEFAULT_SUMMARY_MAX_TOKENS == 160
    assert "thinking_token_budget" not in captured_sampling[0]

    fake_llm_instance.chat.assert_called_once()
    chat_kwargs = fake_llm_instance.chat.call_args.kwargs
    assert chat_kwargs["chat_template_kwargs"] == {"enable_thinking": False}
    fake_llm_instance.generate.assert_not_called()


def test_vllm_engine_sql_gen_mode_configures_reasoning_and_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mode='sql_gen' attaches JSON-SQL ReasoningConfig, uses 16384 max_len, and forwards budget."""
    import vllm

    fake_llm_instance = MagicMock()
    fake_llm_instance.generate.return_value = _make_fake_vllm_outputs(
        ['{"reasoning": "<think>ok</think>", "sql": "SELECT 1", "type": "number"}']
    )
    fake_llm_cls = MagicMock(return_value=fake_llm_instance)
    captured_sampling: list[dict[str, Any]] = []

    def _fake_sampling_params(**kwargs: Any) -> dict[str, Any]:
        captured_sampling.append(kwargs)
        return kwargs

    monkeypatch.setattr(vllm, "LLM", fake_llm_cls)
    monkeypatch.setattr(vllm, "SamplingParams", _fake_sampling_params)

    engine = VLLMEngine(mode="sql_gen")
    assert engine.mode == "sql_gen"
    assert engine.max_model_len == DEFAULT_SQL_LLM_MAX_LENGTH == 16384
    assert engine.reasoning_config is not None
    assert engine.reasoning_config.reasoning_start_str == DEFAULT_REASONING_START_STR
    assert engine.reasoning_config.reasoning_end_str == DEFAULT_REASONING_END_STR
    assert engine.reasoning_parser == DEFAULT_REASONING_PARSER == "qwen3"

    init_kwargs = fake_llm_cls.call_args.kwargs
    assert init_kwargs["max_model_len"] == 16384
    assert init_kwargs["reasoning_config"] is engine.reasoning_config
    assert init_kwargs["reasoning_parser"] == "qwen3"
    assert engine.language_model_only is True
    assert init_kwargs["language_model_only"] is True

    engine_mm = VLLMEngine(mode="sql_gen", language_model_only=False)
    assert engine_mm.language_model_only is False
    assert fake_llm_cls.call_args.kwargs["language_model_only"] is False

    out = engine.generate(
        "SQL prompt",
        thinking_token_budget=4096,
        structured_outputs="dummy_schema",
    )
    assert '"sql": "SELECT 1"' in out

    assert captured_sampling[0]["max_tokens"] == DEFAULT_SQL_MAX_TOKENS == 4608
    assert captured_sampling[0]["thinking_token_budget"] == 4096
    assert captured_sampling[0]["structured_outputs"] == "dummy_schema"
    assert "</output>" not in captured_sampling[0]["stop"]
    fake_llm_instance.generate.assert_called_once()
    fake_llm_instance.chat.assert_not_called()


def test_vllm_engine_per_request_structured_outputs_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify VLLMEngine builds per-request SamplingParams when structured_outputs is a list."""
    import vllm
    from vllm.sampling_params import StructuredOutputsParams

    fake_llm_instance = MagicMock()
    fake_llm_instance.chat.return_value = _make_fake_vllm_outputs(
        ["```sql\nSELECT 1\n```", "```sql\nSELECT 2\n```"]
    )
    monkeypatch.setattr(vllm, "LLM", MagicMock(return_value=fake_llm_instance))
    captured_sampling: list[dict[str, Any]] = []
    monkeypatch.setattr(
        vllm,
        "SamplingParams",
        lambda **kw: (captured_sampling.append(kw) or kw),
    )

    engine = VLLMEngine(mode="sql_gen")
    batch_messages = [
        [{"role": "user", "content": "q1"}],
        [{"role": "user", "content": "q2"}],
    ]
    outputs = engine.generate(
        batch_messages,
        mode="sql_gen",
        enable_thinking=False,
        structured_outputs=[
            {"grammar": 'root ::= "a"'},
            {"json": {"type": "object"}},
        ],
    )
    assert len(outputs) == 2
    assert len(captured_sampling) == 2
    assert isinstance(captured_sampling[0]["structured_outputs"], StructuredOutputsParams)
    assert captured_sampling[0]["structured_outputs"].grammar == 'root ::= "a"'
    assert isinstance(captured_sampling[1]["structured_outputs"], StructuredOutputsParams)
    assert captured_sampling[1]["structured_outputs"].json == {"type": "object"}

    chat_call = fake_llm_instance.chat.call_args
    assert isinstance(chat_call.kwargs["sampling_params"], list)
    assert len(chat_call.kwargs["sampling_params"]) == 2

    # Single shared dict produces one shared SamplingParams across the whole batch
    captured_sampling.clear()
    single_spec_outputs = engine.generate(
        batch_messages,
        mode="sql_gen",
        enable_thinking=True,
        structured_outputs={"grammar": 'root ::= "shared"'},
    )
    assert len(single_spec_outputs) == 2
    assert len(captured_sampling) == 1
    assert isinstance(captured_sampling[0]["structured_outputs"], StructuredOutputsParams)
    assert captured_sampling[0]["structured_outputs"].grammar == 'root ::= "shared"'
    shared_chat_call = fake_llm_instance.chat.call_args
    assert isinstance(shared_chat_call.kwargs["sampling_params"], dict)

    with pytest.raises(ValueError, match="must match prompt batch size"):
        engine.generate(
            batch_messages,
            mode="sql_gen",
            structured_outputs=[{"grammar": 'root ::= "only_one"'}],
        )


def test_vllm_engine_per_request_seeds_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify VLLMEngine creates per-request SamplingParams when seed is a sequence."""
    import vllm
    from vllm.sampling_params import StructuredOutputsParams

    fake_llm_instance = MagicMock()
    fake_llm_instance.chat.return_value = _make_fake_vllm_outputs(
        [f"TYPE: number\n```sql\nSELECT {i}\n```" for i in range(7)]
    )
    monkeypatch.setattr(vllm, "LLM", MagicMock(return_value=fake_llm_instance))
    captured_sampling: list[dict[str, Any]] = []
    monkeypatch.setattr(
        vllm,
        "SamplingParams",
        lambda **kw: (captured_sampling.append(kw) or kw),
    )

    engine = VLLMEngine(mode="sql_gen")
    batch_messages = [[{"role": "user", "content": "q"}] for _ in range(7)]
    seeds = [42, 43, 44, 45, 46, 47, 48]

    outputs = engine.generate(
        batch_messages,
        mode="sql_gen",
        enable_thinking=True,
        temperature=0.6,
        seed=seeds,
        structured_outputs={"grammar": 'root ::= "shared"'},
    )
    assert len(outputs) == 7
    assert len(captured_sampling) == 7
    assert [sp["seed"] for sp in captured_sampling] == seeds
    assert all(
        isinstance(sp["structured_outputs"], StructuredOutputsParams)
        and sp["structured_outputs"].grammar == 'root ::= "shared"'
        for sp in captured_sampling
    )
    chat_call = fake_llm_instance.chat.call_args
    assert isinstance(chat_call.kwargs["sampling_params"], list)
    assert len(chat_call.kwargs["sampling_params"]) == 7

    # Combining per-request seeds and per-request structured_outputs pairs them 1-to-1
    captured_sampling.clear()
    fake_llm_instance.chat.return_value = _make_fake_vllm_outputs(["out1", "out2"])
    paired_outputs = engine.generate(
        batch_messages[:2],
        mode="sql_gen",
        seed=[100, 101],
        structured_outputs=[
            {"grammar": 'root ::= "g1"'},
            {"grammar": 'root ::= "g2"'},
        ],
    )
    assert paired_outputs == ["out1", "out2"]
    assert [sp["seed"] for sp in captured_sampling] == [100, 101]
    assert [sp["structured_outputs"].grammar for sp in captured_sampling] == [
        'root ::= "g1"',
        'root ::= "g2"',
    ]

    with pytest.raises(ValueError, match="seed length"):
        engine.generate(batch_messages[:2], mode="sql_gen", seed=[42, 43, 44])


def test_shared_sql_gen_engine_serves_summarize_mode_without_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify a single VLLMEngine(mode='sql_gen') safely serves mode='summarize' calls without thinking."""
    import vllm

    fake_llm_instance = MagicMock()
    fake_llm_instance.chat.return_value = _make_fake_vllm_outputs(
        ['Cột "gia_ban" chứa đơn giá sản phẩm; lưu trữ dạng số nguyên.']
    )
    monkeypatch.setattr(vllm, "LLM", MagicMock(return_value=fake_llm_instance))
    captured_sampling: list[dict[str, Any]] = []
    monkeypatch.setattr(
        vllm,
        "SamplingParams",
        lambda **kw: (captured_sampling.append(kw) or kw),
    )

    shared_engine = VLLMEngine(mode="sql_gen")
    assert shared_engine.reasoning_config is not None

    # Override to summarize mode for ProfileLLMSummarizer on the same GPU engine
    res = shared_engine.generate(
        "Raw summarize prompt",
        mode="summarize",
        thinking_token_budget=1024,
    )
    assert isinstance(res, str)
    assert "gia_ban" in res
    assert "thinking_token_budget" not in captured_sampling[0]
    assert captured_sampling[0]["max_tokens"] == DEFAULT_SUMMARY_MAX_TOKENS
    chat_call = fake_llm_instance.chat.call_args
    assert chat_call.args[0] == [[{"role": "user", "content": "Raw summarize prompt"}]]
    assert chat_call.kwargs["chat_template_kwargs"] == {"enable_thinking": False}


def test_vllm_engine_validation_and_chat_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify invalid modes, budget-without-reasoning guardrail, empty inputs, and chat fallback."""
    import vllm

    fake_llm_instance = MagicMock()
    fake_llm_instance.chat.side_effect = ValueError("Tokenizer has no chat_template")
    fake_llm_instance.generate.return_value = _make_fake_vllm_outputs(
        ['Cột "ten_sp" lưu tên sản phẩm.']
    )
    monkeypatch.setattr(vllm, "LLM", MagicMock(return_value=fake_llm_instance))
    monkeypatch.setattr(vllm, "SamplingParams", lambda **kw: kw)

    with pytest.raises(ValueError, match="Unsupported engine mode"):
        VLLMEngine(mode="invalid_mode")  # type: ignore[arg-type]

    engine = VLLMEngine(mode="summarize")
    assert engine.generate("") == ""
    assert engine.generate([]) == []
    fake_llm_instance.chat.assert_not_called()
    fake_llm_instance.generate.assert_not_called()

    # Requesting thinking_token_budget on a summarize engine (reasoning_config=None) fails fast
    with pytest.raises(ValueError, match="thinking_token_budget requires"):
        engine.generate("SELECT prompt", mode="sql_gen", thinking_token_budget=256)

    # Chat template missing -> falls back cleanly to llm.generate()
    fallback_res = engine.generate(
        [[{"role": "system", "content": "SYS"}, {"role": "user", "content": "USR"}]]
    )
    assert fallback_res == ['Cột "ten_sp" lưu tên sản phẩm.']
    fake_llm_instance.generate.assert_called_once()
    passed_prompts = fake_llm_instance.generate.call_args.args[0]
    assert passed_prompts == ["SYS\n\nUSR"]


def test_create_engine_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify create_engine resolves local/prod models, GPU utils, quantization, and mode defaults."""
    import vllm

    fake_llm_cls = MagicMock(return_value=MagicMock())
    monkeypatch.setattr(vllm, "LLM", fake_llm_cls)

    # Prod/Colab summarize -> DEFAULT_SUMMARY_MODEL (RedHatAI/Qwen3.5-9B-FP8-dynamic) with summary GPU util
    prod_sum = create_engine()
    assert prod_sum.model_name == DEFAULT_SUMMARY_MODEL == DEFAULT_PROD_MODEL == "RedHatAI/Qwen3.5-9B-FP8-dynamic"
    assert prod_sum.gpu_memory_utilization == DEFAULT_SUMMARY_GPU_UTIL == 0.75
    assert prod_sum.mode == "summarize"
    assert prod_sum.max_model_len == DEFAULT_SUMMARY_LLM_MAX_LENGTH
    assert prod_sum.reasoning_config is None

    # Prod/Colab sql_gen -> DEFAULT_PROD_MODEL (Qwen3.5-9B)
    prod_sql = create_engine(mode="sql_gen")
    assert prod_sql.model_name == DEFAULT_PROD_MODEL
    assert prod_sql.gpu_memory_utilization == DEFAULT_PROD_GPU_UTIL
    assert prod_sql.mode == "sql_gen"
    assert prod_sql.max_model_len == DEFAULT_SQL_LLM_MAX_LENGTH
    assert prod_sql.reasoning_config is not None

    # Local summarize -> DEFAULT_LOCAL_MODEL (Qwen3-1.7B) with local GPU util
    local_sum = create_engine(local=True, mode="summarize")
    assert local_sum.model_name == DEFAULT_LOCAL_MODEL
    assert local_sum.gpu_memory_utilization == DEFAULT_LOCAL_GPU_UTIL
    assert local_sum.mode == "summarize"
    assert local_sum.reasoning_config is None

    # Local sql_gen -> DEFAULT_LOCAL_MODEL (Qwen3-1.7B) with local GPU util + ReasoningConfig
    local_sql = create_engine(local=True, mode="sql_gen", quantize="fp8")
    assert local_sql.model_name == DEFAULT_LOCAL_MODEL
    assert local_sql.gpu_memory_utilization == DEFAULT_LOCAL_GPU_UTIL
    assert local_sql.mode == "sql_gen"
    assert local_sql.max_model_len == DEFAULT_SQL_LLM_MAX_LENGTH
    assert local_sql.quantization == "fp8"
    assert local_sql.reasoning_config is not None

    # Explicit model and GPU util overrides always win
    custom_eng = create_engine(
        local=True,
        mode="summarize",
        model="/app/models/custom",
        gpu_memory_utilization=0.60,
    )
    assert custom_eng.model_name == "/app/models/custom"
    assert custom_eng.gpu_memory_utilization == 0.60

    # Direct VLLMEngine defaults match mode
    direct_sum = VLLMEngine(mode="summarize")
    assert direct_sum.model_name == DEFAULT_SUMMARY_MODEL
    assert direct_sum.gpu_memory_utilization == DEFAULT_SUMMARY_GPU_UTIL
    direct_sql = VLLMEngine(mode="sql_gen")
    assert direct_sql.model_name == DEFAULT_PROD_MODEL
    assert direct_sql.gpu_memory_utilization == DEFAULT_PROD_GPU_UTIL


def test_business_readme_contract_and_prefix_cache_stability(tmp_path: Path) -> None:
    """Verify business_readme is required by default, normalized, bounded, and shared in system prefix."""
    stub = _StubSummarizeEngine()
    summarizer = ProfileLLMSummarizer(stub)

    col_a = {"data_format": "INTEGER", "cleaned_from": "CURRENCY", "sample_values": ["10000"]}
    col_b = {"data_format": "ISO_DATE", "cleaned_from": "SLASH_DATE", "sample_values": ["2026-01-01"]}

    # Missing business_readme raises TypeError (required contract)
    with pytest.raises(TypeError):
        summarizer.build_minimal_messages(  # type: ignore[call-arg]
            table_name="BanHang",
            col_name="gia_ban",
            col_stats=col_a,
            sibling_cols=["ngay_ban"],
        )
    with pytest.raises(TypeError):
        summarizer.generate_profiles({"tables": {}, "undocumented_joins": []})  # type: ignore[call-arg]

    readme = "Tạp hóa Phương Linh\n- gia_ban: đơn giá\n- ngay_ban: ngày bán"
    msgs_a = summarizer.build_minimal_messages(
        table_name="BanHang",
        col_name="gia_ban",
        col_stats=col_a,
        sibling_cols=["ngay_ban"],
        business_readme=readme,
    )
    msgs_b = summarizer.build_minimal_messages(
        table_name="BanHang",
        col_name="ngay_ban",
        col_stats=col_b,
        sibling_cols=["gia_ban"],
        business_readme=readme,
    )

    # System prompt must be byte-identical across columns for vLLM Automatic Prefix Caching
    assert msgs_a[0]["role"] == "system"
    assert msgs_a[0]["content"] == msgs_b[0]["content"]
    assert readme in msgs_a[0]["content"]
    assert "{col_name}" not in MINIMAL_PROFILE_SYSTEM_PROMPT
    assert "<few_shot_examples>" not in MINIMAL_PROFILE_SYSTEM_PROMPT

    assert msgs_a[1]["role"] == "user"
    assert "Định dạng:" not in msgs_a[1]["content"]
    assert "đã chuẩn hóa từ" not in msgs_a[1]["content"]
    assert "Định dạng:" not in msgs_b[1]["content"]
    assert "đã chuẩn hóa từ" not in msgs_b[1]["content"]

    # Empty README uses explicit placeholder
    empty_msgs = summarizer.build_minimal_messages(
        table_name="BanHang",
        col_name="gia_ban",
        col_stats=col_a,
        sibling_cols=[],
        business_readme="   ",
    )
    assert "(Không có tài liệu mô tả bổ sung)" in empty_msgs[0]["content"]

    # Oversized README is bounded safely within 8192-token Vietnamese budget
    assert DEFAULT_MAX_README_CHARS == 12000
    huge_readme = "A" * (DEFAULT_MAX_README_CHARS + 500)
    bounded_msgs = summarizer.build_minimal_messages(
        table_name="BanHang",
        col_name="gia_ban",
        col_stats=col_a,
        sibling_cols=[],
        business_readme=huge_readme,
    )
    assert "đã rút gọn" in bounded_msgs[0]["content"]

    # Long / multiline FREE_TEXT or JSON_STRING samples are flattened and truncated
    long_sample = "Dòng 1\nDòng 2\r\n" + ("X" * (DEFAULT_SUMMARY_MAX_SAMPLE_CHARS + 80))
    long_msgs = summarizer.build_minimal_messages(
        table_name="BanHang",
        col_name="ghi_chu",
        col_stats={"data_format": "FREE_TEXT", "sample_values": [long_sample]},
        sibling_cols=[],
        business_readme=readme,
    )
    user_msg = long_msgs[1]["content"]
    assert "Dòng 1 Dòng 2 " in user_msg
    assert "..." in user_msg
    assert ("X" * (DEFAULT_SUMMARY_MAX_SAMPLE_CHARS + 20)) not in user_msg

    # load_business_readme supports both directory and direct file paths
    biz_dir = tmp_path / "biz_test"
    biz_dir.mkdir()
    readme_file = biz_dir / "README.md"
    readme_file.write_text("# Cửa hàng ABC\nMô tả ngắn.", encoding="utf-8")
    assert load_business_readme(biz_dir) == "# Cửa hàng ABC\nMô tả ngắn."
    assert load_business_readme(readme_file) == "# Cửa hàng ABC\nMô tả ngắn."
    assert load_business_readme(tmp_path / "missing_dir") == ""


def test_clean_minimal_summary_sanitization() -> None:
    """Verify thinking blocks, stray XML tags, multi-line text, and empty fallback are sanitized."""
    assert _strip_thinking_blocks("<think>step 1\nstep 2</think>Kết quả") == "Kết quả"
    assert _strip_thinking_blocks("Kết quả<think>unclosed reasoning...") == "Kết quả"

    cleaned = _clean_minimal_summary(
        raw_text='<think>phân tích...</think>\n<output>Cột "ma_hd" lưu mã hóa đơn.\n\nGiải thích thêm</output>',
        table_name="HoaDon",
        col_name="ma_hd",
    )
    assert cleaned == 'Cột "ma_hd" lưu mã hóa đơn.'

    fallback = _clean_minimal_summary(
        raw_text="<think>chỉ có suy nghĩ bị cắt cụt...",
        table_name="HoaDon",
        col_name="ma_hd",
    )
    assert fallback == 'Cột "ma_hd" thuộc bảng "HoaDon".'


def test_summarizer_e2e_with_raw_profiler_and_calendar(tmp_path: Path) -> None:
    """Verify E2E flow from RawDatabaseProfiler -> ProfileLLMSummarizer without llm_hint."""
    db_file = tmp_path / "store.db"
    conn = sqlite3.connect(db_file)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE SanPham (
            ma_sp TEXT,
            ten_sp TEXT,
            gia_von TEXT
        )
        """
    )
    cur.executemany(
        "INSERT INTO SanPham VALUES (?, ?, ?)",
        [
            ("SP001", "Sting dâu 330ml", "10,000 VNĐ"),
            ("SP002", "Mì Hảo Hảo", "4,500 VNĐ"),
            ("SP003", "Bia Tiger 330ml", "16,000 VNĐ"),
        ],
    )
    cur.execute(
        """
        CREATE TABLE BanHang (
            ma_hd TEXT,
            ma_sp TEXT,
            ngay_ban TEXT
        )
        """
    )
    cur.executemany(
        "INSERT INTO BanHang VALUES (?, ?, ?)",
        [
            ("HD001", "SP001", "01/05/2025"),
            ("HD001", "SP002", "01/05/2025"),
            ("HD002", "SP003", "02/05/2025"),
            ("HD003", "SP001", "03/05/2025"),
        ],
    )
    conn.commit()
    conn.close()

    raw_profile = RawDatabaseProfiler(db_path=db_file, clean_db=True).profile_database()
    stub = _StubSummarizeEngine()
    summarizer = ProfileLLMSummarizer(stub, batch_size=64)

    readme = "# Cửa hàng tạp hóa\n- ma_sp: mã sản phẩm\n- gia_von: giá nhập"
    processed = summarizer.generate_profiles(raw_profile, business_readme=readme)

    # Single batch call in summarize mode with enable_thinking=False
    assert len(stub.calls) == 1
    assert stub.calls[0]["mode"] == "summarize"
    assert stub.calls[0]["enable_thinking"] is False
    assert stub.calls[0]["max_tokens"] == DEFAULT_SUMMARY_MAX_TOKENS

    assert set(processed.keys()) == {
        "SanPham.ma_sp",
        "SanPham.ten_sp",
        "SanPham.gia_von",
        "BanHang.ma_hd",
        "BanHang.ma_sp",
        "BanHang.ngay_ban",
    }

    # Verify zero legacy fields (llm_hint, date_subtype, currency_subtype)
    for meta in processed.values():
        assert "llm_hint" not in meta
        assert "date_subtype" not in meta
        assert "currency_subtype" not in meta

    gia_von = processed["SanPham.gia_von"]
    assert gia_von["data_format"] == "INTEGER"
    assert gia_von["sqlite_type"] == "INTEGER"
    assert gia_von["cleaned_from"] == "CURRENCY"
    assert "Định dạng INTEGER" in gia_von["maximal_profile"]
    assert "đã chuẩn hóa từ" not in gia_von["maximal_profile"]
    assert "tập giá trị đầy đủ:" in gia_von["maximal_profile"]
    assert "từ 4500 đến 16000" not in gia_von["maximal_profile"]

    ngay_ban = processed["BanHang.ngay_ban"]
    assert ngay_ban["data_format"] == "ISO_DATE"
    assert ngay_ban["cleaned_from"] == "SLASH_DATE"
    assert "tập giá trị đầy đủ:" in ngay_ban["maximal_profile"]
    assert "từ 2025-05-01 đến 2025-05-03" not in ngay_ban["maximal_profile"]

    # Containment FK -> PK join discovered and reflected in both metadata and maximal_profile
    bh_ma_sp = processed["BanHang.ma_sp"]
    assert len(bh_ma_sp["join_candidates"]) == 1
    jc = bh_ma_sp["join_candidates"][0]
    assert jc["target"] == "SanPham.ma_sp"
    assert jc["containment"] == 1.0
    assert jc["direction"] == "fk_to_pk"
    assert jc["is_target_unique"] is True
    assert 'Join: "SanPham"."ma_sp" (khóa chính).' in bh_ma_sp["maximal_profile"]
    assert "bao phủ" not in bh_ma_sp["maximal_profile"]
    assert "Jaccard" not in bh_ma_sp["maximal_profile"]

    # Calendar summarization uses DEFAULT_CALENDAR_README by default
    cal_stub = _StubSummarizeEngine()
    cal_sum = ProfileLLMSummarizer(cal_stub)
    cal_profile = {
        "tables": {
            "calendar": {
                "row_count": 3,
                "is_view": False,
                "is_unified_view": False,
                "source_tables": [],
                "columns": {
                    "date": {
                        "sqlite_type": "TEXT",
                        "null_count": 0,
                        "distinct_count": 3,
                        "is_unique": True,
                        "min_val": "2025-01-01",
                        "max_val": "2025-01-03",
                        "min_str_len": 10,
                        "max_str_len": 10,
                        "data_format": "ISO_DATE",
                        "is_json": False,
                        "is_fixed_length": True,
                        "is_free_text": False,
                        "top_10_samples": {"2025-01-01": 1, "2025-01-02": 1, "2025-01-03": 1},
                        "sample_values": ["2025-01-01", "2025-01-02", "2025-01-03"],
                        "cleaned_from": None,
                        "unparsed_count": 0,
                    }
                },
                "note": None,
            }
        },
        "undocumented_joins": [],
    }
    cal_meta = cal_sum.summarize_calendar(cal_profile)
    assert "calendar.date" in cal_meta
    assert DEFAULT_CALENDAR_README in cal_stub.calls[0]["prompts"][0][0]["content"]


def test_summarizer_real_biz_101_smoke() -> None:
    """Smoke test against real Phase 1 biz_101 raw profile and README if available locally."""
    raw_path = Path("tmp_profiler/biz_101_raw_profile.json")
    readme_dir = Path("dataset/train/data/biz_101")
    if not raw_path.is_file() or not readme_dir.is_dir():
        pytest.skip("Local biz_101 raw profile or dataset README not present.")

    raw_profile = json.loads(raw_path.read_text(encoding="utf-8"))
    readme_text = load_business_readme(readme_dir)
    assert "ban_hang.csv" in readme_text

    stub = _StubSummarizeEngine()
    summarizer = ProfileLLMSummarizer(stub, batch_size=64)
    processed = summarizer.generate_profiles(raw_profile, business_readme=readme_text)

    assert "ban_hang.Giá bán" in processed
    assert "ban_hang.Ngày tháng" in processed
    assert "ban_hang.Mã hóa đơn" in processed

    # Verify prefix cache invariant across all columns of biz_101
    sent_messages = stub.calls[0]["prompts"]
    system_prompts = {m[0]["content"] for m in sent_messages}
    assert len(system_prompts) == 1

    gia_ban = processed["ban_hang.Giá bán"]
    assert gia_ban["data_format"] == "INTEGER"
    assert gia_ban["cleaned_from"] == "CURRENCY"
    assert "từ 4000 đến 1200000" in gia_ban["maximal_profile"]

    ngay_thang = processed["ban_hang.Ngày tháng"]
    assert any(j["target"] == "calendar.date" for j in ngay_thang["join_candidates"])
    assert "llm_hint" not in ngay_thang


def test_minimal_profile_prompt_contains_flexible_readme_and_anti_conflation_rules() -> None:
    """Verify updated MINIMAL_PROFILE_SYSTEM_PROMPT enforces README alignment and anti-conflation."""
    from zaic_2026_datamate.constants import MINIMAL_PROFILE_SYSTEM_PROMPT
    from zaic_2026_datamate.profiling.profile_summarizer import format_full_readme

    assert "Tuân thủ linh hoạt <business_readme>" in MINIMAL_PROFILE_SYSTEM_PROMPT
    assert "Chống nhầm lẫn giữa các cột cùng bảng" in MINIMAL_PROFILE_SYSTEM_PROMPT
    assert "Bắt đầu trực tiếp bằng cụm Cột <tên_cột>" in MINIMAL_PROFILE_SYSTEM_PROMPT

    full = format_full_readme("  # README\n## Cột\n- Thanh tien: sau giảm\n", max_chars=200)
    assert "## Cột" in full
    assert "Thanh tien: sau giảm" in full
    assert format_full_readme("   ") == ""

