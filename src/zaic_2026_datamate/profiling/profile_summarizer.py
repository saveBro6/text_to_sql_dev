"""Database profile summarization with dual-mode vLLM inference and deterministic composition.

Separates LLM execution into two explicit modes ("summarize" and "sql_gen") so Qwen3/Qwen3.5
models generate concise non-thinking Minimal Profiles via chat templates (enable_thinking=False)
without ReasoningConfig conflicts, while Maximal Profiles are assembled deterministically from
cleaned statistics and containment join metadata.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, TypedDict, runtime_checkable

# Disable FlashInfer top-p/top-k sampler by default to prevent JIT compilation failures on older NVCC
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from zaic_2026_datamate.constants import (
    DEFAULT_CALENDAR_README,
    DEFAULT_LOCAL_GPU_UTIL,
    DEFAULT_LOCAL_MODEL,
    DEFAULT_MAX_README_CHARS,
    DEFAULT_PROD_GPU_UTIL,
    DEFAULT_PROD_MODEL,
    DEFAULT_QUANTIZATION,
    DEFAULT_REASONING_END_STR,
    DEFAULT_REASONING_PARSER,
    DEFAULT_REASONING_START_STR,
    DEFAULT_SEED,
    DEFAULT_SQL_LLM_MAX_LENGTH,
    DEFAULT_SQL_MAX_TOKENS,
    DEFAULT_SUMMARY_GPU_UTIL,
    DEFAULT_SUMMARY_LLM_MAX_LENGTH,
    DEFAULT_SUMMARY_MAX_SAMPLE_CHARS,
    DEFAULT_SUMMARY_MAX_TOKENS,
    DEFAULT_SUMMARY_MODEL,
    MINIMAL_PROFILE_SYSTEM_PROMPT,
    MINIMAL_PROFILE_USER_PROMPT,
)
from zaic_2026_datamate.profiling.maximal_composer import (
    JoinDirection,
    build_join_index,
    build_table_context,
    compose_maximal_profile,
)
from zaic_2026_datamate.profiling.raw_profiler import ColumnProfile, DatabaseProfile

EngineMode = Literal["summarize", "sql_gen"]
VALID_ENGINE_MODES: frozenset[str] = frozenset({"summarize", "sql_gen"})
ChatMessage = dict[str, str]

_EMPTY_README_PLACEHOLDER: str = "(Không có tài liệu mô tả bổ sung)"
_THINK_BLOCK_REGEX: re.Pattern[str] = re.compile(
    r"<think>.*?</think>",
    re.IGNORECASE | re.DOTALL,
)
_UNCLOSED_THINK_REGEX: re.Pattern[str] = re.compile(
    r"<think>.*$",
    re.IGNORECASE | re.DOTALL,
)
_OUTPUT_TAG_REGEX: re.Pattern[str] = re.compile(
    r"</?output>",
    re.IGNORECASE,
)


class JoinCandidateMetadata(TypedDict):
    """Serialized cross-table join candidate attached to a column profile."""

    target: str
    containment: float
    jaccard: float
    resemblance: float
    overlap_count: int
    is_target_unique: bool
    is_source_unique: bool
    direction: JoinDirection
    requires_date_cast: bool


class ProcessedColumnMetadata(TypedDict):
    """Final column metadata consumed by downstream indexing and schema linking."""

    minimal_profile: str
    maximal_profile: str
    table_name: str
    col_name: str
    sqlite_type: str
    data_format: str
    cleaned_from: str | None
    unparsed_count: int
    is_json: bool
    is_fixed_length: bool
    is_free_text: bool
    min_str_len: int | None
    max_str_len: int | None
    null_count: int
    distinct_count: int
    is_unique: bool
    min_val: str | None
    max_val: str | None
    top_10_samples: dict[str, int]
    sample_values: list[str]
    join_candidates: list[JoinCandidateMetadata]


def _validate_mode(mode: str) -> EngineMode:
    """Validate that an engine mode is one of the supported values."""
    if mode not in VALID_ENGINE_MODES:
        raise ValueError(
            f"Unsupported engine mode {mode!r}. Expected one of: {sorted(VALID_ENGINE_MODES)}."
        )
    return mode  # type: ignore[return-value]


def _is_chat_batch(prompts: Any) -> bool:
    """Return True when prompts represents a list of chat message lists."""
    return (
        isinstance(prompts, list)
        and len(prompts) > 0
        and isinstance(prompts[0], list)
    )


def _strip_thinking_blocks(text: str) -> str:
    """Remove any <think>...</think> or trailing unclosed <think> segments."""
    cleaned = _THINK_BLOCK_REGEX.sub("", text)
    cleaned = _UNCLOSED_THINK_REGEX.sub("", cleaned)
    return cleaned.strip()


def _clean_minimal_summary(
    raw_text: str,
    table_name: str,
    col_name: str,
) -> str:
    """Sanitize raw LLM output into a single clean Vietnamese summary sentence."""
    cleaned = _strip_thinking_blocks(raw_text)
    cleaned = _OUTPUT_TAG_REGEX.sub("", cleaned).strip()
    if cleaned:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
        first_para = paragraphs[0] if paragraphs else cleaned
        single_line = re.sub(r"\s+", " ", first_para).strip()
        single_line = single_line.lstrip("-*• ").strip()
        if single_line:
            return single_line

    return f'Cột "{col_name}" thuộc bảng "{table_name}".'


def format_full_readme(
    business_readme: str,
    max_chars: int = DEFAULT_MAX_README_CHARS,
) -> str:
    """Return NFC-normalized full business README bounded to ``max_chars`` (or empty string)."""
    if not business_readme or max_chars <= 0:
        return ""
    normalized = unicodedata.normalize("NFC", business_readme).strip()
    if not normalized:
        return ""
    if len(normalized) > max_chars:
        return f"{normalized[:max_chars].rstrip()}\n...(đã rút gọn do vượt giới hạn độ dài)"
    return normalized


def _prepare_readme(
    business_readme: str,
    max_chars: int = DEFAULT_MAX_README_CHARS,
) -> str:
    """Normalize and bound business_readme text for prompt injection."""
    formatted = format_full_readme(business_readme, max_chars=max_chars)
    return formatted if formatted else _EMPTY_README_PLACEHOLDER


def _sanitize_sample_value(
    val: Any,
    max_chars: int = DEFAULT_SUMMARY_MAX_SAMPLE_CHARS,
) -> str:
    """Flatten newlines and truncate a sample value for bounded prompt injection."""
    text = re.sub(r"\s+", " ", str(val)).strip()
    if len(text) > max_chars:
        return f"{text[:max_chars]}..."
    return text


def load_business_readme(source: Path | str) -> str:
    """Read and NFC-normalize a business README.md from a directory or direct file path.

    Args:
        source: Path to a business directory containing README.md or directly to a README file.

    Returns:
        NFC-normalized README contents, or an empty string if the file does not exist.
    """
    path = Path(source)
    if path.is_dir():
        path = path / "README.md"
    if not path.is_file():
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


@runtime_checkable
class LLMEngineProtocol(Protocol):
    """Protocol for offline inference engines supporting batched text and chat generation."""

    def generate(
        self,
        prompts: list[str] | str | list[list[ChatMessage]],
        max_tokens: int | None = None,
        temperature: float = 0.0,
        stop: list[str] | None = None,
        seed: int | Sequence[int | None] | None = None,
        thinking_token_budget: int | None = None,
        mode: EngineMode | None = None,
        enable_thinking: bool | None = None,
        **kwargs: Any,
    ) -> list[str] | str:
        """Generate completions for a single prompt, batch of prompts, or batch of chat messages."""
        ...


def _coerce_structured_outputs(spec: Any) -> Any:
    """Convert dict structured-output specs to vLLM StructuredOutputsParams when available."""
    if spec is None or not isinstance(spec, dict):
        return spec
    try:
        from vllm.sampling_params import StructuredOutputsParams

        return StructuredOutputsParams(**spec)
    except (ImportError, TypeError):
        return spec


class VLLMEngine:
    """Dual-mode wrapper around vLLM offline engine supporting summarize and sql_gen modes."""

    def __init__(
        self,
        model: str | None = None,
        mode: EngineMode = "summarize",
        gpu_memory_utilization: float | None = None,
        max_model_len: int | None = None,
        tensor_parallel_size: int = 1,
        trust_remote_code: bool = True,
        dtype: str = "auto",
        quantization: str | None = DEFAULT_QUANTIZATION,
        reasoning_config: Any | None = None,
        reasoning_parser: str | None = None,
        language_model_only: bool = True,
        linear_backend: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize vLLM engine with mode-isolated context length and reasoning settings.

        Args:
            model: Optional model identifier or local path. Defaults to DEFAULT_SUMMARY_MODEL
                when mode='summarize' and DEFAULT_PROD_MODEL when mode='sql_gen'.
            mode: Engine operating mode ('summarize' disables ReasoningConfig and defaults
                max_model_len to 8192; 'sql_gen' attaches <think>/</think> ReasoningConfig and
                defaults max_model_len to 16384).
            gpu_memory_utilization: Optional fraction of GPU memory allocated to vLLM. Defaults to
                DEFAULT_SUMMARY_GPU_UTIL when mode='summarize' and DEFAULT_PROD_GPU_UTIL when
                mode='sql_gen'.
            max_model_len: Optional explicit context length override.
            tensor_parallel_size: Tensor parallel degree.
            trust_remote_code: Whether to trust remote model code.
            dtype: Model precision dtype.
            quantization: Optional quantization scheme (e.g. 'fp8', 'awq').
            reasoning_config: Optional explicit vLLM ReasoningConfig override.
            reasoning_parser: Optional vLLM reasoning parser name (e.g. 'qwen3'). Defaults to
                DEFAULT_REASONING_PARSER when mode='sql_gen' so structured outputs are gated
                until after the closing </think> token.
            language_model_only: Skip multimodal vision encoder weights in vLLM to save VRAM
                (defaults to True for text-only SQL/profiling inference).
            **kwargs: Additional keyword arguments forwarded to vllm.LLM.
        """
        from vllm import LLM

        validated_mode = _validate_mode(mode)
        resolved_model = (
            model
            if model is not None
            else (
                DEFAULT_SUMMARY_MODEL
                if validated_mode == "summarize"
                else DEFAULT_PROD_MODEL
            )
        )
        resolved_gpu_util = (
            gpu_memory_utilization
            if gpu_memory_utilization is not None
            else (
                DEFAULT_SUMMARY_GPU_UTIL
                if validated_mode == "summarize"
                else DEFAULT_PROD_GPU_UTIL
            )
        )
        resolved_max_len = (
            max_model_len
            if max_model_len is not None
            else (
                DEFAULT_SUMMARY_LLM_MAX_LENGTH
                if validated_mode == "summarize"
                else DEFAULT_SQL_LLM_MAX_LENGTH
            )
        )

        self.model_name = resolved_model
        self.mode: EngineMode = validated_mode
        self.gpu_memory_utilization = resolved_gpu_util
        self.max_model_len = resolved_max_len
        self.tensor_parallel_size = tensor_parallel_size
        self.quantization = quantization
        self.language_model_only = language_model_only
        self.linear_backend = linear_backend

        resolved_reasoning_parser = reasoning_parser
        if validated_mode == "sql_gen" and resolved_reasoning_parser is None:
            resolved_reasoning_parser = DEFAULT_REASONING_PARSER

        resolved_reasoning_config = reasoning_config
        if validated_mode == "sql_gen" and resolved_reasoning_config is None:
            try:
                from vllm.config import ReasoningConfig

                rc_kwargs: dict[str, Any] = {
                    "reasoning_start_str": DEFAULT_REASONING_START_STR,
                    "reasoning_end_str": DEFAULT_REASONING_END_STR,
                }
                if resolved_reasoning_parser:
                    rc_kwargs["reasoning_parser"] = resolved_reasoning_parser
                try:
                    resolved_reasoning_config = ReasoningConfig(**rc_kwargs)
                except TypeError:
                    resolved_reasoning_config = ReasoningConfig(
                        reasoning_start_str=DEFAULT_REASONING_START_STR,
                        reasoning_end_str=DEFAULT_REASONING_END_STR,
                    )
            except (ImportError, AttributeError):
                resolved_reasoning_config = None

        self.reasoning_config = resolved_reasoning_config
        self.reasoning_parser = resolved_reasoning_parser

        llm_kwargs: dict[str, Any] = {
            "model": resolved_model,
            "gpu_memory_utilization": resolved_gpu_util,
            "max_model_len": resolved_max_len,
            "tensor_parallel_size": tensor_parallel_size,
            "trust_remote_code": trust_remote_code,
            "dtype": dtype,
            "quantization": quantization,
            "language_model_only": language_model_only,
            **kwargs,
        }
        if resolved_reasoning_config is not None:
            llm_kwargs["reasoning_config"] = resolved_reasoning_config
        if resolved_reasoning_parser:
            llm_kwargs["reasoning_parser"] = resolved_reasoning_parser
        if linear_backend is not None:
            llm_kwargs["linear_backend"] = linear_backend

        self.llm = LLM(**llm_kwargs)

    def generate(
        self,
        prompts: list[str] | str | list[list[ChatMessage]],
        max_tokens: int | None = None,
        temperature: float = 0.0,
        stop: list[str] | None = None,
        seed: int | Sequence[int | None] | None = None,
        thinking_token_budget: int | None = None,
        mode: EngineMode | None = None,
        enable_thinking: bool | None = None,
        **kwargs: Any,
    ) -> list[str] | str:
        """Generate completions using vLLM continuous batching with mode-aware thinking control.

        When effective mode is 'summarize':
          - Suppresses Qwen3/Qwen3.5 thinking via llm.chat(..., chat_template_kwargs={"enable_thinking": False}).
          - Never passes thinking_token_budget to SamplingParams so ReasoningConfig stays inactive.
          - Strips any leaked <think>...</think> spans defensively.

        When effective mode is 'sql_gen':
          - Supports chat or text generation with <think>/</think> ReasoningConfig
            and optional thinking_token_budget.
        """
        from vllm import SamplingParams

        effective_mode: EngineMode = (
            _validate_mode(mode) if mode is not None else self.mode
        )
        is_single = isinstance(prompts, str)
        if is_single and not prompts:
            return ""
        if not prompts:
            return []

        resolved_max_tokens = (
            max_tokens
            if max_tokens is not None
            else (
                DEFAULT_SUMMARY_MAX_TOKENS
                if effective_mode == "summarize"
                else DEFAULT_SQL_MAX_TOKENS
            )
        )

        default_stop = (
            ["<|im_end|>", "<|endoftext|>", "</output>", "\n</output>"]
            if effective_mode == "summarize"
            else ["<|im_end|>", "<|endoftext|>"]
        )
        stop_tokens = list(dict.fromkeys([*default_stop, *(stop or [])]))

        sampling_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_tokens": resolved_max_tokens,
            "stop": stop_tokens,
            **kwargs,
        }

        if effective_mode == "summarize":
            sampling_kwargs.pop("thinking_token_budget", None)
        elif thinking_token_budget is not None:
            if self.reasoning_config is None:
                raise ValueError(
                    "thinking_token_budget requires VLLMEngine initialized with "
                    "mode='sql_gen' or an explicit reasoning_config."
                )
            sampling_kwargs["thinking_token_budget"] = thinking_token_budget

        batch_size = 1 if is_single else len(prompts)
        is_per_request_seed = isinstance(seed, Sequence) and not isinstance(
            seed, (str, bytes)
        )
        if is_per_request_seed and len(seed) != batch_size:
            raise ValueError(
                f"seed length ({len(seed)}) must match prompt batch size ({batch_size})."
            )

        structured_outputs_arg = sampling_kwargs.pop("structured_outputs", None)
        is_per_request_so = isinstance(structured_outputs_arg, (list, tuple))
        if is_per_request_so and len(structured_outputs_arg) != batch_size:
            raise ValueError(
                f"structured_outputs length ({len(structured_outputs_arg)}) must match "
                f"prompt batch size ({batch_size})."
            )

        if is_per_request_seed or is_per_request_so:
            shared_so = (
                None
                if is_per_request_so or structured_outputs_arg is None
                else _coerce_structured_outputs(structured_outputs_arg)
            )
            sampling_params: Any = []
            for idx in range(batch_size):
                item_kwargs = dict(sampling_kwargs)
                item_seed = seed[idx] if is_per_request_seed else seed  # type: ignore[index]
                if item_seed is not None:
                    item_kwargs["seed"] = int(item_seed)
                item_so = (
                    _coerce_structured_outputs(structured_outputs_arg[idx])
                    if is_per_request_so
                    else shared_so
                )
                if item_so is not None:
                    item_kwargs["structured_outputs"] = item_so
                sampling_params.append(SamplingParams(**item_kwargs))
        else:
            if seed is not None:
                sampling_kwargs["seed"] = int(seed)
            if structured_outputs_arg is not None:
                sampling_kwargs["structured_outputs"] = _coerce_structured_outputs(
                    structured_outputs_arg
                )
            sampling_params = SamplingParams(**sampling_kwargs)

        if effective_mode == "summarize":
            resolved_thinking = False if enable_thinking is None else enable_thinking
            if _is_chat_batch(prompts):
                messages_batch: list[list[ChatMessage]] = prompts  # type: ignore[assignment]
                fallback_prompts = [
                    "\n\n".join(
                        m.get("content", "") for m in msgs if m.get("content")
                    )
                    for msgs in messages_batch
                ]
            else:
                prompt_list = [prompts] if is_single else list(prompts)  # type: ignore[arg-type]
                messages_batch = [[{"role": "user", "content": p}] for p in prompt_list]
                fallback_prompts = prompt_list

            try:
                outputs = self.llm.chat(
                    messages_batch,
                    sampling_params=sampling_params,
                    chat_template_kwargs={"enable_thinking": resolved_thinking},
                )
            except (AttributeError, ValueError):
                outputs = self.llm.generate(fallback_prompts, sampling_params)

            results = [output.outputs[0].text.strip() for output in outputs]
            if not resolved_thinking:
                results = [_strip_thinking_blocks(r) for r in results]
            return results[0] if is_single else results

        # sql_gen mode
        if _is_chat_batch(prompts):
            chat_call_kwargs: dict[str, Any] = {"sampling_params": sampling_params}
            if enable_thinking is not None:
                chat_call_kwargs["chat_template_kwargs"] = {
                    "enable_thinking": enable_thinking
                }
            outputs = self.llm.chat(prompts, **chat_call_kwargs)  # type: ignore[arg-type]
        else:
            prompt_list = [prompts] if is_single else list(prompts)  # type: ignore[arg-type]
            outputs = self.llm.generate(prompt_list, sampling_params)

        results = [output.outputs[0].text.strip() for output in outputs]
        return results[0] if is_single else results


def create_engine(
    local: bool = False,
    mode: EngineMode = "summarize",
    model: str | None = None,
    gpu_memory_utilization: float | None = None,
    max_model_len: int | None = None,
    quantize: str | None = None,
    quantization: str | None = None,
    reasoning_config: Any | None = None,
    reasoning_parser: str | None = None,
    linear_backend: str | None = None,
    **kwargs: Any,
) -> VLLMEngine:
    """Create a mode-configured VLLMEngine for local or production environments.

    - Mode 'summarize' (default): DEFAULT_SUMMARY_MODEL (RedHatAI/Qwen3.5-9B-FP8-dynamic),
      DEFAULT_SUMMARY_GPU_UTIL (0.75), max_model_len=8192, no ReasoningConfig, non-thinking chat.
    - Mode 'sql_gen': DEFAULT_PROD_MODEL (RedHatAI/Qwen3.5-9B-FP8-dynamic) in production or
      DEFAULT_LOCAL_MODEL (Qwen/Qwen3-1.7B-FP8) when local=True, max_model_len=16384,
      <think>/</think> ReasoningConfig enabled.
    - Local mode (local=True): always uses DEFAULT_LOCAL_MODEL and DEFAULT_LOCAL_GPU_UTIL.
    """
    validated_mode = _validate_mode(mode)
    if model is not None:
        resolved_model = model
    elif local:
        resolved_model = DEFAULT_LOCAL_MODEL
    elif validated_mode == "summarize":
        resolved_model = DEFAULT_SUMMARY_MODEL
    else:
        resolved_model = DEFAULT_PROD_MODEL
    if gpu_memory_utilization is not None:
        resolved_gpu_util = gpu_memory_utilization
    elif local:
        resolved_gpu_util = DEFAULT_LOCAL_GPU_UTIL
    elif validated_mode == "summarize":
        resolved_gpu_util = DEFAULT_SUMMARY_GPU_UTIL
    else:
        resolved_gpu_util = DEFAULT_PROD_GPU_UTIL
    resolved_quantization = (
        quantize
        if quantize is not None
        else (quantization if quantization is not None else DEFAULT_QUANTIZATION)
    )

    return VLLMEngine(
        model=resolved_model,
        mode=validated_mode,
        gpu_memory_utilization=resolved_gpu_util,
        max_model_len=max_model_len,
        quantization=resolved_quantization,
        reasoning_config=reasoning_config,
        reasoning_parser=reasoning_parser,
        linear_backend=linear_backend,
        **kwargs,
    )


class ProfileLLMSummarizer:
    """Generates Minimal profiles via non-thinking LLM calls and Maximal profiles deterministically."""

    def __init__(
        self,
        llm_engine: LLMEngineProtocol | Any,
        batch_size: int = 64,
    ) -> None:
        """Initialize ProfileLLMSummarizer with an LLM engine conforming to LLMEngineProtocol."""
        self.llm = llm_engine
        self.batch_size = batch_size

    def build_minimal_messages(
        self,
        table_name: str,
        col_name: str,
        col_stats: ColumnProfile | dict[str, Any],
        sibling_cols: list[str],
        business_readme: str,
        total_rows: int = 0,
    ) -> list[ChatMessage]:
        """Construct [system, user] chat messages with business_readme in the shared system prefix.

        Keeping instructions and business_readme exclusively in the system message
        makes the tokenized prefix identical across all columns of a business,
        maximizing vLLM Automatic Prefix Caching hit rates.
        """
        _ = total_rows
        readme_text = _prepare_readme(business_readme)
        samples = [
            _sanitize_sample_value(v)
            for v in (col_stats.get("sample_values") or [])[:5]
        ]

        system_content = MINIMAL_PROFILE_SYSTEM_PROMPT.format(
            business_readme=readme_text,
        )
        user_content = MINIMAL_PROFILE_USER_PROMPT.format(
            table_name=table_name,
            col_name=col_name,
            sibling_cols=sibling_cols,
            samples=samples,
        )
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

    def build_minimal_prompt(
        self,
        table_name: str,
        col_name: str,
        col_stats: ColumnProfile | dict[str, Any],
        sibling_cols: list[str],
        business_readme: str,
        total_rows: int = 0,
    ) -> str:
        """Render the combined Minimal Profile prompt text for inspection or raw callers."""
        messages = self.build_minimal_messages(
            table_name=table_name,
            col_name=col_name,
            col_stats=col_stats,
            sibling_cols=sibling_cols,
            business_readme=business_readme,
            total_rows=total_rows,
        )
        return f"{messages[0]['content']}\n\n{messages[1]['content']}"

    def generate_profiles(
        self,
        db_profile: DatabaseProfile | dict[str, Any],
        business_readme: str,
        precomputed_minimal_profiles: dict[str, str] | None = None,
    ) -> dict[str, ProcessedColumnMetadata]:
        """Generate Minimal profiles via non-thinking LLM and Maximal profiles deterministically.

        Args:
            db_profile: Raw DatabaseProfile produced by RawDatabaseProfiler.
            business_readme: Business README.md text (required by default for minimal profiles;
                pass empty string only if the business has no README).
            precomputed_minimal_profiles: Optional mapping of 'table.column' -> precomputed
                minimal summary strings (e.g., split-level calendar columns) to reuse without
                redundant LLM calls while still composing business-specific maximal profiles.

        Returns:
            Mapping from 'table.column' keys to ProcessedColumnMetadata dicts.
        """
        precomputed = precomputed_minimal_profiles or {}
        work_items: list[dict[str, Any]] = []
        llm_indices: list[int] = []
        llm_messages: list[list[ChatMessage]] = []

        for table_name, table_info in db_profile.get("tables", {}).items():
            total_rows = int(table_info.get("row_count", 0) or 0)
            columns = table_info.get("columns", {})
            all_cols = list(columns.keys())

            for col_name, col_stats in columns.items():
                col_key = f"{table_name}.{col_name}"
                cached_summary = precomputed.get(col_key)
                has_cached = isinstance(cached_summary, str) and bool(
                    cached_summary.strip()
                )

                item_idx = len(work_items)
                if not has_cached:
                    sibling_cols = [c for c in all_cols if c != col_name]
                    messages = self.build_minimal_messages(
                        table_name=table_name,
                        col_name=col_name,
                        col_stats=col_stats,
                        sibling_cols=sibling_cols,
                        business_readme=business_readme,
                        total_rows=total_rows,
                    )
                    llm_indices.append(item_idx)
                    llm_messages.append(messages)

                work_items.append(
                    {
                        "col_key": col_key,
                        "table_name": table_name,
                        "col_name": col_name,
                        "total_rows": total_rows,
                        "col_stats": col_stats,
                        "precomputed_summary": (
                            cached_summary.strip() if has_cached else None
                        ),
                    }
                )

        if not work_items:
            return {}

        min_summaries: list[str] = [""] * len(work_items)
        for idx, item in enumerate(work_items):
            if item["precomputed_summary"] is not None:
                min_summaries[idx] = item["precomputed_summary"]

        if llm_messages:
            generated_summaries: list[str] = []
            for i in range(0, len(llm_messages), self.batch_size):
                chunk = llm_messages[i : i + self.batch_size]
                chunk_outs = self.llm.generate(
                    chunk,
                    max_tokens=DEFAULT_SUMMARY_MAX_TOKENS,
                    temperature=0.0,
                    seed=DEFAULT_SEED,
                    stop=["\n\n", "</output>", "<|im_end|>", "<|endoftext|>"],
                    mode="summarize",
                    enable_thinking=False,
                )
                if isinstance(chunk_outs, str):
                    chunk_outs = [chunk_outs]
                generated_summaries.extend(chunk_outs)

            for pos, item_idx in enumerate(llm_indices):
                min_summaries[item_idx] = (
                    generated_summaries[pos] if pos < len(generated_summaries) else ""
                )

        table_ctx_map = build_table_context(db_profile)
        join_index = build_join_index(db_profile)

        processed_metadata: dict[str, ProcessedColumnMetadata] = {}
        for idx, item in enumerate(work_items):
            col_key = item["col_key"]
            col_stats = item["col_stats"]
            tbl_name = item["table_name"]
            c_name = item["col_name"]
            data_format = str(col_stats.get("data_format") or "STRING")
            raw_summary = min_summaries[idx] if idx < len(min_summaries) else ""
            short_summary = _clean_minimal_summary(
                raw_text=raw_summary,
                table_name=tbl_name,
                col_name=c_name,
            )

            tbl_ctx = table_ctx_map.get(tbl_name)
            col_joins = join_index.get(col_key, [])

            maximal_profile = compose_maximal_profile(
                minimal_profile=short_summary,
                table_name=tbl_name,
                col_name=c_name,
                col_stats=col_stats,
                table_ctx=tbl_ctx,
                joins=col_joins,
            )

            distinct_cnt = int(col_stats.get("distinct_count", 0) or 0)
            null_cnt = int(col_stats.get("null_count", 0) or 0)
            total_r = item["total_rows"]
            raw_is_unique = col_stats.get("is_unique")
            is_unique = (
                bool(raw_is_unique)
                if raw_is_unique is not None
                else bool(distinct_cnt > 0 and total_r > 0 and distinct_cnt == (total_r - null_cnt))
            )

            join_candidates: list[JoinCandidateMetadata] = [
                {
                    "target": j.target_col,
                    "containment": j.containment,
                    "jaccard": j.jaccard,
                    "resemblance": j.resemblance,
                    "overlap_count": j.overlap_count,
                    "is_target_unique": j.is_target_unique,
                    "is_source_unique": j.is_source_unique,
                    "direction": j.direction,
                    "requires_date_cast": j.requires_date_cast,
                }
                for j in col_joins
            ]

            processed_metadata[col_key] = {
                "minimal_profile": short_summary,
                "maximal_profile": maximal_profile,
                "table_name": tbl_name,
                "col_name": c_name,
                "sqlite_type": str(col_stats.get("sqlite_type") or "TEXT"),
                "data_format": data_format,
                "cleaned_from": col_stats.get("cleaned_from"),
                "unparsed_count": int(col_stats.get("unparsed_count", 0) or 0),
                "is_json": bool(col_stats.get("is_json", False)),
                "is_fixed_length": bool(col_stats.get("is_fixed_length", False)),
                "is_free_text": bool(col_stats.get("is_free_text", False)),
                "min_str_len": col_stats.get("min_str_len"),
                "max_str_len": col_stats.get("max_str_len"),
                "null_count": null_cnt,
                "distinct_count": distinct_cnt,
                "is_unique": is_unique,
                "min_val": col_stats.get("min_val"),
                "max_val": col_stats.get("max_val"),
                "top_10_samples": col_stats.get("top_10_samples") or {},
                "sample_values": col_stats.get("sample_values") or [],
                "join_candidates": join_candidates,
            }

        return processed_metadata

    def summarize_calendar(
        self,
        calendar_raw_profile: DatabaseProfile | dict[str, Any],
        business_readme: str = DEFAULT_CALENDAR_README,
    ) -> dict[str, ProcessedColumnMetadata]:
        """Generate Minimal and Maximal profiles for split-level calendar.csv."""
        return self.generate_profiles(
            calendar_raw_profile,
            business_readme=business_readme,
        )


__all__ = [
    "VALID_ENGINE_MODES",
    "ChatMessage",
    "EngineMode",
    "JoinCandidateMetadata",
    "LLMEngineProtocol",
    "ProcessedColumnMetadata",
    "ProfileLLMSummarizer",
    "VLLMEngine",
    "create_engine",
    "format_full_readme",
    "load_business_readme",
]
