"""End-to-end SQL generation and submission pipeline for ZAIC 2026 DataMate."""

from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from zaic_2026_datamate.constants import (
    DEFAULT_EMBED_MODEL_PATH,
    DEFAULT_LINKING_MAX_RETRIES,
    DEFAULT_LOCAL_EMBED_GPU_UTIL,
    DEFAULT_LOGS_DIR,
    DEFAULT_PROD_EMBED_GPU_UTIL,
    DEFAULT_PROFILE_CACHE_DIR,
    DEFAULT_SEED,
    DEFAULT_SQL_ABSTAIN_THRESHOLD,
    DEFAULT_SQL_MAX_RETRIES,
    DEFAULT_SQL_MAX_ROWS,
    DEFAULT_SQL_NUM_CANDIDATES,
    DEFAULT_SQL_TIMEOUT_SECONDS,
    DEFAULT_SUBMISSION_PATH,
)
from zaic_2026_datamate.ingestion import resolve_split_paths
from zaic_2026_datamate.profiling.profile_manager import (
    ProfilingOrchestrator,
    _write_json_atomic,
    profile_split,
    resolve_biz_dir,
)
from zaic_2026_datamate.profiling.profile_summarizer import (
    LLMEngineProtocol,
    create_engine,
    load_business_readme,
)
from zaic_2026_datamate.schema_linking.context_builder import SchemaContextBuilder
from zaic_2026_datamate.schema_linking.task_aligned_linker import (
    SchemaLinkingResult,
    TaskAlignedSchemaLinker,
)
from zaic_2026_datamate.sql_generation.models import (
    QuestionItem,
    QuestionSubmission,
)
from zaic_2026_datamate.sql_generation.result_formatter import ResultFormatter
from zaic_2026_datamate.sql_generation.sql_generator import SQLGenerator

logger = logging.getLogger(__name__)

_SAFE_LOG_ID_RE: re.Pattern[str] = re.compile(r"[^A-Za-z0-9._-]+")


def _read_text_file(path: Path | None) -> str:
    """Safely read and NFC-normalize a UTF-8 text file."""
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


def _safe_log_filename(question_id: str) -> str:
    """Convert a question ID into a safe log filename."""
    cleaned = _SAFE_LOG_ID_RE.sub("_", question_id.strip()) or "unknown"
    return f"{cleaned}.json"


def _summarize_linking_result(link_res: SchemaLinkingResult) -> dict[str, Any]:
    """Build a compact diagnostic summary of a SchemaLinkingResult for logs."""
    return {
        "final_linked_columns": sorted(link_res.final_linked_schema),
        "canonical_columns": sorted(link_res.canonical_schema),
        "preserved_keys": sorted(link_res.preserved_keys),
        "grounded_literals_count": len(link_res.grounded_literals),
        "grounded_literals": list(link_res.grounded_literals),
        "total_retries": link_res.total_retries,
        "llm_calls": link_res.llm_calls,
        "small_db_fast_path": link_res.small_db_fast_path,
    }


def resolve_embed_gpu_memory_utilization(
    embed_gpu_memory_utilization: float | None,
    *,
    local: bool = False,
) -> float:
    """Resolve embedding VRAM budget: 0.20 for local runs, 0.10 for production runs."""
    if embed_gpu_memory_utilization is not None:
        return float(embed_gpu_memory_utilization)
    return DEFAULT_LOCAL_EMBED_GPU_UTIL if local else DEFAULT_PROD_EMBED_GPU_UTIL


class SQLGenerationPipeline:
    """Coordinates profiling cache reuse, schema linking, SQL generation, and JSONL output."""

    def __init__(
        self,
        data_dir: Path | str,
        rulebook_path: Path | str | None,
        llm_engine: LLMEngineProtocol | Any | None = None,
        *,
        embedder: Any | None = None,
        vector_model_path: str = DEFAULT_EMBED_MODEL_PATH,
        embed_gpu_memory_utilization: float | None = None,
        calendar_path: Path | str | None = None,
        output_path: Path | str = DEFAULT_SUBMISSION_PATH,
        logs_dir: Path | str = DEFAULT_LOGS_DIR,
        cache_base_dir: Path | str = DEFAULT_PROFILE_CACHE_DIR,
        split_name_or_path: str | Path | None = None,
        questions_path: Path | str | None = None,
        cases: str = "ce",
        linking_max_retries: int = DEFAULT_LINKING_MAX_RETRIES,
        max_retries: int = DEFAULT_SQL_MAX_RETRIES,
        timeout_seconds: float = DEFAULT_SQL_TIMEOUT_SECONDS,
        max_rows: int = DEFAULT_SQL_MAX_ROWS,
        abstain_on_zero_scalar: bool = True,
        local: bool = False,
        model: str | None = None,
        gpu_memory_utilization: float | None = None,
        quantize: str | None = None,
        linear_backend: str | None = None,
        use_structured_grammar: bool = True,
        seed: int = DEFAULT_SEED,
        num_candidates: int = DEFAULT_SQL_NUM_CANDIDATES,
        abstain_threshold: float = DEFAULT_SQL_ABSTAIN_THRESHOLD,
    ) -> None:
        resolved_num_candidates = int(num_candidates)
        if resolved_num_candidates < 1:
            raise ValueError(
                f"num_candidates must be >= 1, got {num_candidates!r}."
            )
        resolved_abstain_threshold = float(abstain_threshold)
        if not (0.0 <= resolved_abstain_threshold < 1.0):
            raise ValueError(
                f"abstain_threshold must lie in [0.0, 1.0), got {abstain_threshold!r}."
            )

        self.data_dir = Path(data_dir).resolve()
        self.rulebook_path = Path(rulebook_path).resolve() if rulebook_path else None
        self.llm_engine = llm_engine
        self.embedder = embedder
        self.vector_model_path = vector_model_path
        self.local = bool(local)
        self.embed_gpu_memory_utilization = resolve_embed_gpu_memory_utilization(
            embed_gpu_memory_utilization,
            local=self.local,
        )
        self.calendar_path = Path(calendar_path).resolve() if calendar_path else None
        self.output_path = Path(output_path)
        self.logs_dir = Path(logs_dir)
        self.cache_base_dir = Path(cache_base_dir).resolve()
        self.split_name_or_path = (
            split_name_or_path
            if split_name_or_path is not None
            else self.data_dir.parent
        )
        self.questions_path = Path(questions_path).resolve() if questions_path else None
        self.cases = cases
        self.linking_max_retries = max(0, int(linking_max_retries))
        self.max_retries = max(0, int(max_retries))
        self.timeout_seconds = float(timeout_seconds)
        self.max_rows = int(max_rows)
        self.abstain_on_zero_scalar = bool(abstain_on_zero_scalar)
        self.model = model
        self.gpu_memory_utilization = gpu_memory_utilization
        self.quantize = quantize
        self.linear_backend = linear_backend
        self.use_structured_grammar = bool(use_structured_grammar)
        self.seed = int(seed)
        self.num_candidates = resolved_num_candidates
        self.abstain_threshold = resolved_abstain_threshold
        self.formatter = ResultFormatter()

    @classmethod
    def from_split(
        cls,
        split: str | Path,
        *,
        questions_path: Path | str | None = None,
        llm_engine: LLMEngineProtocol | Any | None = None,
        embedder: Any | None = None,
        vector_model_path: str = DEFAULT_EMBED_MODEL_PATH,
        embed_gpu_memory_utilization: float | None = None,
        cache_dir: Path | str | None = None,
        result_dir: Path | str | None = None,
        cases: str = "ce",
        max_retries: int = DEFAULT_SQL_MAX_RETRIES,
        abstain_on_zero_scalar: bool = True,
        local: bool = False,
        model: str | None = None,
        gpu_memory_utilization: float | None = None,
        quantize: str | None = None,
        linear_backend: str | None = None,
        use_structured_grammar: bool = True,
        seed: int = DEFAULT_SEED,
        num_candidates: int = DEFAULT_SQL_NUM_CANDIDATES,
        abstain_threshold: float = DEFAULT_SQL_ABSTAIN_THRESHOLD,
    ) -> SQLGenerationPipeline:
        """Create a pipeline configured from a dataset split name or directory path."""
        paths = resolve_split_paths(
            split,
            require_questions=(questions_path is None),
        )
        split_dir: Path = paths["split_dir"]
        data_dir: Path = paths["data_dir"]
        rulebook_path: Path | None = paths["rulebook_path"]
        calendar_path: Path | None = paths["calendar_path"]
        resolved_questions_path: Path | None = (
            Path(questions_path).resolve()
            if questions_path is not None
            else paths["questions_path"]
        )

        # When a subset split inherits data/ from its parent split, reuse the parent split's cache dir
        cache_split_name = (
            data_dir.parent.name
            if data_dir.name == "data" and data_dir.parent != split_dir
            else split_dir.name
        )
        resolved_cache_base = (
            Path(cache_dir).resolve()
            if cache_dir is not None
            else (DEFAULT_PROFILE_CACHE_DIR / cache_split_name).resolve()
        )
        if result_dir is not None:
            resolved_result_dir = Path(result_dir).resolve()
            output_path = resolved_result_dir / "submission.jsonl"
            logs_dir = resolved_result_dir / "logs"
        else:
            output_path = DEFAULT_SUBMISSION_PATH
            logs_dir = DEFAULT_LOGS_DIR

        return cls(
            data_dir=data_dir,
            rulebook_path=rulebook_path,
            llm_engine=llm_engine,
            embedder=embedder,
            vector_model_path=vector_model_path,
            embed_gpu_memory_utilization=embed_gpu_memory_utilization,
            calendar_path=calendar_path,
            output_path=output_path,
            logs_dir=logs_dir,
            cache_base_dir=resolved_cache_base,
            split_name_or_path=split,
            questions_path=resolved_questions_path,
            cases=cases,
            max_retries=max_retries,
            abstain_on_zero_scalar=abstain_on_zero_scalar,
            local=local,
            model=model,
            gpu_memory_utilization=gpu_memory_utilization,
            quantize=quantize,
            linear_backend=linear_backend,
            use_structured_grammar=use_structured_grammar,
            seed=seed,
            num_candidates=num_candidates,
            abstain_threshold=abstain_threshold,
        )

    def load_questions(
        self,
        questions_path: Path | str | None = None,
        *,
        biz_id: str | None = None,
        question_id: str | None = None,
        limit: int | None = None,
    ) -> list[QuestionItem]:
        """Load and optionally filter questions from a JSONL file."""
        target_path = (
            Path(questions_path).resolve()
            if questions_path is not None
            else self.questions_path
        )
        if target_path is None or not target_path.is_file():
            raise FileNotFoundError(f"Questions file not found: {target_path}")

        target_biz_name: str | None = None
        if biz_id:
            resolved_dir = resolve_biz_dir(self.data_dir, biz_id)
            target_biz_name = resolved_dir.name if resolved_dir is not None else biz_id.strip()

        items: list[QuestionItem] = []
        with open(target_path, encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                item = QuestionItem.from_dict(json.loads(stripped))
                if target_biz_name is not None:
                    item_dir = resolve_biz_dir(self.data_dir, item.business_id)
                    item_biz_name = (
                        item_dir.name if item_dir is not None else item.business_id.strip()
                    )
                    if item_biz_name != target_biz_name:
                        continue
                if question_id and item.id != question_id:
                    continue
                items.append(item)
                if limit is not None and len(items) >= limit:
                    break
        return items

    def _business_cache_dir(self, biz_name: str) -> Path:
        """Resolve the cache subdirectory for a single business."""
        if self.cache_base_dir.name == f"cache_{biz_name}":
            return self.cache_base_dir
        return self.cache_base_dir / f"cache_{biz_name}"

    def _ensure_profiling_caches(self, business_dirs: list[Path]) -> dict[str, str]:
        """Rebuild any missing business profiling caches before loading the SQL LLM.

        Isolates failures per business and returns a map of ``biz_dir.name -> error_reason``
        so failed businesses abstain cleanly without crashing the pipeline or triggering
        ``profile_split`` after the SQL LLM is allocated on GPU.
        """
        preflight_errors: dict[str, str] = {}
        for biz_dir in business_dirs:
            try:
                cache_dir = self._business_cache_dir(biz_dir.name)
                probe = ProfilingOrchestrator(
                    business_dir=biz_dir,
                    llm_engine=None,
                    rulebook_path=self.rulebook_path,
                    embedder=self.embedder,
                    vector_model_path=self.vector_model_path,
                    embed_gpu_memory_utilization=self.embed_gpu_memory_utilization,
                    cache_dir=cache_dir,
                    calendar_path=self.calendar_path,
                )
                if not probe.has_valid_cache():
                    profile_base = (
                        cache_dir.parent
                        if cache_dir.name == f"cache_{biz_dir.name}"
                        else cache_dir
                    )
                    profile_split(
                        split=self.split_name_or_path,
                        biz_id=biz_dir.name,
                        output_dir=profile_base,
                        local=self.local,
                        linear_backend=self.linear_backend,
                        vector_model_path=self.vector_model_path,
                        embed_gpu_memory_utilization=self.embed_gpu_memory_utilization,
                        embedder=self.embedder,
                    )
            except Exception as exc:
                logger.exception(
                    "Preflight profiling failed for business %s",
                    biz_dir.name,
                )
                preflight_errors[biz_dir.name] = (
                    f"preflight_profiling_error:{type(exc).__name__}:{exc}"
                )
        return preflight_errors

    def _ensure_llm_engine(self) -> LLMEngineProtocol | Any:
        """Lazily create the single sql_gen VLLMEngine if one was not injected."""
        if self.llm_engine is None:
            self.llm_engine = create_engine(
                local=self.local,
                mode="sql_gen",
                model=self.model,
                gpu_memory_utilization=self.gpu_memory_utilization,
                quantize=self.quantize,
                linear_backend=self.linear_backend,
            )
        return self.llm_engine

    def _write_submission_and_log(
        self,
        out_handle: Any,
        question_item: QuestionItem,
        submission: QuestionSubmission,
    ) -> None:
        """Stream one JSONL line with immediate flush and persist its diagnostic log."""
        out_handle.write(
            json.dumps(submission.to_submission_dict(), ensure_ascii=False) + "\n"
        )
        out_handle.flush()

        log_path = self.logs_dir / _safe_log_filename(question_item.id)
        try:
            _write_json_atomic(log_path, submission.to_trace_log(question_item))
        except Exception:
            logger.exception(
                "Failed to write trace log for question %s",
                question_item.id,
            )

    def _emit_abstain_for_items(
        self,
        out_handle: Any,
        items: list[QuestionItem],
        selection_reason: str,
        elapsed_seconds: float = 0.0,
    ) -> list[QuestionSubmission]:
        """Emit abstain entries for a batch of questions after an unrecoverable error."""
        submissions: list[QuestionSubmission] = []
        for item in items:
            sub = QuestionSubmission(
                id=item.id,
                type="abstain",
                answer=None,
                reason=None,
                elapsed_seconds=elapsed_seconds,
                selection_reason=selection_reason,
            )
            self._write_submission_and_log(out_handle, item, sub)
            submissions.append(sub)
        return submissions

    def run(
        self,
        questions: list[QuestionItem] | None = None,
        *,
        questions_path: Path | str | None = None,
        biz_id: str | None = None,
        question_id: str | None = None,
        limit: int | None = None,
    ) -> list[QuestionSubmission]:
        """Execute the full pipeline grouped by business and stream submission.jsonl."""
        items = (
            list(questions)
            if questions is not None
            else self.load_questions(
                questions_path=questions_path,
                biz_id=biz_id,
                question_id=question_id,
                limit=limit,
            )
        )

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        if not items:
            self.output_path.write_text("", encoding="utf-8")
            return []

        grouped: dict[str, list[QuestionItem]] = defaultdict(list)
        for item in items:
            grouped[item.business_id].append(item)

        sorted_biz_ids = sorted(grouped.keys())
        resolved_dirs: dict[str, Path | None] = {
            b_id: resolve_biz_dir(self.data_dir, b_id) for b_id in sorted_biz_ids
        }

        # Ensure profiling caches before creating sql_gen LLM to avoid VRAM contention
        valid_biz_dirs = [d for d in resolved_dirs.values() if d is not None]
        preflight_errors: dict[str, str] = {}
        if valid_biz_dirs and self.llm_engine is None:
            preflight_errors = self._ensure_profiling_caches(valid_biz_dirs)

        llm_engine = self._ensure_llm_engine()
        rulebook_text = _read_text_file(self.rulebook_path)

        linker = TaskAlignedSchemaLinker(
            llm_engine=llm_engine,
            context_builder=SchemaContextBuilder(),
            max_retries=self.linking_max_retries,
            seed=self.seed,
        )
        sql_generator = SQLGenerator(
            llm_engine=llm_engine,
            max_retries=self.max_retries,
            timeout_seconds=self.timeout_seconds,
            max_rows=self.max_rows,
            abstain_on_zero_scalar=self.abstain_on_zero_scalar,
            use_structured_grammar=self.use_structured_grammar,
            seed=self.seed,
            num_candidates=self.num_candidates,
            abstain_threshold=self.abstain_threshold,
            formatter=self.formatter,
        )

        all_submissions: list[QuestionSubmission] = []
        active_embedder = self.embedder

        with open(self.output_path, "w", encoding="utf-8") as out_handle:
            for b_id in sorted_biz_ids:
                biz_items = grouped[b_id]
                biz_dir = resolved_dirs[b_id]
                biz_start = time.perf_counter()

                if biz_dir is None or not biz_dir.is_dir():
                    logger.error("Business directory not found for business_id=%s", b_id)
                    all_submissions.extend(
                        self._emit_abstain_for_items(
                            out_handle,
                            biz_items,
                            selection_reason=f"business_dir_not_found:{b_id}",
                        )
                    )
                    continue

                if biz_dir.name in preflight_errors:
                    all_submissions.extend(
                        self._emit_abstain_for_items(
                            out_handle,
                            biz_items,
                            selection_reason=preflight_errors[biz_dir.name],
                        )
                    )
                    continue

                emitted_count = 0
                try:
                    cache_dir = self._business_cache_dir(biz_dir.name)
                    probe = ProfilingOrchestrator(
                        business_dir=biz_dir,
                        llm_engine=None,
                        rulebook_path=self.rulebook_path,
                        embedder=active_embedder,
                        vector_model_path=self.vector_model_path,
                        embed_gpu_memory_utilization=self.embed_gpu_memory_utilization,
                        cache_dir=cache_dir,
                        calendar_path=self.calendar_path,
                    )
                    if not probe.has_valid_cache():
                        profile_base = (
                            cache_dir.parent
                            if cache_dir.name == f"cache_{biz_dir.name}"
                            else cache_dir
                        )
                        profile_split(
                            split=self.split_name_or_path,
                            biz_id=biz_dir.name,
                            output_dir=profile_base,
                            local=self.local,
                            linear_backend=self.linear_backend,
                            vector_model_path=self.vector_model_path,
                            embed_gpu_memory_utilization=self.embed_gpu_memory_utilization,
                            embedder=active_embedder,
                        )

                    business_readme = load_business_readme(biz_dir)

                    with ProfilingOrchestrator(
                        business_dir=biz_dir,
                        llm_engine=None,
                        rulebook_path=self.rulebook_path,
                        embedder=active_embedder,
                        vector_model_path=self.vector_model_path,
                        embed_gpu_memory_utilization=self.embed_gpu_memory_utilization,
                        cache_dir=cache_dir,
                        calendar_path=self.calendar_path,
                    ) as orchestrator:
                        profiling_res = orchestrator.run_pipeline(force_rebuild=False)
                        if (
                            active_embedder is None
                            and profiling_res["vector_indexer"]._embedder is not None
                        ):
                            active_embedder = profiling_res["vector_indexer"]._embedder

                        db_path = profiling_res.get("db_path")
                        if db_path is None or not Path(db_path).is_file():
                            logger.error(
                                "Missing SQLite database for business=%s (db_path=%s)",
                                biz_dir.name,
                                db_path,
                            )
                            all_submissions.extend(
                                self._emit_abstain_for_items(
                                    out_handle,
                                    biz_items,
                                    selection_reason=f"missing_db_path:{biz_dir.name}",
                                )
                            )
                            emitted_count = len(biz_items)
                            continue

                        question_dicts = [
                            {
                                "id": q.id,
                                "business_id": q.business_id,
                                "question": q.question,
                                "as_of_date": q.as_of_date,
                            }
                            for q in biz_items
                        ]

                        linking_results = linker.link_batch(
                            question_dicts,
                            profiling_result=profiling_res,
                            business_readme=business_readme,
                            rulebook_text=rulebook_text,
                            cases=self.cases,
                            max_retries=self.linking_max_retries,
                            cache_dir=orchestrator.cache_dir,
                        )
                        if (
                            active_embedder is None
                            and profiling_res["vector_indexer"]._embedder is not None
                        ):
                            active_embedder = profiling_res["vector_indexer"]._embedder

                        sql_results = sql_generator.generate_batch(
                            questions=biz_items,
                            linking_results=linking_results,
                            processed_metadata=profiling_res["metadata"],
                            db_path=db_path,
                            raw_profile=profiling_res.get("raw_profile"),
                            rulebook_text=rulebook_text,
                            business_readme=business_readme,
                        )

                        per_question_elapsed = (
                            time.perf_counter() - biz_start
                        ) / max(1, len(biz_items))

                        for q_item, link_res, sql_res in zip(
                            biz_items, linking_results, sql_results, strict=True
                        ):
                            try:
                                sc_decision = sql_res.self_consistency
                                if sc_decision is not None:
                                    final_type = sc_decision.final_type
                                    final_answer = sc_decision.final_answer
                                    final_reason = sc_decision.final_reason
                                    sel_reason = sc_decision.selection_reason
                                else:
                                    final_type, final_answer, final_reason = (
                                        self.formatter.format_result(
                                            sql_res.execution,
                                            sql_res.predicted_type,
                                            abstain_triggered=sql_res.abstain_triggered,
                                            reason=sql_res.reason,
                                        )
                                    )
                                    if final_type == "abstain":
                                        sel_reason = (
                                            sql_res.abstain_reason
                                            or "formatter_abstain_guardrail"
                                        )
                                    elif final_type == "unanswerable":
                                        sel_reason = "model_declared_unanswerable"
                                    else:
                                        sel_reason = (
                                            f"sql_execution_ok_wave_{sql_res.retry_count}"
                                        )

                                sub = QuestionSubmission(
                                    id=q_item.id,
                                    type=final_type,
                                    answer=final_answer,
                                    reason=final_reason,
                                    elapsed_seconds=per_question_elapsed,
                                    selection_reason=sel_reason,
                                    linking_summary=_summarize_linking_result(link_res),
                                    sql_generation=sql_res,
                                )
                            except Exception as exc:
                                logger.exception(
                                    "Unexpected error formatting question %s",
                                    q_item.id,
                                )
                                sub = QuestionSubmission(
                                    id=q_item.id,
                                    type="abstain",
                                    answer=None,
                                    reason=None,
                                    elapsed_seconds=per_question_elapsed,
                                    selection_reason=f"question_exception:{type(exc).__name__}:{exc}",
                                    linking_summary=_summarize_linking_result(link_res),
                                    sql_generation=sql_res,
                                )

                            self._write_submission_and_log(out_handle, q_item, sub)
                            all_submissions.append(sub)
                            emitted_count += 1
                except Exception as exc:
                    logger.exception(
                        "Unexpected error processing business %s",
                        b_id,
                    )
                    remaining_items = biz_items[emitted_count:]
                    if remaining_items:
                        all_submissions.extend(
                            self._emit_abstain_for_items(
                                out_handle,
                                remaining_items,
                                selection_reason=f"business_exception:{type(exc).__name__}:{exc}",
                                elapsed_seconds=(time.perf_counter() - biz_start)
                                / max(1, len(biz_items)),
                            )
                        )

        return all_submissions


__all__ = [
    "SQLGenerationPipeline",
    "resolve_embed_gpu_memory_utilization",
]
