"""Single-model batched-wave SQL generator with execution-guided self-correction."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from zaic_2026_datamate.constants import (
    DEFAULT_SEED,
    DEFAULT_SQL_ABSTAIN_THRESHOLD,
    DEFAULT_SQL_MAX_RETRIES,
    DEFAULT_SQL_MAX_ROWS,
    DEFAULT_SQL_MIN_P,
    DEFAULT_SQL_NUM_CANDIDATES,
    DEFAULT_SQL_OUTPUT_TOKEN_BUDGET,
    DEFAULT_SQL_PRESENCE_PENALTY,
    DEFAULT_SQL_REPETITION_PENALTY,
    DEFAULT_SQL_STOP_TOKENS,
    DEFAULT_SQL_TEMPERATURE,
    DEFAULT_SQL_THINKING_TOKEN_BUDGET,
    DEFAULT_SQL_TIMEOUT_SECONDS,
    DEFAULT_SQL_TOP_K,
    DEFAULT_SQL_TOP_P,
)
from zaic_2026_datamate.profiling.profile_summarizer import (
    ChatMessage,
    LLMEngineProtocol,
)
from zaic_2026_datamate.schema_linking.task_aligned_linker import SchemaLinkingResult
from zaic_2026_datamate.sql_generation.grammar_builder import (
    TYPED_SQL_STRUCTURE_GRAMMAR,
)
from zaic_2026_datamate.sql_generation.models import (
    QuestionItem,
    SQLAttempt,
    SQLGenerationResult,
)
from zaic_2026_datamate.sql_generation.prompt_builder import (
    append_repair_turn,
    build_sql_generation_messages,
    build_sql_system_prompt,
)
from zaic_2026_datamate.sql_generation.result_formatter import ResultFormatter
from zaic_2026_datamate.sql_generation.self_consistency import (
    CandidateOutcome,
    select_self_consistency_answer,
)
from zaic_2026_datamate.sql_generation.sql_validator import (
    SQLValidator,
    parse_typed_sql_output,
)
from zaic_2026_datamate.sql_generation.sqlite_executor import (
    SQLiteExecutor,
    check_execution_anomalies,
)

_STATIC_TYPED_SQL_STRUCTURED_OUTPUT: dict[str, str] = {
    "grammar": TYPED_SQL_STRUCTURE_GRAMMAR,
}
logger = logging.getLogger(__name__)


class SQLGenerator:
    """Batched single-model SQL generator with execution-guided self-correction and self-consistency."""

    def __init__(
        self,
        llm_engine: LLMEngineProtocol | Any,
        validator: SQLValidator | None = None,
        *,
        max_retries: int = DEFAULT_SQL_MAX_RETRIES,
        thinking_token_budget: int = DEFAULT_SQL_THINKING_TOKEN_BUDGET,
        output_token_budget: int = DEFAULT_SQL_OUTPUT_TOKEN_BUDGET,
        timeout_seconds: float = DEFAULT_SQL_TIMEOUT_SECONDS,
        max_rows: int = DEFAULT_SQL_MAX_ROWS,
        abstain_on_zero_scalar: bool = True,
        use_structured_grammar: bool = True,
        seed: int = DEFAULT_SEED,
        num_candidates: int = DEFAULT_SQL_NUM_CANDIDATES,
        abstain_threshold: float = DEFAULT_SQL_ABSTAIN_THRESHOLD,
        formatter: ResultFormatter | None = None,
    ) -> None:
        resolved_num_candidates = int(num_candidates)
        if resolved_num_candidates < 1:
            raise ValueError(
                f"num_candidates must be >= 1, got {num_candidates!r}."
            )
        resolved_threshold = float(abstain_threshold)
        if not (0.0 <= resolved_threshold < 1.0):
            raise ValueError(
                f"abstain_threshold must lie in [0.0, 1.0), got {abstain_threshold!r}."
            )

        self.llm_engine = llm_engine
        self.validator = validator or SQLValidator()
        self.formatter = formatter or ResultFormatter()
        self.max_retries = max(0, int(max_retries))
        self.thinking_token_budget = max(0, int(thinking_token_budget))
        self.output_token_budget = max(64, int(output_token_budget))
        self.timeout_seconds = float(timeout_seconds)
        self.max_rows = int(max_rows)
        self.abstain_on_zero_scalar = bool(abstain_on_zero_scalar)
        self.use_structured_grammar = bool(use_structured_grammar)
        self.seed = int(seed)
        self.num_candidates = resolved_num_candidates
        self.abstain_threshold = resolved_threshold

    def _call_llm_batch(
        self,
        messages_batch: list[list[ChatMessage]],
        seeds: list[int],
        *,
        structured_outputs: dict[str, Any] | None = None,
    ) -> list[str]:
        """Run one batched thinking generation wave with fixed Qwen3.5 coding sampling."""
        if not messages_batch:
            return []
        if len(seeds) != len(messages_batch):
            raise ValueError(
                f"Mismatched lengths: {len(seeds)} seeds vs {len(messages_batch)} prompts."
            )

        extra_kwargs: dict[str, Any] = {}
        if structured_outputs is not None:
            extra_kwargs["structured_outputs"] = structured_outputs

        seed_arg: int | list[int] = (
            seeds[0]
            if (self.num_candidates == 1 and len(set(seeds)) == 1)
            else list(seeds)
        )

        raw_outputs = self.llm_engine.generate(
            messages_batch,
            mode="sql_gen",
            enable_thinking=True,
            thinking_token_budget=self.thinking_token_budget,
            max_tokens=self.thinking_token_budget + self.output_token_budget,
            temperature=DEFAULT_SQL_TEMPERATURE,
            top_p=DEFAULT_SQL_TOP_P,
            top_k=DEFAULT_SQL_TOP_K,
            min_p=DEFAULT_SQL_MIN_P,
            presence_penalty=DEFAULT_SQL_PRESENCE_PENALTY,
            repetition_penalty=DEFAULT_SQL_REPETITION_PENALTY,
            seed=seed_arg,
            stop=list(DEFAULT_SQL_STOP_TOKENS),
            **extra_kwargs,
        )
        if isinstance(raw_outputs, str):
            return [raw_outputs]
        return [str(item) for item in raw_outputs]

    def generate_candidates_batch(
        self,
        questions: list[QuestionItem],
        linking_results: list[SchemaLinkingResult],
        processed_metadata: dict[str, Any],
        db_path: Path | str,
        *,
        raw_profile: dict[str, Any] | None = None,
        rulebook_text: str = "",
        business_readme: str = "",
    ) -> list[list[SQLGenerationResult]]:
        """Generate, validate, execute, and self-correct K candidate SQLs per question."""
        if len(questions) != len(linking_results):
            raise ValueError(
                f"Mismatched lengths: {len(questions)} questions vs "
                f"{len(linking_results)} linking_results."
            )
        if not questions:
            return []

        executor = SQLiteExecutor(
            db_path=db_path,
            timeout_seconds=self.timeout_seconds,
            max_rows=self.max_rows,
        )

        # Build the static business system prompt once so every item shares an identical prefix
        shared_system_prompt = build_sql_system_prompt(
            rulebook_text=rulebook_text,
            business_readme=business_readme,
        )

        num_cands = self.num_candidates

        base_conversations: list[list[ChatMessage] | None] = []
        prompt_errors: list[str | None] = []
        for q, link_res in zip(questions, linking_results, strict=True):
            try:
                base_conversations.append(
                    build_sql_generation_messages(
                        question=q.question,
                        as_of_date=q.as_of_date,
                        linking_result=link_res,
                        processed_metadata=processed_metadata,
                        raw_profile=raw_profile,
                        system_prompt=shared_system_prompt,
                    )
                )
                prompt_errors.append(None)
            except Exception as exc:
                logger.exception(
                    "Isolated SQL prompt build error for question %s",
                    q.id,
                )
                base_conversations.append(None)
                prompt_errors.append(f"prompt_build_exception:{type(exc).__name__}")

        structured_output_spec: dict[str, Any] | None = (
            _STATIC_TYPED_SQL_STRUCTURED_OUTPUT
            if self.use_structured_grammar
            else None
        )

        # Keep all K candidates of each question contiguous to maximize vLLM APC hit rate
        conversations: list[list[ChatMessage]] = []
        results: list[SQLGenerationResult] = []
        last_failure_codes: list[str | None] = []
        pending_slots: list[int] = []
        for q_idx in range(len(questions)):
            base_conv = base_conversations[q_idx]
            err_code = prompt_errors[q_idx]
            for _ in range(num_cands):
                slot_idx = len(results)
                if base_conv is not None:
                    conversations.append(list(base_conv))
                    results.append(SQLGenerationResult())
                    last_failure_codes.append(None)
                    pending_slots.append(slot_idx)
                else:
                    conversations.append([])
                    results.append(
                        SQLGenerationResult(
                            abstain_triggered=True,
                            abstain_reason=err_code,
                        )
                    )
                    last_failure_codes.append(err_code)

        for wave in range(self.max_retries + 1):
            if not pending_slots:
                break

            batch_messages = [conversations[slot] for slot in pending_slots]
            batch_seeds = [
                self.seed + wave * num_cands + (slot % num_cands)
                for slot in pending_slots
            ]
            raw_outputs = self._call_llm_batch(
                batch_messages,
                seeds=batch_seeds,
                structured_outputs=structured_output_spec,
            )
            if len(raw_outputs) != len(pending_slots):
                raise RuntimeError(
                    f"LLM returned {len(raw_outputs)} outputs for "
                    f"{len(pending_slots)} prompts in wave {wave}."
                )

            next_pending: list[int] = []
            for slot, raw_output in zip(pending_slots, raw_outputs, strict=True):
                res = results[slot]
                res.llm_calls += 1
                res.retry_count = wave

                try:
                    parsed = parse_typed_sql_output(raw_output)
                    res.thinking_trace = parsed.thinking_trace
                    res.predicted_type = parsed.predicted_type
                    res.reason = parsed.reason

                    if parsed.sql and not res.initial_sql:
                        res.initial_sql = parsed.sql
                    res.final_sql = parsed.sql

                    attempt = SQLAttempt(
                        attempt_index=wave,
                        raw_output=raw_output,
                        thinking_trace=parsed.thinking_trace,
                        predicted_type=parsed.predicted_type,
                        extracted_sql=parsed.sql,
                        reason=parsed.reason,
                        parse_issues=list(parsed.parse_issues),
                    )

                    failure_code: str | None = None
                    feedback: str | None = None

                    if parsed.parse_issues:
                        res.is_valid_syntax = False
                        res.execution = None
                        failure_code = "sql_parse_error"
                        feedback = "\n".join(parsed.parse_issues)
                    elif parsed.predicted_type == "unanswerable":
                        res.is_valid_syntax = True
                        res.execution = None
                        res.abstain_triggered = False
                        res.abstain_reason = None
                        last_failure_codes[slot] = None
                        res.attempts.append(attempt)
                        continue
                    else:
                        validation = self.validator.validate(parsed.sql)
                        attempt.validation_issues = list(validation.issues)
                        res.is_valid_syntax = validation.is_valid
                        if not validation.is_valid:
                            res.execution = None
                            failure_code = "sql_validation_error"
                            feedback = "\n".join(validation.issues)
                        else:
                            exec_res = executor.execute(parsed.sql)
                            res.execution = exec_res
                            attempt.execution_success = exec_res.success
                            attempt.execution_error = exec_res.error
                            attempt.row_count = len(exec_res.rows)
                            attempt.columns = list(exec_res.columns)
                            attempt.sample_rows = [list(r) for r in exec_res.rows[:5]]

                            if not exec_res.success:
                                failure_code = "sqlite_runtime_error"
                                feedback = exec_res.error or "Lỗi thực thi truy vấn SQLite."
                            else:
                                anomaly_code, anomaly_msg = check_execution_anomalies(
                                    exec_res,
                                    parsed.predicted_type,
                                    abstain_on_zero_scalar=self.abstain_on_zero_scalar,
                                )
                                attempt.anomaly_code = anomaly_code
                                attempt.anomaly_message = anomaly_msg
                                if anomaly_code is not None:
                                    failure_code = anomaly_code
                                    feedback = anomaly_msg

                    res.attempts.append(attempt)
                    last_failure_codes[slot] = failure_code

                    if failure_code is None:
                        res.abstain_triggered = False
                        res.abstain_reason = None
                    elif wave < self.max_retries:
                        conversations[slot] = append_repair_turn(
                            conversations[slot],
                            failed_type=parsed.predicted_type,
                            failed_sql=parsed.sql,
                            raw_payload_snippet=raw_output,
                            error_feedback=feedback or failure_code,
                        )
                        next_pending.append(slot)
                except Exception as exc:
                    q_id = questions[slot // num_cands].id
                    logger.exception(
                        "Isolated candidate processing error for question %s (slot=%d, wave=%d)",
                        q_id,
                        slot,
                        wave,
                    )
                    res.is_valid_syntax = False
                    res.execution = None
                    last_failure_codes[slot] = f"candidate_exception:{type(exc).__name__}"

            pending_slots = next_pending

        for slot, res in enumerate(results):
            if last_failure_codes[slot] is not None:
                res.abstain_triggered = True
                res.abstain_reason = last_failure_codes[slot]

        return [
            results[q_idx * num_cands : (q_idx + 1) * num_cands]
            for q_idx in range(len(questions))
        ]

    def generate_batch(
        self,
        questions: list[QuestionItem],
        linking_results: list[SchemaLinkingResult],
        processed_metadata: dict[str, Any],
        db_path: Path | str,
        *,
        raw_profile: dict[str, Any] | None = None,
        rulebook_text: str = "",
        business_readme: str = "",
    ) -> list[SQLGenerationResult]:
        """Generate SQL candidates across a business batch and aggregate via self-consistency."""
        all_candidates = self.generate_candidates_batch(
            questions=questions,
            linking_results=linking_results,
            processed_metadata=processed_metadata,
            db_path=db_path,
            raw_profile=raw_profile,
            rulebook_text=rulebook_text,
            business_readme=business_readme,
        )
        if not all_candidates:
            return []

        if self.num_candidates == 1:
            return [cands[0] for cands in all_candidates]

        aggregated: list[SQLGenerationResult] = []
        for q_item, cands in zip(questions, all_candidates, strict=True):
            total_llm_calls = sum(cand.llm_calls for cand in cands)
            try:
                outcomes: list[CandidateOutcome] = []
                for cand_idx, cand in enumerate(cands):
                    fmt_type, fmt_answer, fmt_reason = self.formatter.format_result(
                        cand.execution,
                        cand.predicted_type,
                        abstain_triggered=cand.abstain_triggered,
                        reason=cand.reason,
                    )
                    outcomes.append(
                        CandidateOutcome(
                            candidate_index=cand_idx,
                            seed=self.seed + cand_idx,
                            formatted_type=fmt_type,
                            formatted_answer=fmt_answer,
                            formatted_reason=fmt_reason,
                            generation=cand,
                        )
                    )

                decision = select_self_consistency_answer(
                    outcomes,
                    abstain_threshold=self.abstain_threshold,
                )

                if (
                    decision.decision == "answer"
                    and decision.selected_candidate_index is not None
                ):
                    winner = cands[decision.selected_candidate_index]
                    aggregated.append(
                        SQLGenerationResult(
                            initial_sql=winner.initial_sql,
                            final_sql=winner.final_sql,
                            predicted_type=winner.predicted_type,
                            reason=winner.reason,
                            thinking_trace=winner.thinking_trace,
                            retry_count=winner.retry_count,
                            attempts=list(winner.attempts),
                            execution=winner.execution,
                            is_valid_syntax=winner.is_valid_syntax,
                            llm_calls=total_llm_calls,
                            abstain_triggered=False,
                            abstain_reason=None,
                            self_consistency=decision,
                        )
                    )
                else:
                    aggregated.append(
                        SQLGenerationResult(
                            initial_sql="",
                            final_sql="",
                            predicted_type=None,
                            reason=None,
                            thinking_trace="",
                            retry_count=max((cand.retry_count for cand in cands), default=0),
                            attempts=[],
                            execution=None,
                            is_valid_syntax=False,
                            llm_calls=total_llm_calls,
                            abstain_triggered=True,
                            abstain_reason=decision.selection_reason,
                            self_consistency=decision,
                        )
                    )
            except Exception as exc:
                logger.exception(
                    "Isolated self-consistency aggregation error for question %s",
                    q_item.id,
                )
                aggregated.append(
                    SQLGenerationResult(
                        initial_sql="",
                        final_sql="",
                        predicted_type=None,
                        reason=None,
                        thinking_trace="",
                        retry_count=max((cand.retry_count for cand in cands), default=0),
                        attempts=[],
                        execution=None,
                        is_valid_syntax=False,
                        llm_calls=total_llm_calls,
                        abstain_triggered=True,
                        abstain_reason=f"aggregation_exception:{type(exc).__name__}",
                    )
                )

        return aggregated

    def generate_single(
        self,
        question_item: QuestionItem,
        linking_result: SchemaLinkingResult,
        processed_metadata: dict[str, Any],
        db_path: Path | str,
        *,
        raw_profile: dict[str, Any] | None = None,
        rulebook_text: str = "",
        business_readme: str = "",
    ) -> SQLGenerationResult:
        """Convenience wrapper around ``generate_batch`` for a single question."""
        return self.generate_batch(
            questions=[question_item],
            linking_results=[linking_result],
            processed_metadata=processed_metadata,
            db_path=db_path,
            raw_profile=raw_profile,
            rulebook_text=rulebook_text,
            business_readme=business_readme,
        )[0]


__all__ = ["SQLGenerator"]
