"""Single-model batched-wave SQL generator with execution-guided self-correction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from zaic_2026_datamate.constants import (
    DEFAULT_SQL_MAX_RETRIES,
    DEFAULT_SQL_MAX_ROWS,
    DEFAULT_SQL_MIN_P,
    DEFAULT_SQL_OUTPUT_TOKEN_BUDGET,
    DEFAULT_SQL_PRESENCE_PENALTY,
    DEFAULT_SQL_REPETITION_PENALTY,
    DEFAULT_SQL_SEED,
    DEFAULT_SQL_STOP_TOKENS,
    DEFAULT_SQL_TEMPERATURE,
    DEFAULT_SQL_THINKING_TOKEN_BUDGET,
    DEFAULT_SQL_TIMEOUT_SECONDS,
    DEFAULT_SQL_TOP_K,
    DEFAULT_SQL_TOP_P,
)
from zaic_2026_datamate.grammar_builder import (
    build_typed_sql_grammar,
    extract_schema_identifiers,
)
from zaic_2026_datamate.profiling.profile_summarizer import (
    ChatMessage,
    LLMEngineProtocol,
)
from zaic_2026_datamate.schema_linking.context_builder import SchemaContextBuilder
from zaic_2026_datamate.schema_linking.task_aligned_linker import SchemaLinkingResult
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
from zaic_2026_datamate.sql_generation.sql_validator import (
    SQLValidator,
    parse_typed_sql_output,
)
from zaic_2026_datamate.sql_generation.sqlite_executor import (
    SQLiteExecutor,
    check_execution_anomalies,
)


class SQLGenerator:
    """Batched single-model SQL generator with execution-guided multi-turn repair."""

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
        constrain_schema_identifiers: bool = True,
        allow_quoted_alias: bool = False,
    ) -> None:
        self.llm_engine = llm_engine
        self.validator = validator or SQLValidator()
        self.max_retries = max(0, int(max_retries))
        self.thinking_token_budget = max(0, int(thinking_token_budget))
        self.output_token_budget = max(64, int(output_token_budget))
        self.timeout_seconds = float(timeout_seconds)
        self.max_rows = int(max_rows)
        self.abstain_on_zero_scalar = bool(abstain_on_zero_scalar)
        self.use_structured_grammar = bool(use_structured_grammar)
        self.constrain_schema_identifiers = bool(constrain_schema_identifiers)
        self.allow_quoted_alias = bool(allow_quoted_alias)

    def _build_question_structured_output(
        self,
        linking_result: SchemaLinkingResult,
        processed_metadata: dict[str, Any],
        raw_profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a per-question post-</think> EBNF grammar spec from runtime metadata."""
        identifiers: list[str] | None = None
        if self.constrain_schema_identifiers:
            if linking_result.final_linked_schema:
                linked_source = (
                    linking_result.canonical_schema
                    or linking_result.final_linked_schema
                )
                identifiers = extract_schema_identifiers(
                    linked_source,
                    processed_metadata,
                    raw_profile=raw_profile,
                    include_remaining_columns=True,
                )
            else:
                all_cols = SchemaContextBuilder().get_all_tables_and_columns(
                    processed_metadata,
                    raw_profile=raw_profile,
                )
                identifiers = extract_schema_identifiers(
                    all_cols,
                    processed_metadata,
                    include_remaining_columns=False,
                )

        grammar = build_typed_sql_grammar(
            identifiers=identifiers,
            allow_quoted_alias=self.allow_quoted_alias,
        )
        return {"grammar": grammar}

    def _call_llm_batch(
        self,
        messages_batch: list[list[ChatMessage]],
        wave: int,
        *,
        structured_outputs: list[dict[str, Any]] | None = None,
    ) -> list[str]:
        """Run one batched thinking generation wave with fixed Qwen3.5 coding sampling."""
        if not messages_batch:
            return []

        extra_kwargs: dict[str, Any] = {}
        if structured_outputs is not None:
            extra_kwargs["structured_outputs"] = structured_outputs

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
            seed=DEFAULT_SQL_SEED + wave,
            stop=list(DEFAULT_SQL_STOP_TOKENS),
            **extra_kwargs,
        )
        if isinstance(raw_outputs, str):
            return [raw_outputs]
        return [str(item) for item in raw_outputs]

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
        """Generate, validate, execute, and self-correct SQL across a business batch."""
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

        conversations: list[list[ChatMessage]] = [
            build_sql_generation_messages(
                question=q.question,
                as_of_date=q.as_of_date,
                linking_result=link_res,
                processed_metadata=processed_metadata,
                raw_profile=raw_profile,
                system_prompt=shared_system_prompt,
            )
            for q, link_res in zip(questions, linking_results, strict=True)
        ]

        per_question_structured_outputs: list[dict[str, Any]] | None = (
            [
                self._build_question_structured_output(
                    link_res,
                    processed_metadata=processed_metadata,
                    raw_profile=raw_profile,
                )
                for link_res in linking_results
            ]
            if self.use_structured_grammar
            else None
        )

        results: list[SQLGenerationResult] = [SQLGenerationResult() for _ in questions]
        last_failure_codes: list[str | None] = [None for _ in questions]
        pending_indices: list[int] = list(range(len(questions)))

        for wave in range(self.max_retries + 1):
            if not pending_indices:
                break

            batch_messages = [conversations[idx] for idx in pending_indices]
            batch_structured = (
                [per_question_structured_outputs[idx] for idx in pending_indices]
                if per_question_structured_outputs is not None
                else None
            )
            raw_outputs = self._call_llm_batch(
                batch_messages,
                wave=wave,
                structured_outputs=batch_structured,
            )
            if len(raw_outputs) != len(pending_indices):
                raise RuntimeError(
                    f"LLM returned {len(raw_outputs)} outputs for "
                    f"{len(pending_indices)} prompts in wave {wave}."
                )

            next_pending: list[int] = []
            for idx, raw_output in zip(pending_indices, raw_outputs, strict=True):
                res = results[idx]
                res.llm_calls += 1
                res.retry_count = wave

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
                    last_failure_codes[idx] = None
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
                last_failure_codes[idx] = failure_code

                if failure_code is None:
                    res.abstain_triggered = False
                    res.abstain_reason = None
                elif wave < self.max_retries:
                    conversations[idx] = append_repair_turn(
                        conversations[idx],
                        failed_type=parsed.predicted_type,
                        failed_sql=parsed.sql,
                        raw_payload_snippet=raw_output,
                        error_feedback=feedback or failure_code,
                    )
                    next_pending.append(idx)

            pending_indices = next_pending

        for idx, res in enumerate(results):
            if last_failure_codes[idx] is not None:
                res.abstain_triggered = True
                res.abstain_reason = last_failure_codes[idx]

        return results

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
