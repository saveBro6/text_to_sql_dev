"""SQL generation, execution-guided self-correction, and submission package."""

from zaic_2026_datamate.sql_generation.grammar_builder import (
    ANSWER_SQL_TYPES,
    TYPED_SQL_STRUCTURE_GRAMMAR,
    build_typed_sql_grammar,
)
from zaic_2026_datamate.sql_generation.models import (
    SCALAR_ANSWER_TYPES,
    VALID_DATAMATE_TYPES,
    VALID_MODEL_ANSWER_TYPES,
    DataMateAnswerType,
    ExecutionResult,
    ModelAnswerType,
    ParsedSQLOutput,
    QuestionItem,
    QuestionSubmission,
    SQLAttempt,
    SQLGenerationResult,
    ValidationResult,
)
from zaic_2026_datamate.sql_generation.pipeline import (
    SQLGenerationPipeline,
    resolve_embed_gpu_memory_utilization,
)
from zaic_2026_datamate.sql_generation.prompt_builder import (
    append_repair_turn,
    build_sql_generation_messages,
    build_sql_system_prompt,
    extract_tier2_sample_values,
    format_tier2_remaining_columns,
)
from zaic_2026_datamate.sql_generation.result_formatter import (
    ResultFormatter,
    normalize_contract_string,
)
from zaic_2026_datamate.sql_generation.self_consistency import (
    CandidateOutcome,
    SelfConsistencyAction,
    SelfConsistencyDecision,
    VoteCluster,
    answers_equivalent,
    compute_expected_pa,
    select_self_consistency_answer,
)
from zaic_2026_datamate.sql_generation.sql_generator import SQLGenerator
from zaic_2026_datamate.sql_generation.sql_validator import (
    FORBIDDEN_AST_NODES,
    SQLValidator,
    parse_typed_sql_output,
    strip_sql_fences_and_comments,
)
from zaic_2026_datamate.sql_generation.sqlite_executor import (
    SQLiteExecutor,
    check_execution_anomalies,
    normalize_date_string,
)

__all__ = [
    "ANSWER_SQL_TYPES",
    "FORBIDDEN_AST_NODES",
    "SCALAR_ANSWER_TYPES",
    "TYPED_SQL_STRUCTURE_GRAMMAR",
    "VALID_DATAMATE_TYPES",
    "VALID_MODEL_ANSWER_TYPES",
    "CandidateOutcome",
    "DataMateAnswerType",
    "ExecutionResult",
    "ModelAnswerType",
    "ParsedSQLOutput",
    "QuestionItem",
    "QuestionSubmission",
    "ResultFormatter",
    "SQLAttempt",
    "SQLGenerationPipeline",
    "SQLGenerationResult",
    "SQLGenerator",
    "SQLValidator",
    "SQLiteExecutor",
    "SelfConsistencyAction",
    "SelfConsistencyDecision",
    "ValidationResult",
    "VoteCluster",
    "answers_equivalent",
    "append_repair_turn",
    "build_sql_generation_messages",
    "build_sql_system_prompt",
    "build_typed_sql_grammar",
    "check_execution_anomalies",
    "compute_expected_pa",
    "extract_tier2_sample_values",
    "format_tier2_remaining_columns",
    "normalize_contract_string",
    "normalize_date_string",
    "parse_typed_sql_output",
    "resolve_embed_gpu_memory_utilization",
    "select_self_consistency_answer",
    "strip_sql_fences_and_comments",
]
