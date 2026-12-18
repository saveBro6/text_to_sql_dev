"""CLI entrypoint for zaic-sql-gen end-to-end SQL generation and submission."""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

from zaic_2026_datamate.constants import (
    DEFAULT_SEED,
    DEFAULT_SQL_ABSTAIN_THRESHOLD,
    DEFAULT_SQL_MAX_RETRIES,
    DEFAULT_SQL_NUM_CANDIDATES,
)
from zaic_2026_datamate.sql_generation.pipeline import SQLGenerationPipeline
from zaic_2026_datamate.sql_generation.self_consistency import compute_expected_pa


def build_parser() -> argparse.ArgumentParser:
    """Construct the minimal argument parser for zaic-sql-gen."""
    parser = argparse.ArgumentParser(
        prog="zaic-sql-gen",
        description=(
            "Run Task-Aligned Schema Linking and batched SQL generation "
            "with execution-guided self-correction to produce submission.jsonl."
        ),
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train_dev",
        help="Dataset split name (e.g. train_dev, public_test) or directory path.",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Optional path to a custom questions.jsonl file overriding the split's questions.jsonl.",
    )
    parser.add_argument(
        "--biz-id",
        type=str,
        default=None,
        help="Optional business ID filter (e.g. biz_101 or 101).",
    )
    parser.add_argument(
        "--question-id",
        type=str,
        default=None,
        help="Optional exact question ID filter.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of questions to process.",
    )
    parser.add_argument(
        "--cases",
        type=str,
        default="ce",
        help="Schema linking context variants to run (default: ce).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_SQL_MAX_RETRIES,
        help=f"Maximum SQL self-correction waves (default: {DEFAULT_SQL_MAX_RETRIES}).",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Use local GPU model and embedder VRAM defaults (0.20 embed util).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional LLM model identifier or local path override.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="Optional GPU memory utilization fraction override for the LLM.",
    )
    parser.add_argument(
        "--quantize",
        type=str,
        default=None,
        help="Optional vLLM quantization scheme override (e.g. fp8, awq).",
    )
    parser.add_argument(
        "--linear-backend",
        type=str,
        default=None,
        help="Optional vLLM linear layer GEMM backend override (e.g. marlin).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional profiling cache base directory override.",
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=None,
        help="Output directory for submission.jsonl and logs/ (default: /result).",
    )
    parser.add_argument(
        "--structured-grammar",
        dest="use_structured_grammar",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable static structural EBNF grammar (TYPE + sql fence) for SQL generation (default: enabled).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic seed for LLM decoding (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=DEFAULT_SQL_NUM_CANDIDATES,
        help=(
            "Number of self-consistency SQL candidates per question using distinct "
            f"seeds starting from --seed (default: {DEFAULT_SQL_NUM_CANDIDATES}; "
            "set 1 to disable self-consistency)."
        ),
    )
    parser.add_argument(
        "--abstain-threshold",
        type=float,
        default=DEFAULT_SQL_ABSTAIN_THRESHOLD,
        help=(
            "Optimal abstain confidence threshold tau: answer iff p_i > tau "
            f"(default: {DEFAULT_SQL_ABSTAIN_THRESHOLD})."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute zaic-sql-gen CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    pipeline = SQLGenerationPipeline.from_split(
        split=args.split,
        questions_path=args.questions,
        cache_dir=args.cache_dir,
        result_dir=args.result_dir,
        cases=args.cases,
        max_retries=args.max_retries,
        local=args.local,
        model=args.model,
        gpu_memory_utilization=args.gpu_memory_utilization,
        quantize=args.quantize,
        linear_backend=args.linear_backend,
        use_structured_grammar=args.use_structured_grammar,
        seed=args.seed,
        num_candidates=args.num_candidates,
        abstain_threshold=args.abstain_threshold,
    )

    submissions = pipeline.run(
        biz_id=args.biz_id,
        question_id=args.question_id,
        limit=args.limit,
    )
    elapsed = time.perf_counter() - t0
    type_counts = Counter(sub.type for sub in submissions)
    sc_decisions = [
        sub.sql_generation.self_consistency
        for sub in submissions
        if sub.sql_generation is not None
        and sub.sql_generation.self_consistency is not None
    ]
    epa_suffix = (
        f", E[PA]={compute_expected_pa(sc_decisions):.4f}"
        if sc_decisions
        else ""
    )

    print(
        f"Completed {len(submissions)} question(s) in {elapsed:.2f}s "
        f"(types={dict(sorted(type_counts.items()))}{epa_suffix}).",
        file=sys.stderr,
    )
    print(f"Submission: {pipeline.output_path}", file=sys.stderr)
    print(f"Logs dir:   {pipeline.logs_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
