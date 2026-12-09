"""CLI entrypoint for zaic-sql-gen end-to-end SQL generation and submission."""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

from zaic_2026_datamate.constants import DEFAULT_SQL_MAX_RETRIES
from zaic_2026_datamate.sql_generation.pipeline import SQLGenerationPipeline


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
        help="Enable runtime EBNF structured-output grammars for linking and SQL generation (default: enabled).",
    )
    parser.add_argument(
        "--constrain-identifiers",
        dest="constrain_schema_identifiers",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Constrain double-quoted SQL identifiers to runtime DDL schema in SQL generation (default: enabled).",
    )
    parser.add_argument(
        "--allow-quoted-alias",
        dest="allow_quoted_alias",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow double-quoted aliases after AS in EBNF grammar (default: disabled).",
    )
    parser.add_argument(
        "--enable-json-column-channel",
        dest="enable_json_column_channel",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable secondary JSON-schema enum column selection channel in schema linking (default: disabled).",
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
        use_structured_grammar=args.use_structured_grammar,
        constrain_schema_identifiers=args.constrain_schema_identifiers,
        allow_quoted_alias=args.allow_quoted_alias,
        enable_json_column_channel=args.enable_json_column_channel,
    )

    submissions = pipeline.run(
        biz_id=args.biz_id,
        question_id=args.question_id,
        limit=args.limit,
    )
    elapsed = time.perf_counter() - t0
    type_counts = Counter(sub.type for sub in submissions)

    print(
        f"Completed {len(submissions)} question(s) in {elapsed:.2f}s "
        f"(types={dict(sorted(type_counts.items()))}).",
        file=sys.stderr,
    )
    print(f"Submission: {pipeline.output_path}", file=sys.stderr)
    print(f"Logs dir:   {pipeline.logs_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
