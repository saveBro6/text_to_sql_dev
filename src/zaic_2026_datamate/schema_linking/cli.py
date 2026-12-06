"""Command-line interface for running Task-Aligned Schema Linking on business questions."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

from zaic_2026_datamate.constants import (
    DEFAULT_EMBED_MODEL_PATH,
    DEFAULT_LINKING_MAX_RETRIES,
    DEFAULT_LINKING_SEED,
    DEFAULT_LOCAL_MODEL,
    DEFAULT_PROD_MODEL,
    DEFAULT_PROFILE_CACHE_DIR,
)
from zaic_2026_datamate.ingestion import resolve_split_paths
from zaic_2026_datamate.profiling.profile_manager import (
    ProfilingOrchestrator,
    profile_split,
    resolve_biz_dir,
)
from zaic_2026_datamate.profiling.profile_summarizer import (
    create_engine,
    load_business_readme,
)
from zaic_2026_datamate.schema_linking.context_builder import SchemaContextBuilder
from zaic_2026_datamate.schema_linking.task_aligned_linker import (
    TaskAlignedSchemaLinker,
)


def _matches_biz_id(target_id: str, candidate_id: str) -> bool:
    """Check whether two business identifiers refer to the same business."""
    if target_id == candidate_id:
        return True
    t_norm = re.sub(r"^[a-z]+_", "", target_id.strip().lower()).lstrip("0") or "0"
    c_norm = re.sub(r"^[a-z]+_", "", candidate_id.strip().lower()).lstrip("0") or "0"
    return t_norm == c_norm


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


def _resolve_cache_dir(
    cache_dir_arg: str | None,
    split_dir: Path,
    biz_name: str,
) -> Path:
    """Resolve the business profiling cache directory, reusing existing caches cleanly."""
    if cache_dir_arg:
        base = Path(cache_dir_arg).resolve()
        if (base / "metadata_profile.json").is_file() or (
            base / "cache_manifest.json"
        ).is_file():
            return base
        direct_biz = base / f"cache_{biz_name}"
        if direct_biz.is_dir():
            return direct_biz
        split_biz = base / split_dir.name / f"cache_{biz_name}"
        if split_biz.is_dir():
            return split_biz
        return direct_biz

    split_default = (
        DEFAULT_PROFILE_CACHE_DIR / split_dir.name / f"cache_{biz_name}"
    ).resolve()
    if split_default.is_dir():
        return split_default
    flat_default = (DEFAULT_PROFILE_CACHE_DIR / f"cache_{biz_name}").resolve()
    if flat_default.is_dir():
        return flat_default
    return split_default


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for zaic-schema-link."""
    parser = argparse.ArgumentParser(
        description="Run Task-Aligned Schema Linking on natural-language business questions."
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split name ('train', 'public_test', 'private_test') or direct path.",
    )
    parser.add_argument(
        "--biz-id",
        "--biz_id",
        dest="biz_id",
        type=str,
        required=True,
        help="Business identifier to link (e.g. 'biz_101', 'dev_001', or '101').",
    )
    parser.add_argument(
        "--question-id",
        "--question_id",
        dest="question_id",
        type=str,
        default=None,
        help="Optional specific question ID from questions.jsonl to link.",
    )
    parser.add_argument(
        "--num-questions",
        "--num_questions",
        dest="num_questions",
        type=int,
        default=1,
        help="Number of questions to sample and batch-link (default: 1).",
    )
    parser.add_argument(
        "--cases",
        "--case",
        dest="cases",
        type=str,
        default="ce",
        help="Context variant cases to run (e.g. 'ce', 'abcde', 'c,e'). Default: 'ce'.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_LINKING_MAX_RETRIES,
        help=f"Maximum retry waves on literal mismatch (default: {DEFAULT_LINKING_MAX_RETRIES}).",
    )
    parser.add_argument(
        "--no-small-db-fast-path",
        action="store_true",
        help="Disable collapsing (c, e) into a single case_e variant for small databases.",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help=f"Use local GPU profile with {DEFAULT_LOCAL_MODEL} instead of {DEFAULT_PROD_MODEL}.",
    )
    parser.add_argument(
        "--cache-dir",
        "--output-dir",
        dest="cache_dir",
        type=str,
        default=None,
        help=(
            f"Profiling cache / output directory "
            f"(default: {DEFAULT_PROFILE_CACHE_DIR}/<split>/cache_<biz_id>)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_LINKING_SEED,
        help=f"Deterministic seed for LLM decoding and question sampling (default: {DEFAULT_LINKING_SEED}).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for zaic-schema-link."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.num_questions < 1:
        print("Error: --num-questions must be >= 1.", file=sys.stderr)
        sys.exit(1)

    try:
        split_paths = resolve_split_paths(args.split, require_questions=True)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    split_dir: Path = split_paths["split_dir"]
    data_dir: Path = split_paths["data_dir"]
    rulebook_path: Path = split_paths["rulebook_path"]
    calendar_path: Path | None = split_paths["calendar_path"]
    questions_path: Path | None = split_paths["questions_path"]

    biz_dir = resolve_biz_dir(data_dir, args.biz_id)
    if biz_dir is None or not biz_dir.is_dir():
        print(
            f"Error: Business directory not found for '{args.biz_id}' in {data_dir}.",
            file=sys.stderr,
        )
        sys.exit(1)

    if questions_path is None or not questions_path.is_file():
        print(
            f"Error: questions.jsonl not found in split '{args.split}'.",
            file=sys.stderr,
        )
        sys.exit(1)

    matching_questions: list[dict[str, Any]] = []
    with open(questions_path, encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                item = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            q_biz = str(item.get("business_id", ""))
            if _matches_biz_id(args.biz_id, q_biz) or _matches_biz_id(biz_dir.name, q_biz):
                matching_questions.append(item)

    if not matching_questions:
        print(
            f"Error: No questions found for business '{args.biz_id}' ({biz_dir.name}) in {questions_path}.",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.question_id:
        selected_questions = [
            q for q in matching_questions if str(q.get("id", "")) == args.question_id
        ]
        if not selected_questions:
            print(
                f"Error: Question ID '{args.question_id}' not found for business '{biz_dir.name}'.",
                file=sys.stderr,
            )
            sys.exit(1)
    else:
        rng = random.Random(args.seed)
        k = min(args.num_questions, len(matching_questions))
        selected_questions = rng.sample(matching_questions, k)

    business_readme = load_business_readme(biz_dir)
    rulebook_text = _read_text_file(rulebook_path)

    cache_dir = _resolve_cache_dir(args.cache_dir, split_dir, biz_dir.name)
    print(
        f"Linking {len(selected_questions)} question(s) for {biz_dir.name} "
        f"(cache={cache_dir}, cases={args.cases})",
        file=sys.stderr,
    )

    # Ensure profiling cache exists via GPU-isolated profiling before loading sql_gen LLM
    probe = ProfilingOrchestrator(
        business_dir=biz_dir,
        llm_engine=None,
        rulebook_path=rulebook_path,
        vector_model_path=DEFAULT_EMBED_MODEL_PATH,
        cache_dir=cache_dir,
        calendar_path=calendar_path,
    )
    if not probe.has_valid_cache():
        profile_base = (
            cache_dir.parent
            if cache_dir.name == f"cache_{biz_dir.name}"
            else cache_dir
        )
        profile_split(
            split_name_or_path=args.split,
            biz_id=biz_dir.name,
            output_dir=profile_base,
            local=args.local,
            vector_model_path=DEFAULT_EMBED_MODEL_PATH,
        )

    with ProfilingOrchestrator(
        business_dir=biz_dir,
        llm_engine=None,
        rulebook_path=rulebook_path,
        vector_model_path=DEFAULT_EMBED_MODEL_PATH,
        cache_dir=cache_dir,
        calendar_path=calendar_path,
    ) as orchestrator:
        profiling_res = orchestrator.run_pipeline()
        llm_engine = create_engine(mode="sql_gen", local=args.local)

        context_builder = SchemaContextBuilder(
            enable_small_db_fast_path=not args.no_small_db_fast_path,
        )
        linker = TaskAlignedSchemaLinker(
            llm_engine=llm_engine,
            context_builder=context_builder,
            max_retries=args.max_retries,
            seed=args.seed,
        )

        t0 = time.perf_counter()
        results = linker.link_batch(
            selected_questions,
            profiling_result=profiling_res,
            business_readme=business_readme,
            rulebook_text=rulebook_text,
            cases=args.cases,
            max_retries=args.max_retries,
            cache_dir=orchestrator.cache_dir,
        )
        elapsed = time.perf_counter() - t0

    total_llm_calls = sum(r.llm_calls for r in results)
    serialized = [
        res.to_dict(
            question=str(q.get("question", "")),
            question_id=str(q.get("id")) if q.get("id") is not None else None,
            as_of_date=str(q.get("as_of_date")) if q.get("as_of_date") is not None else None,
        )
        for q, res in zip(selected_questions, results)
    ]

    if len(serialized) == 1:
        payload: dict[str, Any] = dict(serialized[0])
        payload["business_id"] = biz_dir.name
        payload["elapsed_seconds"] = round(elapsed, 3)
        payload["total_llm_calls"] = total_llm_calls
    else:
        payload = {
            "business_id": biz_dir.name,
            "num_questions": len(serialized),
            "elapsed_seconds": round(elapsed, 3),
            "total_llm_calls": total_llm_calls,
            "results": serialized,
        }

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
