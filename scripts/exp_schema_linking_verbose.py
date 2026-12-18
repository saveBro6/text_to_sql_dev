"""Experiment script to run Task-Aligned Schema Linking with full verbose traces."""

from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

from zaic_2026_datamate.constants import (
    DEFAULT_EMBED_MODEL_PATH,
    DEFAULT_LINKING_MAX_RETRIES,
    DEFAULT_LOCAL_MODEL,
    DEFAULT_PROD_MODEL,
    DEFAULT_PROFILE_CACHE_DIR,
    DEFAULT_SEED,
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
from zaic_2026_datamate.schema_linking.cli import (
    _matches_biz_id,
    _read_text_file,
    _resolve_cache_dir,
)
from zaic_2026_datamate.schema_linking.context_builder import (
    SchemaContextBuilder,
    extract_readme_business_notes,
)
from zaic_2026_datamate.schema_linking.task_aligned_linker import (
    TaskAlignedSchemaLinker,
)

DEFAULT_BIZ_ID: str = "119"
DEFAULT_QUESTION: str = (
    "Giá nhập bình quân một hộp Salonpas cao dán hộp 24 gói x 10 miếng "
    "trong tháng 3 năm 2025 là bao nhiêu?"
)
DEFAULT_CASES: str = "ce"


def _normalize_nfc(text: str) -> str:
    """Return NFC-normalized stripped text for reliable Vietnamese comparison."""
    return unicodedata.normalize("NFC", text).strip()


def _extract_prompt_roles(messages: list[dict[str, str]]) -> tuple[str, str]:
    """Extract concatenated system and user prompt strings from a chat message list."""
    system_parts: list[str] = []
    user_parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "")
        content = str(msg.get("content", ""))
        if role == "system":
            system_parts.append(content)
        elif role == "user":
            user_parts.append(content)
    return "\n\n".join(system_parts), "\n\n".join(user_parts)


class VerboseLLMEngineWrapper:
    """Thin proxy around an LLM engine that records every batched generation wave."""

    def __init__(self, engine: Any) -> None:
        self._engine = engine
        self.waves: list[dict[str, Any]] = []

    @property
    def model(self) -> str:
        """Return underlying model identifier."""
        return str(getattr(self._engine, "model", "unknown"))

    def generate(
        self,
        messages_batch: list[list[dict[str, str]]],
        **kwargs: Any,
    ) -> Any:
        """Forward batch generation to the underlying engine and capture full trace."""
        wave_index = len(self.waves)
        t0 = time.perf_counter()
        outputs = self._engine.generate(messages_batch, **kwargs)
        elapsed = time.perf_counter() - t0

        if isinstance(outputs, str):
            raw_list = [outputs]
        else:
            raw_list = [str(item) for item in outputs]

        calls: list[dict[str, Any]] = []
        for idx, messages in enumerate(messages_batch):
            sys_prompt, usr_prompt = _extract_prompt_roles(messages)
            raw_out = raw_list[idx] if idx < len(raw_list) else ""
            calls.append({
                "item_index": idx,
                "system_prompt": sys_prompt,
                "user_prompt": usr_prompt,
                "raw_output": raw_out,
            })

        safe_kwargs: dict[str, Any] = {}
        for key, val in kwargs.items():
            try:
                json.dumps(val)
                safe_kwargs[key] = val
            except TypeError:
                safe_kwargs[key] = str(val)

        self.waves.append({
            "wave_index": wave_index,
            "elapsed_seconds": round(elapsed, 3),
            "kwargs": safe_kwargs,
            "batch_size": len(messages_batch),
            "calls": calls,
        })
        return outputs

    def __getattr__(self, name: str) -> Any:
        return getattr(self._engine, name)


def _lookup_question_record(
    questions_path: Path | None,
    biz_id: str,
    biz_name: str,
    question_text: str,
    question_id: str | None,
    as_of_date: str | None,
) -> dict[str, Any]:
    """Resolve question metadata from questions.jsonl when available, else synthesize one."""
    target_q_norm = _normalize_nfc(question_text)
    matched: dict[str, Any] | None = None

    if questions_path is not None and questions_path.is_file():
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
                if not (_matches_biz_id(biz_id, q_biz) or _matches_biz_id(biz_name, q_biz)):
                    continue
                if question_id is not None:
                    if str(item.get("id", "")) == question_id:
                        matched = item
                        break
                elif _normalize_nfc(str(item.get("question", ""))) == target_q_norm:
                    matched = item
                    break

    if matched is not None:
        record = dict(matched)
        if as_of_date is not None:
            record["as_of_date"] = as_of_date
        return record

    return {
        "id": question_id,
        "business_id": biz_name,
        "question": _normalize_nfc(question_text),
        "as_of_date": as_of_date,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the verbose schema-linking experiment."""
    parser = argparse.ArgumentParser(
        description=(
            "Run Task-Aligned Schema Linking for selected cases (default: c and e) "
            "and emit full verbose traces to stdout and JSON."
        )
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split name ('train', 'public_test', 'private_test') or path.",
    )
    parser.add_argument(
        "--biz-id",
        "--biz_id",
        dest="biz_id",
        type=str,
        default=DEFAULT_BIZ_ID,
        help=f"Business identifier (default: '{DEFAULT_BIZ_ID}').",
    )
    parser.add_argument(
        "--question",
        type=str,
        default=DEFAULT_QUESTION,
        help="Natural-language question to link.",
    )
    parser.add_argument(
        "--question-id",
        "--question_id",
        dest="question_id",
        type=str,
        default=None,
        help="Optional question ID in questions.jsonl (overrides --question text lookup).",
    )
    parser.add_argument(
        "--as-of-date",
        dest="as_of_date",
        type=str,
        default=None,
        help="Optional override for as_of_date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--cases",
        "--case",
        dest="cases",
        type=str,
        default=DEFAULT_CASES,
        help=f"Context variant cases to run (default: '{DEFAULT_CASES}').",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_LINKING_MAX_RETRIES,
        help=f"Maximum retry waves on literal mismatch (default: {DEFAULT_LINKING_MAX_RETRIES}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic seed for LLM decoding (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help=f"Use local GPU profile ({DEFAULT_LOCAL_MODEL}) instead of {DEFAULT_PROD_MODEL}.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional explicit model identifier override for create_engine.",
    )
    parser.add_argument(
        "--no-small-db-fast-path",
        action="store_true",
        help="Disable collapsing (c, e) into a single case_e variant for small databases.",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help=(
            "Profiling cache directory "
            f"(default: {DEFAULT_PROFILE_CACHE_DIR}/<split>/cache_<biz_id>)."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON path (default: logs/<biz_name>_schema_linking_verbose.json).",
    )
    parser.add_argument(
        "--print-prompts",
        action="store_true",
        help="Print full system and user prompts for each wave to stdout.",
    )
    return parser


def _print_verbose_report(payload: dict[str, Any], *, print_prompts: bool) -> None:
    """Print a clean, readable verbose summary of the schema-linking run."""
    meta = payload["meta"]
    inp = payload["input"]
    waves = payload["llm_waves"]
    out = payload["output"]
    link = out["linking_result"]

    print("[META]")
    print(f"  business_id       : {meta['business_id']}")
    print(f"  model             : {meta['model']}")
    print(f"  cases             : {meta['cases']}")
    print(f"  max_retries       : {meta['max_retries']}")
    print(f"  seed              : {meta['seed']}")
    print(f"  cache_dir         : {meta['cache_dir']} (from_cache={meta['from_cache']})")
    print(f"  small_db_fast_path: {link['small_db_fast_path']}")
    print(f"  elapsed_seconds   : {meta['elapsed_seconds']}s")
    print(f"  llm_calls         : {link['llm_calls']} (total_retries={link['total_retries']})")

    q_rec = inp["question_record"]
    print("\n[INPUT]")
    print(f"  question_id       : {q_rec.get('id')}")
    print(f"  as_of_date        : {q_rec.get('as_of_date')}")
    print(f"  question          : {q_rec.get('question')}")
    print(f"  total_columns     : {inp['total_profiled_columns']}")
    focused = inp["focused_context"]
    print(f"  focused_cols ({len(focused['focused_cols'])}): {focused['focused_cols']}")
    print(f"  grounded_literals ({len(focused['grounded_literals'])}):")
    for item in focused["grounded_literals"]:
        print(f"    - {item}")

    print("\n[VARIANTS OVERVIEW]")
    for v_info in inp["variants_overview"]:
        print(
            f"  - {v_info['case_name']} | profile={v_info['profile_type']} | "
            f"cols={v_info['schema_cols_count']} | "
            f"schema_in_sys={v_info['schema_in_system']} | "
            f"rulebook_in_sys={v_info['rulebook_in_system']} | "
            f"sys_chars={v_info['system_prompt_chars']} | "
            f"usr_chars={v_info['user_prompt_chars']}"
        )
        print(f"    description: {v_info['description']}")

    print("\n[LLM WAVES]")
    for wave in waves:
        print(
            f"  Wave {wave['wave_index']}: batch_size={wave['batch_size']}, "
            f"elapsed={wave['elapsed_seconds']}s"
        )
        for call in wave["calls"]:
            sys_p = call["system_prompt"]
            usr_p = call["user_prompt"]
            print(
                f"    Call[{call['item_index']}]: "
                f"sys_chars={len(sys_p)}, usr_chars={len(usr_p)}"
            )
            if print_prompts:
                print("    --- system_prompt ---")
                print(sys_p)
                print("    --- user_prompt ---")
                print(usr_p)
            print(f"    raw_output: {call['raw_output']}")

    print("\n[VARIANT TRACES]")
    for trace in link["variant_traces"]:
        print(f"  Case: {trace['case_name']} ({trace['profile_type']})")
        print(f"    description : {trace.get('description', '')}")
        print(f"    retry_count : {trace['retry_count']}")
        print(f"    initial_sql : {trace['initial_sql']}")
        print(f"    final_sql   : {trace['final_sql']}")
        print(f"    fields ({len(trace['fields'])}): {trace['fields']}")
        print(f"    literals    : {trace['literals']}")
        print(f"    mismatches  : {trace['mismatches']}")

    print("\n[FINAL LINKED OUTPUT]")
    print(f"  final_linked_schema ({len(link['final_linked_schema'])}):")
    for col in link["final_linked_schema"]:
        print(f"    - {col}")
    print(f"  preserved_keys ({len(link['preserved_keys'])}): {link['preserved_keys']}")
    print(f"  grounded_literals ({len(link['grounded_literals'])}):")
    for item in link["grounded_literals"]:
        print(f"    - {item}")
    print("\n[DDL FOR SQL GENERATION]")
    print(out["ddl_for_sql_generation"])


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for running verbose schema-linking experiments."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        split_paths = resolve_split_paths(args.split, require_questions=False)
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

    question_record = _lookup_question_record(
        questions_path=questions_path,
        biz_id=args.biz_id,
        biz_name=biz_dir.name,
        question_text=args.question,
        question_id=args.question_id,
        as_of_date=args.as_of_date,
    )

    business_readme = load_business_readme(biz_dir)
    filtered_readme_notes = extract_readme_business_notes(business_readme)
    rulebook_text = _read_text_file(rulebook_path)

    cache_dir = _resolve_cache_dir(args.cache_dir, split_dir, biz_dir.name)
    probe = ProfilingOrchestrator(
        business_dir=biz_dir,
        llm_engine=None,
        rulebook_path=rulebook_path,
        vector_model_path=DEFAULT_EMBED_MODEL_PATH,
        cache_dir=cache_dir,
        calendar_path=calendar_path,
    )
    from_cache = probe.has_valid_cache()
    if not from_cache:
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
        raw_engine = create_engine(
            mode="sql_gen",
            local=args.local,
            model=args.model,
        )
        wrapped_engine = VerboseLLMEngineWrapper(raw_engine)

        context_builder = SchemaContextBuilder(
            enable_small_db_fast_path=not args.no_small_db_fast_path,
        )
        all_cols = context_builder.get_all_tables_and_columns(
            profiling_res["metadata"],
            raw_profile=profiling_res.get("raw_profile"),
        )
        focused_ctx = context_builder.retrieve_focused_context(
            question=str(question_record["question"]),
            value_indexer=profiling_res.get("value_indexer"),
            vector_indexer=profiling_res.get("vector_indexer"),
            processed_metadata=profiling_res["metadata"],
            raw_profile=profiling_res.get("raw_profile"),
        )
        preview_variants = context_builder.build_variants(
            question=str(question_record["question"]),
            processed_metadata=profiling_res["metadata"],
            value_indexer=profiling_res.get("value_indexer"),
            vector_indexer=profiling_res.get("vector_indexer"),
            raw_profile=profiling_res.get("raw_profile"),
            as_of_date=question_record.get("as_of_date"),
            business_readme=business_readme,
            rulebook_text=rulebook_text,
            cases=args.cases,
        )

        linker = TaskAlignedSchemaLinker(
            llm_engine=wrapped_engine,
            context_builder=context_builder,
            max_retries=args.max_retries,
            seed=args.seed,
        )

        t0 = time.perf_counter()
        results = linker.link_batch(
            [question_record],
            profiling_result=profiling_res,
            business_readme=business_readme,
            rulebook_text=rulebook_text,
            cases=args.cases,
            max_retries=args.max_retries,
            cache_dir=None,
        )
        elapsed = time.perf_counter() - t0

        res = results[0]
        ddl_for_sql_gen = res.format_for_sql_generation(
            profiling_res["metadata"],
            raw_profile=profiling_res.get("raw_profile"),
        )

    variants_overview: list[dict[str, Any]] = []
    for variant in preview_variants:
        sys_p, usr_p = _extract_prompt_roles(variant.messages)
        variants_overview.append({
            "case_name": variant.case_name,
            "description": variant.description,
            "profile_type": variant.profile_type,
            "schema_cols_count": len(variant.schema_cols),
            "schema_cols": sorted(variant.schema_cols),
            "schema_in_system": bool(variant.extra_metadata.get("schema_in_system", False)),
            "rulebook_in_system": bool(variant.extra_metadata.get("rulebook_in_system", False)),
            "small_db_fast_path": bool(variant.extra_metadata.get("small_db_fast_path", False)),
            "grounded_literals_count": len(variant.grounded_literals),
            "system_prompt_chars": len(sys_p),
            "user_prompt_chars": len(usr_p),
        })

    payload: dict[str, Any] = {
        "meta": {
            "business_id": biz_dir.name,
            "model": wrapped_engine.model,
            "cases": args.cases,
            "max_retries": args.max_retries,
            "seed": args.seed,
            "cache_dir": str(cache_dir),
            "from_cache": from_cache,
            "elapsed_seconds": round(elapsed, 3),
        },
        "input": {
            "question_record": question_record,
            "filtered_readme_notes": filtered_readme_notes,
            "total_profiled_columns": len(all_cols),
            "focused_context": {
                "focused_cols": sorted(focused_ctx.focused_cols),
                "grounded_literals": focused_ctx.grounded_literals,
                "vector_hits": focused_ctx.vector_hits,
            },
            "variants_overview": variants_overview,
        },
        "llm_waves": wrapped_engine.waves,
        "output": {
            "linking_result": res.to_dict(
                question=str(question_record.get("question", "")),
                question_id=(
                    str(question_record["id"])
                    if question_record.get("id") is not None
                    else None
                ),
                as_of_date=(
                    str(question_record["as_of_date"])
                    if question_record.get("as_of_date") is not None
                    else None
                ),
            ),
            "ddl_for_sql_generation": ddl_for_sql_gen,
        },
    }

    output_path = (
        Path(args.output)
        if args.output
        else Path("logs") / f"{biz_dir.name}_schema_linking_verbose.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    _print_verbose_report(payload, print_prompts=args.print_prompts)
    print(f"\nSaved full verbose JSON trace to: {output_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
