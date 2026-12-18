"""Command-line interface for running the profiling and dual-indexing pipeline."""

from __future__ import annotations

import argparse
import sys

from zaic_2026_datamate.constants import (
    DEFAULT_EMBED_MODEL_PATH,
    DEFAULT_LOCAL_MODEL,
    DEFAULT_PROFILE_CACHE_DIR,
    DEFAULT_SUMMARY_MODEL,
)
from zaic_2026_datamate.profiling.profile_manager import profile_split


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for zaic-profile."""
    parser = argparse.ArgumentParser(
        description=(
            "Profile SQLite databases and build column semantic (FAISS) and "
            "value literal (HybridValueIndexer) indexes for a dataset split."
        )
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
        default=None,
        help="Optional single business ID to profile (e.g. 'biz_101', 'dev_001', or '101').",
    )
    parser.add_argument(
        "--output-dir",
        "--cache-dir",
        dest="output_dir",
        type=str,
        default=None,
        help=f"Base cache directory (default: {DEFAULT_PROFILE_CACHE_DIR}/<split>).",
    )
    parser.add_argument(
        "--db-dir",
        type=str,
        default=None,
        help="Optional directory of pre-ingested <biz_id>.db files to reuse without re-ingesting.",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help=f"Use local GPU profile with {DEFAULT_LOCAL_MODEL}.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            f"Custom LLM model path or HuggingFace repo ID "
            f"(default: {DEFAULT_SUMMARY_MODEL})."
        ),
    )
    parser.add_argument(
        "--linear-backend",
        type=str,
        default=None,
        help=(
            "Optional vLLM linear attention backend override for hybrid models "
            "(e.g., Qwen3.5 on older GPUs)."
        ),
    )
    parser.add_argument(
        "--vector-model-path",
        type=str,
        default=DEFAULT_EMBED_MODEL_PATH,
        help=f"Embedding model path or repo ID (default: {DEFAULT_EMBED_MODEL_PATH}).",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Ignore existing cache on disk and rebuild all profiling and index artifacts.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for zaic-profile."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        profile_split(
            split=args.split,
            biz_id=args.biz_id,
            output_dir=args.output_dir,
            db_dir=args.db_dir,
            local=args.local,
            model=args.model,
            linear_backend=args.linear_backend,
            vector_model_path=args.vector_model_path,
            force_rebuild=args.force_rebuild,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
