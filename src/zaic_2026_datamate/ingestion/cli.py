"""Command-line interface for running the ingestion pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from zaic_2026_datamate.ingestion.service import (
    DEFAULT_BASE_OUTPUT_DIR,
    ingest_split,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for zaic-ingest."""
    parser = argparse.ArgumentParser(
        description="Ingest multi-format tabular data into SQLite databases."
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split name ('train', 'train_dev', 'public_test') or direct path (default: 'train').",
    )
    parser.add_argument(
        "--biz-id",
        "--biz_id",
        dest="biz_id",
        type=str,
        default=None,
        help="Optional single business ID to ingest (e.g. 'biz_101', 'dev_001', or '101').",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=f"Target output directory (default: {DEFAULT_BASE_OUTPUT_DIR}/<split>).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for zaic-ingest."""
    parser = build_parser()
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir) if args.output_dir else None
    target_desc = (
        f"{args.split} (biz_id={args.biz_id})" if args.biz_id else args.split
    )

    try:
        print(f"Ingesting dataset split: {target_desc} ...")
        results = ingest_split(
            args.split,
            output_dir=out_dir,
            biz_id=args.biz_id,
        )
        print(
            f"Successfully ingested {len(results)} business(es) for split '{args.split}'."
        )
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
