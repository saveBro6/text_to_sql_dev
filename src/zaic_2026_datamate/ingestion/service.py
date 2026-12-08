"""Orchestration service for business-level and split-level ingestion pipelines."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from zaic_2026_datamate.constants import DEFAULT_BASE_OUTPUT_DIR
from zaic_2026_datamate.ingestion.extractors import (
    discover_and_extract_business,
    extract_csv,
)
from zaic_2026_datamate.ingestion.sqlite_sink import write_tables_to_sqlite

_NUMERIC_SUFFIX_RE: re.Pattern[str] = re.compile(r"^(?:.+_)?(\d+)$")


def infer_split_name(path: Path) -> str | None:
    """Infer the dataset split name from a directory path (e.g. train)."""
    for part in reversed(path.parts):
        if part in ("train", "public_test", "private_test"):
            return part
    return None


def _find_parent_split_dir(split_dir: Path) -> Path | None:
    """Locate a sibling parent split directory containing ``data/`` for subset splits.

    Walks underscore-delimited prefixes of ``split_dir.name`` from longest to shortest
    without hardcoding dataset split names.
    """
    name = split_dir.name
    parent = split_dir.parent
    while "_" in name:
        name = name.rsplit("_", 1)[0]
        if not name:
            break
        candidate = (parent / name).resolve()
        if candidate.is_dir() and (candidate / "data").is_dir():
            return candidate
    return None


def resolve_split_paths(
    split_name_or_path: str | Path,
    base_dir: Path | str = "dataset",
    require_questions: bool = True,
) -> dict[str, Any]:
    """Resolve static competition dataset paths for a given split.

    Args:
        split_name_or_path: Split name ('train', 'public_test', 'private_test') or direct path.
        base_dir: Base directory containing splits (default: 'dataset').
        require_questions: Whether questions.jsonl is mandatory.

    Returns:
        Dict containing split_dir, data_dir, rulebook_path, calendar_path, and questions_path.
    """
    raw = Path(split_name_or_path)
    split_dir = raw.resolve() if raw.is_dir() else (Path(base_dir) / split_name_or_path).resolve()

    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"Could not locate dataset split directory for '{split_name_or_path}' at '{split_dir}'."
        )

    has_local_data = (split_dir / "data").is_dir()
    data_dir = split_dir / "data" if has_local_data else split_dir
    rulebook_path = split_dir / "rulebook.md"
    calendar_candidate = split_dir / "calendar.csv"
    questions_candidate = split_dir / "questions.jsonl"

    # For questions-only subset splits (no local data/ or business subdirectories),
    # inherit data/, rulebook.md, and calendar.csv from the matching parent split directory.
    if not has_local_data and not any(entry.is_dir() for entry in split_dir.iterdir()):
        parent_split = _find_parent_split_dir(split_dir)
        if parent_split is not None:
            data_dir = parent_split / "data"
            if not rulebook_path.is_file() and (parent_split / "rulebook.md").is_file():
                rulebook_path = parent_split / "rulebook.md"
            if not calendar_candidate.is_file() and (parent_split / "calendar.csv").is_file():
                calendar_candidate = parent_split / "calendar.csv"

    if require_questions and not questions_candidate.is_file():
        raise FileNotFoundError(f"Questions file not found: {questions_candidate}")

    return {
        "split_dir": split_dir,
        "data_dir": data_dir,
        "rulebook_path": rulebook_path,
        "calendar_path": calendar_candidate if calendar_candidate.is_file() else None,
        "questions_path": questions_candidate if questions_candidate.is_file() else None,
    }


def resolve_biz_dir(data_dir: Path, biz_id: str) -> Path | None:
    """Resolve a business directory by exact name or unambiguous numeric suffix.

    Matches exact direct child directory names first (e.g. 'biz_101', 'dev_001').
    When given a pure numeric identifier (e.g. '101' or '1'), scans actual
    subdirectories in data_dir without hardcoding any dataset-specific prefix and
    returns a match only when unambiguous.
    """
    cleaned = biz_id.strip()
    if not cleaned or not data_dir.is_dir():
        return None

    base = data_dir.resolve()
    exact = (base / cleaned).resolve()
    if exact.is_dir() and exact.parent == base:
        return exact

    if cleaned.isdigit():
        target_num = int(cleaned)
        matches: list[Path] = []
        for entry in sorted(base.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            match = _NUMERIC_SUFFIX_RE.match(entry.name)
            if match and int(match.group(1)) == target_num:
                matches.append(entry)
        if len(matches) == 1:
            return matches[0].resolve()

    return None


def ingest_business(
    business_dir: Path | str,
    output_dir: Path | str | None = None,
    create_views: bool = True,
    calendar_path: Path | str | None = None,
) -> Path:
    """Ingest all tabular data for a single business into an isolated SQLite database.

    Args:
        business_dir: Path to the business directory (e.g. dataset/train/data/biz_101).
        output_dir: Target output directory. Defaults to DEFAULT_BASE_OUTPUT_DIR/<split>.
        create_views: Whether to generate unified VIEWs for identical schemas.
        calendar_path: Optional path to calendar.csv. Auto-discovered from parent directory if omitted.

    Returns:
        Path to the created SQLite database file.
    """
    biz_path = Path(business_dir).resolve()
    if not biz_path.is_dir():
        raise NotADirectoryError(f"Provided path is not a directory: {biz_path}")

    business_id = biz_path.name
    base = Path(output_dir) if output_dir is not None else DEFAULT_BASE_OUTPUT_DIR
    split_name = infer_split_name(biz_path)

    if split_name and base.name != split_name and output_dir is None:
        target_dir = base / split_name
    else:
        target_dir = base

    output_path = target_dir / f"{business_id}.db"

    tables = discover_and_extract_business(biz_path)

    cal_file = (
        Path(calendar_path).resolve()
        if calendar_path
        else (biz_path.parent.parent / "calendar.csv")
    )
    if cal_file.is_file() and "calendar" not in tables:
        cal_tables = extract_csv(cal_file)
        for df in cal_tables.values():
            tables["calendar"] = df
            break

    write_tables_to_sqlite(tables, output_path, create_views=create_views)

    return output_path


def ingest_split(
    split_name_or_path: str | Path,
    base_dir: Path | str = "dataset",
    output_dir: Path | str | None = None,
    create_views: bool = True,
    calendar_path: Path | str | None = None,
    biz_id: str | None = None,
) -> dict[str, Path]:
    """Ingest all (or one selected) businesses within a dataset split into SQLite databases.

    Args:
        split_name_or_path: Name of split ('train') or direct path to split directory.
        base_dir: Base directory containing splits (default: 'dataset').
        output_dir: Target output directory. Defaults to DEFAULT_BASE_OUTPUT_DIR/<split>.
        create_views: Whether to generate unified VIEWs for identical schemas.
        calendar_path: Optional path to calendar.csv file. Auto-discovered if omitted.
        biz_id: Optional single business ID to ingest (e.g. 'biz_101', 'dev_001', or '101').

    Returns:
        Dictionary mapping business_id -> Path to created SQLite database.
    """
    paths = resolve_split_paths(
        split_name_or_path, base_dir=base_dir, require_questions=False
    )
    data_dir = paths["data_dir"]
    cal_path = (
        Path(calendar_path).resolve()
        if calendar_path
        else paths["calendar_path"]
    )

    base_out = Path(output_dir) if output_dir is not None else DEFAULT_BASE_OUTPUT_DIR
    target_output_dir = (
        base_out / paths["split_dir"].name if output_dir is None else base_out
    )

    if biz_id:
        single_dir = resolve_biz_dir(data_dir, biz_id)
        if single_dir is None or not single_dir.is_dir():
            raise FileNotFoundError(
                f"Business directory not found for '{biz_id}' in {data_dir}"
            )
        biz_folders = [single_dir]
    else:
        biz_folders = sorted(
            [p for p in data_dir.iterdir() if p.is_dir()],
            key=lambda p: p.name,
        )

    results: dict[str, Path] = {}
    total = len(biz_folders)

    for idx, biz_folder in enumerate(biz_folders, 1):
        biz_id = biz_folder.name
        t0 = time.perf_counter()
        db_path = ingest_business(
            biz_folder,
            output_dir=target_output_dir,
            create_views=create_views,
            calendar_path=cal_path,
        )
        elapsed = time.perf_counter() - t0
        results[biz_id] = db_path
        print(f"[{idx}/{total}] Ingested {biz_id} -> {db_path} ({elapsed:.2f}s)")

    return results
