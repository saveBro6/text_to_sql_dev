"""Deterministic stratified group split for dataset/train.

Splits dataset/train into dataset/train_sub (~80%) and dataset/train_dev (~20%)
strictly grouped by business_id (zero data leakage), prioritizing:
1. Full and balanced question type distribution in train_dev (Min MaxDev, then Min MAE).
2. 100% multi-file databases (n_files > 1, excluding README.md) in train_dev.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl

INPUT_DIR = Path("dataset/train")
TRAIN_SUB_DIR = Path("dataset/train_sub")
TRAIN_DEV_DIR = Path("dataset/train_dev")
DEV_RATIO = 0.20
RATIO_TOLERANCE = 0.02


@dataclass(frozen=True)
class BusinessStats:
    """Aggregated statistics for a single business_id."""

    business_id: str
    n_files: int
    total_questions: int
    type_counts: tuple[int, ...]


@dataclass(frozen=True)
class SplitResult:
    """Optimal split selection and balance metrics."""

    dev_businesses: tuple[str, ...]
    sub_businesses: tuple[str, ...]
    dev_questions: int
    total_questions: int
    types: tuple[str, ...]
    dev_type_counts: tuple[int, ...]
    total_type_counts: tuple[int, ...]
    max_dev: float
    mae: float


def count_data_files(data_dir: Path, business_id: str) -> int:
    """Count data files for a business_id, excluding README.md and directories."""
    biz_dir = data_dir / business_id
    if not biz_dir.is_dir():
        raise FileNotFoundError(f"Missing business data directory: {biz_dir}")
    return sum(
        1 for entry in biz_dir.iterdir() if entry.is_file() and entry.name != "README.md"
    )


def load_dataset_stats(
    input_dir: Path,
) -> tuple[pl.DataFrame, list[BusinessStats], tuple[str, ...], tuple[int, ...]]:
    """Load questions/answers with Polars, validate ID integrity, and compute stats."""
    questions_path = input_dir / "questions.jsonl"
    answers_path = input_dir / "answers.jsonl"
    data_dir = input_dir / "data"

    questions_df = pl.scan_ndjson(questions_path).select(["id", "business_id"]).collect()
    answers_df = pl.scan_ndjson(answers_path).select(["id", "type"]).collect()

    if questions_df["id"].n_unique() != len(questions_df):
        raise ValueError("Duplicate question IDs found in questions.jsonl")
    if answers_df["id"].n_unique() != len(answers_df):
        raise ValueError("Duplicate answer IDs found in answers.jsonl")

    joined_df = questions_df.join(answers_df, on="id", how="inner")
    if len(joined_df) != len(questions_df) or len(joined_df) != len(answers_df):
        raise ValueError(
            "ID mismatch between questions.jsonl and answers.jsonl: "
            f"questions={len(questions_df)}, answers={len(answers_df)}, matched={len(joined_df)}"
        )

    type_totals_df = (
        joined_df.group_by("type")
        .agg(pl.len().alias("count"))
        .sort(["count", "type"], descending=[True, False])
    )
    types = tuple(type_totals_df["type"].to_list())
    total_type_counts = tuple(int(c) for c in type_totals_df["count"].to_list())

    biz_type_df = (
        joined_df.group_by(["business_id", "type"])
        .agg(pl.len().alias("count"))
        .pivot(on="type", index="business_id", values="count")
        .fill_null(0)
        .sort("business_id")
    )

    stats: list[BusinessStats] = []
    for row in biz_type_df.iter_rows(named=True):
        business_id = str(row["business_id"])
        counts = tuple(int(row.get(t, 0)) for t in types)
        n_files = count_data_files(data_dir, business_id)
        stats.append(
            BusinessStats(
                business_id=business_id,
                n_files=n_files,
                total_questions=sum(counts),
                type_counts=counts,
            )
        )

    return joined_df, stats, types, total_type_counts


def valid_subset_sizes(
    candidate_totals: list[int], min_questions: int, max_questions: int
) -> list[int]:
    """Compute subset sizes k whose question totals can fall within [min_questions, max_questions]."""
    sorted_asc = sorted(candidate_totals)
    sorted_desc = sorted_asc[::-1]
    sizes: list[int] = []
    for k in range(1, len(candidate_totals)):
        if sum(sorted_asc[:k]) <= max_questions and sum(sorted_desc[:k]) >= min_questions:
            sizes.append(k)
    return sizes


def find_optimal_split(
    stats: list[BusinessStats],
    types: tuple[str, ...],
    total_type_counts: tuple[int, ...],
    dev_ratio: float,
    ratio_tolerance: float,
) -> SplitResult:
    """Find the globally optimal multi-file dev subset minimizing MaxDev, then MAE."""
    total_questions = sum(s.total_questions for s in stats)
    min_q = int(total_questions * (dev_ratio - ratio_tolerance))
    max_q = int(total_questions * (dev_ratio + ratio_tolerance))
    n_types = len(types)

    multi_file_stats = [s for s in stats if s.n_files > 1]
    if not multi_file_stats:
        raise ValueError("No multi-file business_id candidates available for train_dev")

    candidate_sizes = valid_subset_sizes(
        [s.total_questions for s in multi_file_stats], min_q, max_q
    )

    best_key: tuple[float, float, float, tuple[str, ...]] | None = None
    best_selection: tuple[tuple[BusinessStats, ...], int, tuple[int, ...], float, float] | None = (
        None
    )

    for k in candidate_sizes:
        for combo in itertools.combinations(multi_file_stats, k):
            dev_q = sum(s.total_questions for s in combo)
            if dev_q < min_q or dev_q > max_q:
                continue

            dev_counts = tuple(
                sum(s.type_counts[t_idx] for s in combo) for t_idx in range(n_types)
            )
            if any(
                dev_counts[t_idx] == 0 or dev_counts[t_idx] == total_type_counts[t_idx]
                for t_idx in range(n_types)
            ):
                continue

            deviations = [
                abs((dev_counts[t_idx] / total_type_counts[t_idx]) - dev_ratio)
                for t_idx in range(n_types)
            ]
            max_dev = max(deviations)
            mae = sum(deviations) / n_types
            total_dev_err = abs((dev_q / total_questions) - dev_ratio)
            biz_ids = tuple(s.business_id for s in combo)

            key = (max_dev, mae, total_dev_err, biz_ids)
            if best_key is None or key < best_key:
                best_key = key
                best_selection = (combo, dev_q, dev_counts, max_dev, mae)

    if best_selection is None:
        raise RuntimeError(
            "No valid 100% multi-file split satisfies all-types coverage "
            f"within [{dev_ratio - ratio_tolerance:.0%}, {dev_ratio + ratio_tolerance:.0%}]."
        )

    combo, dev_q, dev_counts, max_dev, mae = best_selection
    dev_set = {s.business_id for s in combo}
    dev_businesses = tuple(sorted(dev_set))
    sub_businesses = tuple(sorted(s.business_id for s in stats if s.business_id not in dev_set))

    return SplitResult(
        dev_businesses=dev_businesses,
        sub_businesses=sub_businesses,
        dev_questions=dev_q,
        total_questions=total_questions,
        types=types,
        dev_type_counts=dev_counts,
        total_type_counts=total_type_counts,
        max_dev=max_dev,
        mae=mae,
    )


def export_jsonl_by_ids(
    src_path: Path, sub_dst: Path, dev_dst: Path, dev_ids: set[str]
) -> tuple[int, int]:
    """Partition a JSONL file into sub and dev outputs preserving exact raw lines."""
    sub_dst.parent.mkdir(parents=True, exist_ok=True)
    dev_dst.parent.mkdir(parents=True, exist_ok=True)

    sub_count = 0
    dev_count = 0
    with (
        src_path.open("r", encoding="utf-8") as src_file,
        sub_dst.open("w", encoding="utf-8") as sub_file,
        dev_dst.open("w", encoding="utf-8") as dev_file,
    ):
        for raw_line in src_file:
            if not raw_line.strip():
                continue
            record_id = json.loads(raw_line)["id"]
            if record_id in dev_ids:
                dev_file.write(raw_line)
                dev_count += 1
            else:
                sub_file.write(raw_line)
                sub_count += 1

    return sub_count, dev_count


def print_summary(result: SplitResult, stats_by_biz: dict[str, BusinessStats]) -> None:
    """Print concise split summary and per-type balance table."""
    sub_q = result.total_questions - result.dev_questions
    dev_pct = result.dev_questions / result.total_questions * 100
    sub_pct = sub_q / result.total_questions * 100

    dev_labels = [f"{b}({stats_by_biz[b].n_files}f)" for b in result.dev_businesses]
    print(
        f"train_sub: {len(result.sub_businesses)} businesses, "
        f"{sub_q} questions ({sub_pct:.2f}%)"
    )
    print(
        f"train_dev: {len(result.dev_businesses)} businesses (100% multi-file), "
        f"{result.dev_questions} questions ({dev_pct:.2f}%)"
    )
    print(f"train_dev businesses: {', '.join(dev_labels)}")
    print(f"Balance metrics: MaxDev={result.max_dev * 100:.2f}%, MAE={result.mae * 100:.2f}%\n")

    print(f"{'type':<14} {'total':>6} {'train_sub':>10} {'train_dev':>10} {'dev_ratio':>10}")
    for t_name, total_c, dev_c in zip(
        result.types, result.total_type_counts, result.dev_type_counts, strict=True
    ):
        sub_c = total_c - dev_c
        ratio_pct = dev_c / total_c * 100
        print(f"{t_name:<14} {total_c:>6} {sub_c:>10} {dev_c:>10} {ratio_pct:>9.2f}%")


def main() -> None:
    """Run deterministic 80/20 stratified group split and export JSONL files."""
    joined_df, stats, types, total_type_counts = load_dataset_stats(INPUT_DIR)
    result = find_optimal_split(
        stats=stats,
        types=types,
        total_type_counts=total_type_counts,
        dev_ratio=DEV_RATIO,
        ratio_tolerance=RATIO_TOLERANCE,
    )

    dev_biz_set = set(result.dev_businesses)
    dev_ids = set(
        joined_df.filter(pl.col("business_id").is_in(list(dev_biz_set)))["id"].to_list()
    )

    q_sub, q_dev = export_jsonl_by_ids(
        INPUT_DIR / "questions.jsonl",
        TRAIN_SUB_DIR / "questions.jsonl",
        TRAIN_DEV_DIR / "questions.jsonl",
        dev_ids,
    )
    a_sub, a_dev = export_jsonl_by_ids(
        INPUT_DIR / "answers.jsonl",
        TRAIN_SUB_DIR / "answers.jsonl",
        TRAIN_DEV_DIR / "answers.jsonl",
        dev_ids,
    )

    if q_sub != a_sub or q_dev != a_dev or (q_sub + q_dev) != result.total_questions:
        raise RuntimeError(
            "Exported record count mismatch: "
            f"questions=({q_sub}, {q_dev}), answers=({a_sub}, {a_dev})"
        )

    stats_by_biz = {s.business_id: s for s in stats}
    print_summary(result, stats_by_biz)


if __name__ == "__main__":
    main()
