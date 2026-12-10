"""Evaluate a submission directory against ground-truth train answers.jsonl."""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ANSWERS_PATH = REPO_ROOT / "dataset" / "train" / "answers.jsonl"


@dataclass(frozen=True)
class LogStats:
    """Aggregated runtime and SQL retry statistics from per-question logs."""

    logged_questions: int = 0
    total_elapsed_seconds: float = 0.0
    total_sql_retries: int = 0
    retried_questions: int = 0


@dataclass
class TypeStats:
    """Per-reference-type evaluation counters."""

    correct: int = 0
    wrong: int = 0
    abstain: int = 0

    @property
    def total(self) -> int:
        return self.correct + self.wrong + self.abstain


@dataclass
class EvaluationReport:
    """Complete evaluation summary for a submission directory."""

    total: int = 0
    correct: int = 0
    wrong: int = 0
    abstain: int = 0
    by_ref_type: dict[str, TypeStats] = field(default_factory=dict)
    log_stats: LogStats = field(default_factory=LogStats)
    by_biz: dict[str, EvaluationReport] = field(default_factory=dict)

    @property
    def net_score(self) -> int:
        return self.correct - self.wrong

    @property
    def penalized_accuracy(self) -> float:
        if self.total == 0:
            return 0.0
        return self.net_score / self.total


def normalize_string(value: str) -> str:
    """Normalize a string according to the ZAIC DataMate evaluation rules.

    Steps:
    1. Unicode NFC normalization.
    2. Lowercase.
    3. Replace every character that is not a letter, digit, or whitespace with a space.
    4. Strip leading/trailing whitespace and collapse runs of whitespace to one space.
    """
    normalized = unicodedata.normalize("NFC", value).lower()
    cleaned = "".join(
        ch if (ch.isalpha() or ch.isdigit() or ch.isspace()) else " "
        for ch in normalized
    )
    return " ".join(cleaned.split())


def _is_valid_number(value: Any) -> bool:
    """Return True if value is a finite int or float (excluding bool)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def match_number(pred: Any, ref: Any) -> bool:
    """Exact numeric match (rejecting booleans and non-finite values)."""
    if not (_is_valid_number(pred) and _is_valid_number(ref)):
        return False
    if isinstance(pred, int) and isinstance(ref, int):
        return pred == ref
    return math.isclose(float(pred), float(ref), rel_tol=0.0, abs_tol=1e-9)


def match_percent(pred: Any, ref: Any) -> bool:
    """Exact match after rounding to 2 decimal places with sign preserved."""
    if not (_is_valid_number(pred) and _is_valid_number(ref)):
        return False
    return round(float(pred), 2) == round(float(ref), 2)


def match_string(pred: Any, ref: Any, aliases: list[str] | None = None) -> bool:
    """Match a string against the reference answer and optional accepted aliases."""
    if not isinstance(pred, str) or not isinstance(ref, str):
        return False
    accepted = {normalize_string(ref)}
    if aliases:
        for alias in aliases:
            if isinstance(alias, str):
                accepted.add(normalize_string(alias))
    return normalize_string(pred) in accepted


def match_date(pred: Any, ref: Any) -> bool:
    """Exact ISO date match (yyyy-mm-dd or yyyy-mm)."""
    return isinstance(pred, str) and isinstance(ref, str) and pred == ref


def match_boolean(pred: Any, ref: Any) -> bool:
    """Exact boolean match."""
    return isinstance(pred, bool) and isinstance(ref, bool) and pred is ref


def _match_scalar_cell(
    pred: Any,
    ref: Any,
    aliases: list[str] | None = None,
) -> bool:
    """Match a single element in a list or table cell based on reference value type."""
    if isinstance(ref, bool):
        return match_boolean(pred, ref)
    if _is_valid_number(ref):
        return match_number(pred, ref)
    if isinstance(ref, str):
        return match_string(pred, ref, aliases=aliases)
    return pred == ref


def match_list(pred: Any, ref: Any, aliases: Any = None) -> bool:
    """Ordered, position-by-position list matching."""
    if not isinstance(pred, list) or not isinstance(ref, list):
        return False
    if len(pred) != len(ref):
        return False

    alias_list = aliases if isinstance(aliases, list) else []
    for idx, (pred_item, ref_item) in enumerate(zip(pred, ref, strict=True)):
        item_aliases: list[str] | None = None
        if idx < len(alias_list) and isinstance(alias_list[idx], list):
            item_aliases = [a for a in alias_list[idx] if isinstance(a, str)]
        if not _match_scalar_cell(pred_item, ref_item, aliases=item_aliases):
            return False
    return True


def _extract_row_cell_aliases(row_alias: Any, col_idx: int) -> list[str] | None:
    """Resolve accepted alias strings for a table cell."""
    if not isinstance(row_alias, list) or not row_alias:
        return None
    if all(isinstance(x, str) for x in row_alias):
        return row_alias
    if col_idx < len(row_alias) and isinstance(row_alias[col_idx], list):
        return [x for x in row_alias[col_idx] if isinstance(x, str)]
    return None


def _table_rows_match(
    pred_row: list[Any],
    ref_row: list[Any],
    row_alias: Any,
) -> bool:
    """Return True if a predicted table row matches a reference row."""
    if len(pred_row) != len(ref_row):
        return False
    for col_idx, (pred_cell, ref_cell) in enumerate(zip(pred_row, ref_row, strict=True)):
        cell_aliases = (
            _extract_row_cell_aliases(row_alias, col_idx)
            if isinstance(ref_cell, str)
            else None
        )
        if not _match_scalar_cell(pred_cell, ref_cell, aliases=cell_aliases):
            return False
    return True


def _has_perfect_bipartite_matching(adjacency: list[list[int]], n: int) -> bool:
    """Return True if a bipartite graph with n left and n right nodes has a perfect matching."""
    match_right = [-1] * n

    def _augment(left: int, visited: list[bool]) -> bool:
        for right in adjacency[left]:
            if visited[right]:
                continue
            visited[right] = True
            if match_right[right] == -1 or _augment(match_right[right], visited):
                match_right[right] = left
                return True
        return False

    for left in range(n):
        if not _augment(left, [False] * n):
            return False
    return True


def match_table(pred: Any, ref: Any, aliases: Any = None) -> bool:
    """Match two table answers by normalized column names (or position) and row set."""
    if not isinstance(pred, dict) or not isinstance(ref, dict):
        return False
    pred_cols = pred.get("columns")
    pred_rows = pred.get("rows")
    ref_cols = ref.get("columns")
    ref_rows = ref.get("rows")

    if not (
        isinstance(pred_cols, list)
        and isinstance(pred_rows, list)
        and isinstance(ref_cols, list)
        and isinstance(ref_rows, list)
    ):
        return False
    if len(pred_cols) != len(ref_cols) or len(pred_rows) != len(ref_rows):
        return False

    n_cols = len(ref_cols)
    if not all(isinstance(c, str) for c in pred_cols) or not all(
        isinstance(c, str) for c in ref_cols
    ):
        return False
    if not all(isinstance(r, list) and len(r) == n_cols for r in pred_rows):
        return False
    if not all(isinstance(r, list) and len(r) == n_cols for r in ref_rows):
        return False

    norm_ref_cols = [normalize_string(c) for c in ref_cols]
    norm_pred_cols = [normalize_string(c) for c in pred_cols]

    if (
        len(set(norm_ref_cols)) == n_cols
        and len(set(norm_pred_cols)) == n_cols
        and set(norm_ref_cols) == set(norm_pred_cols)
    ):
        pred_col_index = {name: idx for idx, name in enumerate(norm_pred_cols)}
        col_order = [pred_col_index[name] for name in norm_ref_cols]
    else:
        col_order = list(range(n_cols))

    reordered_pred_rows = [[row[i] for i in col_order] for row in pred_rows]
    alias_rows = aliases if isinstance(aliases, list) else []

    n_rows = len(ref_rows)
    adjacency: list[list[int]] = []
    for ref_idx, ref_row in enumerate(ref_rows):
        row_alias = alias_rows[ref_idx] if ref_idx < len(alias_rows) else None
        matches = [
            pred_idx
            for pred_idx, pred_row in enumerate(reordered_pred_rows)
            if _table_rows_match(pred_row, ref_row, row_alias)
        ]
        if not matches:
            return False
        adjacency.append(matches)

    return _has_perfect_bipartite_matching(adjacency, n_rows)


def score_prediction(pred_record: dict[str, Any] | None, ref_record: dict[str, Any]) -> int:
    """Score a single prediction against a reference answer (+1, 0, or -1)."""
    if pred_record is None:
        return 0

    pred_type = pred_record.get("type")
    if pred_type == "abstain" or pred_type is None:
        return 0

    ref_type = ref_record.get("type")
    if pred_type != ref_type:
        return -1

    if ref_type == "unanswerable":
        return 1

    pred_ans = pred_record.get("answer")
    ref_ans = ref_record.get("answer")
    ref_alias = ref_record.get("alias")

    if ref_type == "number":
        return 1 if match_number(pred_ans, ref_ans) else -1
    if ref_type == "percent":
        return 1 if match_percent(pred_ans, ref_ans) else -1
    if ref_type == "string":
        aliases = ref_alias if isinstance(ref_alias, list) else None
        return 1 if match_string(pred_ans, ref_ans, aliases=aliases) else -1
    if ref_type == "date":
        return 1 if match_date(pred_ans, ref_ans) else -1
    if ref_type == "boolean":
        return 1 if match_boolean(pred_ans, ref_ans) else -1
    if ref_type == "list":
        return 1 if match_list(pred_ans, ref_ans, aliases=ref_alias) else -1
    if ref_type == "table":
        return 1 if match_table(pred_ans, ref_ans, aliases=ref_alias) else -1

    return -1


def load_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    """Load a JSONL file into an ordered mapping keyed by 'id'."""
    if not path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {path}")

    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            qid = item.get("id")
            if not isinstance(qid, str) or not qid:
                raise ValueError(f"Missing or invalid 'id' at {path}:{line_no}")
            if qid in records:
                raise ValueError(f"Duplicate id '{qid}' found in {path}")
            records[qid] = item
    return records


def collect_log_stats(logs_dir: Path, question_ids: list[str]) -> LogStats:
    """Collect runtime and SQL retry stats from per-question log JSON files."""
    if not logs_dir.is_dir():
        return LogStats()

    logged = 0
    total_elapsed = 0.0
    total_retries = 0
    retried_questions = 0

    for qid in question_ids:
        log_path = logs_dir / f"{qid}.json"
        if not log_path.is_file():
            continue
        with log_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        logged += 1
        elapsed = data.get("elapsed_seconds")
        if _is_valid_number(elapsed):
            total_elapsed += float(elapsed)

        sql_gen = data.get("sql_generation")
        if isinstance(sql_gen, dict):
            retries = sql_gen.get("retry_count")
            if isinstance(retries, int) and not isinstance(retries, bool) and retries > 0:
                total_retries += retries
                retried_questions += 1

    return LogStats(
        logged_questions=logged,
        total_elapsed_seconds=total_elapsed,
        total_sql_retries=total_retries,
        retried_questions=retried_questions,
    )


def _extract_biz_id(record: dict[str, Any] | None) -> str | None:
    """Return a non-empty business_id/biz_id string from a record if present."""
    if not isinstance(record, dict):
        return None
    for key in ("business_id", "biz_id"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _resolve_biz_id(
    qid: str,
    pred_record: dict[str, Any],
    ref_record: dict[str, Any],
    questions: dict[str, dict[str, Any]],
    logs_dir: Path,
) -> str:
    """Resolve business_id for a question from questions.jsonl, records, or logs."""
    for candidate in (questions.get(qid), pred_record, ref_record):
        biz_id = _extract_biz_id(candidate)
        if biz_id is not None:
            return biz_id

    log_path = logs_dir / f"{qid}.json"
    if log_path.is_file():
        with log_path.open("r", encoding="utf-8") as handle:
            log_data = json.load(handle)
        biz_id = _extract_biz_id(log_data)
        if biz_id is not None:
            return biz_id

    return "unknown"


def _biz_sort_key(biz_id: str) -> tuple[int, list[tuple[int, int | str]]]:
    """Sort business IDs naturally (e.g. biz_2 before biz_10), placing 'unknown' last."""
    is_unknown = 1 if biz_id == "unknown" else 0
    parts: list[tuple[int, int | str]] = [
        (0, int(token)) if token.isdigit() else (1, token.lower())
        for token in re.split(r"(\d+)", biz_id)
        if token
    ]
    return (is_unknown, parts)


def _build_evaluation_report(
    predictions: dict[str, dict[str, Any]],
    references: dict[str, dict[str, Any]],
    logs_dir: Path,
) -> EvaluationReport:
    """Build an EvaluationReport for a subset (or full set) of predictions."""
    report = EvaluationReport()
    for qid, pred_record in predictions.items():
        ref_record = references[qid]
        ref_type = str(ref_record.get("type", "unknown"))
        score = score_prediction(pred_record, ref_record)

        report.total += 1
        stats = report.by_ref_type.setdefault(ref_type, TypeStats())
        if score == 1:
            report.correct += 1
            stats.correct += 1
        elif score == -1:
            report.wrong += 1
            stats.wrong += 1
        else:
            report.abstain += 1
            stats.abstain += 1

    report.log_stats = collect_log_stats(logs_dir, list(predictions.keys()))
    return report


def evaluate_submission_dir(
    sub_dir: Path,
    answers_path: Path = DEFAULT_ANSWERS_PATH,
    questions_path: Path | None = None,
    include_by_biz: bool = False,
) -> EvaluationReport:
    """Evaluate submission.jsonl and optional logs/ inside sub_dir."""
    if not sub_dir.is_dir():
        raise FileNotFoundError(f"Submission directory not found: {sub_dir}")

    submission_path = sub_dir / "submission.jsonl"
    predictions = load_jsonl_by_id(submission_path)
    references = load_jsonl_by_id(answers_path)

    missing_refs = [qid for qid in predictions if qid not in references]
    if missing_refs:
        sample = ", ".join(missing_refs[:5])
        raise ValueError(
            f"{len(missing_refs)} submission question ID(s) not found in {answers_path}: {sample}"
        )

    logs_dir = sub_dir / "logs"
    report = _build_evaluation_report(predictions, references, logs_dir)

    if include_by_biz and predictions:
        questions: dict[str, dict[str, Any]] = {}
        if questions_path is not None:
            questions = load_jsonl_by_id(questions_path)
        else:
            default_questions = answers_path.parent / "questions.jsonl"
            if default_questions.is_file():
                questions = load_jsonl_by_id(default_questions)

        grouped: dict[str, dict[str, dict[str, Any]]] = {}
        for qid, pred_record in predictions.items():
            biz_id = _resolve_biz_id(
                qid=qid,
                pred_record=pred_record,
                ref_record=references[qid],
                questions=questions,
                logs_dir=logs_dir,
            )
            grouped.setdefault(biz_id, {})[qid] = pred_record

        for biz_id in sorted(grouped, key=_biz_sort_key):
            report.by_biz[biz_id] = _build_evaluation_report(
                grouped[biz_id], references, logs_dir
            )

    return report


def _format_single_report(report: EvaluationReport) -> str:
    """Format a single EvaluationReport as minimal, plain-text lines without tables or icons."""
    total = report.total
    pct = (lambda n: (n / total * 100.0) if total > 0 else 0.0)
    net_str = f"{report.net_score:+d}" if report.net_score != 0 else "0"

    lines = [
        f"Tổng số câu: {total}",
        f"Đúng (+1): {report.correct} ({pct(report.correct):.2f}%)",
        f"Sai (-1): {report.wrong} ({pct(report.wrong):.2f}%)",
        f"Abstain (0): {report.abstain} ({pct(report.abstain):.2f}%)",
        f"Penalized Accuracy (PA): {report.penalized_accuracy:.4f} ({net_str} / {total})",
    ]

    logs = report.log_stats
    if logs.logged_questions > 0:
        avg_elapsed = logs.total_elapsed_seconds / logs.logged_questions
        lines.append(
            f"Thời gian chạy: {logs.total_elapsed_seconds:.1f}s "
            f"(~{avg_elapsed:.2f}s/câu theo batch)"
        )
        lines.append(
            f"Tổng SQL retries: {logs.total_sql_retries} lượt "
            f"(trên {logs.retried_questions}/{logs.logged_questions} câu)"
        )
    else:
        lines.append("Thời gian chạy: N/A")
        lines.append("Tổng SQL retries: N/A")

    lines.append("")
    lines.append("Phân bố theo kiểu đáp án tham chiếu (ref_type):")

    sorted_types = sorted(
        report.by_ref_type.items(),
        key=lambda item: (-item[1].total, item[0]),
    )
    for ref_type, stats in sorted_types:
        if stats.abstain > 0:
            lines.append(
                f"  {ref_type}: {stats.correct} đúng / {stats.wrong} sai / "
                f"{stats.abstain} abstain ({stats.total} câu)"
            )
        else:
            lines.append(
                f"  {ref_type}: {stats.correct} đúng / {stats.wrong} sai ({stats.total} câu)"
            )

    return "\n".join(lines)


def format_report(report: EvaluationReport, long: bool = False) -> str:
    """Format an EvaluationReport, optionally appending per-biz_id breakdowns."""
    sections = [_format_single_report(report)]
    if long and report.by_biz:
        for biz_id, biz_report in report.by_biz.items():
            sections.append(f"[{biz_id}]\n{_format_single_report(biz_report)}")
    return "\n\n".join(sections)


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for zaic-eval."""
    parser = argparse.ArgumentParser(
        prog="zaic-eval",
        description="Evaluate a submission directory (submission.jsonl + logs/) against train answers.jsonl.",
    )
    parser.add_argument(
        "--sub-dir",
        type=Path,
        required=True,
        help="Submission directory containing submission.jsonl and optional logs/.",
    )
    parser.add_argument(
        "--answers",
        type=Path,
        default=DEFAULT_ANSWERS_PATH,
        help=f"Path to ground-truth answers.jsonl (default: {DEFAULT_ANSWERS_PATH}).",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Optional path to questions.jsonl for resolving business_id (defaults to sibling of --answers).",
    )
    parser.add_argument(
        "--long",
        action="store_true",
        help="Evaluate per business_id in submission.jsonl while keeping the full report structure.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for zaic-eval."""
    parser = build_parser()
    args = parser.parse_args(argv)
    report = evaluate_submission_dir(
        sub_dir=args.sub_dir,
        answers_path=args.answers,
        questions_path=args.questions,
        include_by_biz=args.long,
    )
    print(format_report(report, long=args.long))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
