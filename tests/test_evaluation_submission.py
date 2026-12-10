"""Unit tests for scripts/evaluation_submission.py and zaic-eval CLI."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "evaluation_submission.py"


def _load_eval_module() -> Any:
    spec = importlib.util.spec_from_file_location("evaluation_submission", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


eval_mod = _load_eval_module()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class TestStringNormalizationAndMatching:
    def test_normalize_string_nfc_case_punctuation_whitespace(self) -> None:
        # NFD decomposed "dâu" -> NFC composed, punctuation replaced by spaces, collapsed
        nfd = "Sting da\u0302u - 330ml!!  _test_"
        assert eval_mod.normalize_string(nfd) == "sting dâu 330ml test"

    def test_match_string_with_alias(self) -> None:
        assert eval_mod.match_string("SP0042", "Sting dâu 330ml", aliases=["sp0042"])
        assert eval_mod.match_string("sting  dâu, 330ml", "Sting dâu 330ml")
        assert not eval_mod.match_string("sting dau 330ml", "Sting dâu 330ml")


class TestScalarAndCompositeMatching:
    def test_number_rejects_bool_and_non_finite(self) -> None:
        assert eval_mod.match_number(100, 100)
        assert eval_mod.match_number(100.0, 100)
        assert not eval_mod.match_number(True, 1)
        assert not eval_mod.match_number(1, True)
        assert not eval_mod.match_number(float("nan"), 1)
        assert not eval_mod.match_number(100, 101)

    def test_percent_rounds_to_two_decimals_and_checks_sign(self) -> None:
        assert eval_mod.match_percent(-12.454, -12.45)
        assert not eval_mod.match_percent(12.45, -12.45)
        assert not eval_mod.match_percent(True, 1.0)

    def test_date_and_boolean(self) -> None:
        assert eval_mod.match_date("2025-09", "2025-09")
        assert not eval_mod.match_date("2025-09-01", "2025-09")
        assert eval_mod.match_boolean(True, True)
        assert not eval_mod.match_boolean(1, True)

    def test_list_ordered_with_aliases(self) -> None:
        ref = ["Cà phê sữa (M)", "Trà đào (M)"]
        aliases = [["SP0003"], ["SP0017"]]
        assert eval_mod.match_list(["sp0003", "Trà đào M"], ref, aliases=aliases)
        assert not eval_mod.match_list(["SP0017", "SP0003"], ref, aliases=aliases)
        assert not eval_mod.match_list(["SP0003"], ref, aliases=aliases)

    def test_table_matches_by_column_name_and_row_set(self) -> None:
        ref = {
            "columns": ["khach_hang", "so_tien_no"],
            "rows": [["Đỗ Đức An", 404500], ["Lưu Hà An", 90000]],
        }
        aliases = [["KH0124"], ["KH0056", "Luu Ha An"]]

        # Reordered columns by normalized name and reordered rows, using alias
        pred_reordered = {
            "columns": ["So Tien No", "Khach Hang"],
            "rows": [[90000, "luu ha an"], [404500, "KH0124"]],
        }
        assert eval_mod.match_table(pred_reordered, ref, aliases=aliases)

        # Different column names -> fallback to positional matching
        pred_positional = {
            "columns": ["customer", "debt"],
            "rows": [["KH0056", 90000], ["Đỗ Đức An", 404500]],
        }
        assert eval_mod.match_table(pred_positional, ref, aliases=aliases)

        # Wrong value
        pred_wrong = {
            "columns": ["khach_hang", "so_tien_no"],
            "rows": [["Đỗ Đức An", 404501], ["Lưu Hà An", 90000]],
        }
        assert not eval_mod.match_table(pred_wrong, ref, aliases=aliases)


class TestEvaluationAndFormatting:
    def test_evaluate_submission_dir_with_logs_and_minimal_output(
        self,
        tmp_path: Path,
    ) -> None:
        answers_path = tmp_path / "answers.jsonl"
        _write_jsonl(
            answers_path,
            [
                {"id": "q1", "type": "number", "answer": 100, "alias": []},
                {"id": "q2", "type": "number", "answer": 200, "alias": []},
                {"id": "q3", "type": "date", "answer": "2025-05-01", "alias": []},
                {"id": "q4", "type": "unanswerable", "answer": None, "alias": []},
                {"id": "q5", "type": "string", "answer": "Bia Tiger", "alias": ["SP01"]},
            ],
        )

        sub_dir = tmp_path / "sub"
        logs_dir = sub_dir / "logs"
        logs_dir.mkdir(parents=True)

        _write_jsonl(
            sub_dir / "submission.jsonl",
            [
                {"id": "q1", "type": "number", "answer": 100},
                {"id": "q2", "type": "number", "answer": 999},
                {"id": "q3", "type": "abstain"},
                {"id": "q4", "type": "unanswerable", "reason": "No data"},
                {"id": "q5", "type": "string", "answer": "sp01"},
            ],
        )

        # Write logs for q1..q5 plus an unrelated leftover log q_extra that must be ignored
        log_payloads = {
            "q1": {"elapsed_seconds": 10.0, "sql_generation": {"retry_count": 0}},
            "q2": {"elapsed_seconds": 20.0, "sql_generation": {"retry_count": 2}},
            "q3": {"elapsed_seconds": 30.0, "sql_generation": {"retry_count": 1}},
            "q4": {"elapsed_seconds": 5.0, "sql_generation": {"retry_count": 0}},
            "q5": {"elapsed_seconds": 15.0, "sql_generation": {"retry_count": 0}},
            "q_extra": {"elapsed_seconds": 999.0, "sql_generation": {"retry_count": 9}},
        }
        for qid, payload in log_payloads.items():
            (logs_dir / f"{qid}.json").write_text(json.dumps(payload), encoding="utf-8")

        report = eval_mod.evaluate_submission_dir(sub_dir=sub_dir, answers_path=answers_path)
        assert report.total == 5
        assert report.correct == 3
        assert report.wrong == 1
        assert report.abstain == 1
        assert report.net_score == 2
        assert report.penalized_accuracy == pytest.approx(0.4)
        assert report.log_stats.logged_questions == 5
        assert report.log_stats.total_elapsed_seconds == pytest.approx(80.0)
        assert report.log_stats.total_sql_retries == 3
        assert report.log_stats.retried_questions == 2

        rendered = eval_mod.format_report(report)
        assert "Tổng số câu: 5" in rendered
        assert "Đúng (+1): 3 (60.00%)" in rendered
        assert "Sai (-1): 1 (20.00%)" in rendered
        assert "Abstain (0): 1 (20.00%)" in rendered
        assert "Penalized Accuracy (PA): 0.4000 (+2 / 5)" in rendered
        assert "Thời gian chạy: 80.0s (~16.00s/câu theo batch)" in rendered
        assert "Tổng SQL retries: 3 lượt (trên 2/5 câu)" in rendered
        assert "LLM calls" not in rendered
        assert "│" not in rendered
        assert "•" not in rendered
        assert "  number: 1 đúng / 1 sai (2 câu)" in rendered
        assert "  date: 0 đúng / 0 sai / 1 abstain (1 câu)" in rendered

    def test_missing_logs_dir_falls_back_to_na(self, tmp_path: Path) -> None:
        answers_path = tmp_path / "answers.jsonl"
        _write_jsonl(answers_path, [{"id": "q1", "type": "number", "answer": 42, "alias": []}])
        sub_dir = tmp_path / "sub_no_logs"
        sub_dir.mkdir()
        _write_jsonl(sub_dir / "submission.jsonl", [{"id": "q1", "type": "number", "answer": 42}])

        report = eval_mod.evaluate_submission_dir(sub_dir=sub_dir, answers_path=answers_path)
        rendered = eval_mod.format_report(report)
        assert "Thời gian chạy: N/A" in rendered
        assert "Tổng SQL retries: N/A" in rendered

    def test_unknown_submission_id_raises(self, tmp_path: Path) -> None:
        answers_path = tmp_path / "answers.jsonl"
        _write_jsonl(answers_path, [{"id": "q1", "type": "number", "answer": 1, "alias": []}])
        sub_dir = tmp_path / "sub_bad"
        sub_dir.mkdir()
        _write_jsonl(sub_dir / "submission.jsonl", [{"id": "q_unknown", "type": "number", "answer": 1}])

        with pytest.raises(ValueError, match="not found"):
            eval_mod.evaluate_submission_dir(sub_dir=sub_dir, answers_path=answers_path)

    def test_long_mode_evaluates_per_biz_id_with_full_frame(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        answers_path = tmp_path / "answers.jsonl"
        questions_path = tmp_path / "questions.jsonl"
        _write_jsonl(
            answers_path,
            [
                {"id": "q1", "type": "number", "answer": 100, "alias": []},
                {"id": "q2", "type": "number", "answer": 200, "alias": []},
                {"id": "q3", "type": "date", "answer": "2025-05-01", "alias": []},
                {"id": "q4", "type": "string", "answer": "Bia Tiger", "alias": []},
                {"id": "q_unused", "type": "number", "answer": 1, "alias": []},
            ],
        )
        _write_jsonl(
            questions_path,
            [
                {"id": "q1", "business_id": "biz_10", "question": "Q1"},
                {"id": "q2", "business_id": "biz_2", "question": "Q2"},
                {"id": "q3", "business_id": "biz_2", "question": "Q3"},
                {"id": "q4", "business_id": "biz_10", "question": "Q4"},
                {"id": "q_unused", "business_id": "biz_99", "question": "Unused"},
            ],
        )

        sub_dir = tmp_path / "sub_long"
        logs_dir = sub_dir / "logs"
        logs_dir.mkdir(parents=True)
        _write_jsonl(
            sub_dir / "submission.jsonl",
            [
                {"id": "q1", "type": "number", "answer": 100},
                {"id": "q2", "type": "number", "answer": 999},
                {"id": "q3", "type": "abstain"},
                {"id": "q4", "type": "string", "answer": "Bia Tiger"},
            ],
        )

        log_payloads = {
            "q1": {"elapsed_seconds": 12.0, "sql_generation": {"retry_count": 0}},
            "q2": {"elapsed_seconds": 25.0, "sql_generation": {"retry_count": 2}},
            "q3": {"elapsed_seconds": 5.0, "sql_generation": {"retry_count": 1}},
            "q4": {"elapsed_seconds": 8.0, "sql_generation": {"retry_count": 0}},
        }
        for qid, payload in log_payloads.items():
            (logs_dir / f"{qid}.json").write_text(json.dumps(payload), encoding="utf-8")

        # Default (short) CLI mode omits per-biz_id breakdown
        exit_code = eval_mod.main(["--sub-dir", str(sub_dir), "--answers", str(answers_path)])
        assert exit_code == 0
        short_out = capsys.readouterr().out
        assert "Tổng số câu: 4" in short_out
        assert "[biz_2]" not in short_out
        assert "[biz_10]" not in short_out

        # --long CLI mode includes overall + per-biz_id breakdown in natural order
        exit_code = eval_mod.main(
            ["--sub-dir", str(sub_dir), "--answers", str(answers_path), "--long"]
        )
        assert exit_code == 0
        long_out = capsys.readouterr().out

        assert "[biz_2]" in long_out
        assert "[biz_10]" in long_out
        assert "[biz_99]" not in long_out
        assert long_out.index("[biz_2]") < long_out.index("[biz_10]")

        # Verify full frame for biz_2 (1 wrong, 1 abstain, 30.0s, 3 retries)
        biz_2_section = long_out.split("[biz_2]\n", 1)[1].split("\n\n[biz_10]", 1)[0]
        assert "Tổng số câu: 2" in biz_2_section
        assert "Đúng (+1): 0 (0.00%)" in biz_2_section
        assert "Sai (-1): 1 (50.00%)" in biz_2_section
        assert "Abstain (0): 1 (50.00%)" in biz_2_section
        assert "Penalized Accuracy (PA): -0.5000 (-1 / 2)" in biz_2_section
        assert "Thời gian chạy: 30.0s (~15.00s/câu theo batch)" in biz_2_section
        assert "Tổng SQL retries: 3 lượt (trên 2/2 câu)" in biz_2_section
        assert "Phân bố theo kiểu đáp án tham chiếu (ref_type):" in biz_2_section
        assert "  number: 0 đúng / 1 sai (1 câu)" in biz_2_section
        assert "  date: 0 đúng / 0 sai / 1 abstain (1 câu)" in biz_2_section

        # Verify full frame for biz_10 (2 correct, 20.0s, 0 retries)
        biz_10_section = long_out.split("[biz_10]\n", 1)[1]
        assert "Tổng số câu: 2" in biz_10_section
        assert "Đúng (+1): 2 (100.00%)" in biz_10_section
        assert "Penalized Accuracy (PA): 1.0000 (+2 / 2)" in biz_10_section
        assert "Thời gian chạy: 20.0s (~10.00s/câu theo batch)" in biz_10_section
        assert "Tổng SQL retries: 0 lượt (trên 0/2 câu)" in biz_10_section

    def test_long_mode_falls_back_to_logs_and_unknown_without_questions_file(
        self,
        tmp_path: Path,
    ) -> None:
        answers_path = tmp_path / "answers.jsonl"
        _write_jsonl(
            answers_path,
            [
                {"id": "q1", "type": "number", "answer": 10, "alias": []},
                {"id": "q2", "type": "number", "answer": 20, "alias": []},
            ],
        )
        sub_dir = tmp_path / "sub_fallback"
        logs_dir = sub_dir / "logs"
        logs_dir.mkdir(parents=True)
        _write_jsonl(
            sub_dir / "submission.jsonl",
            [
                {"id": "q1", "type": "number", "answer": 10},
                {"id": "q2", "type": "number", "answer": 20},
            ],
        )
        (logs_dir / "q1.json").write_text(
            json.dumps({"business_id": "biz_101", "elapsed_seconds": 4.0}),
            encoding="utf-8",
        )

        report = eval_mod.evaluate_submission_dir(
            sub_dir=sub_dir,
            answers_path=answers_path,
            include_by_biz=True,
        )
        assert list(report.by_biz.keys()) == ["biz_101", "unknown"]
        assert report.by_biz["biz_101"].correct == 1
        assert report.by_biz["unknown"].correct == 1
        assert report.by_biz["unknown"].log_stats.logged_questions == 0

        rendered = eval_mod.format_report(report, long=True)
        assert "[biz_101]" in rendered
        assert "[unknown]" in rendered
        assert rendered.index("[biz_101]") < rendered.index("[unknown]")

    def test_long_mode_explicit_missing_questions_raises(self, tmp_path: Path) -> None:
        answers_path = tmp_path / "answers.jsonl"
        _write_jsonl(answers_path, [{"id": "q1", "type": "number", "answer": 1, "alias": []}])
        sub_dir = tmp_path / "sub_q"
        sub_dir.mkdir()
        _write_jsonl(sub_dir / "submission.jsonl", [{"id": "q1", "type": "number", "answer": 1}])

        with pytest.raises(FileNotFoundError):
            eval_mod.evaluate_submission_dir(
                sub_dir=sub_dir,
                answers_path=answers_path,
                questions_path=tmp_path / "missing_questions.jsonl",
                include_by_biz=True,
            )
