"""Integration tests for SQLGenerator waves, ResultFormatter, and SQLGenerationPipeline."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Self

from zaic_2026_datamate.constants import (
    DEFAULT_LOCAL_EMBED_GPU_UTIL,
    DEFAULT_PROD_EMBED_GPU_UTIL,
    DEFAULT_SQL_MIN_P,
    DEFAULT_SQL_PRESENCE_PENALTY,
    DEFAULT_SQL_REPETITION_PENALTY,
    DEFAULT_SQL_STOP_TOKENS,
    DEFAULT_SQL_TEMPERATURE,
    DEFAULT_SQL_TOP_K,
    DEFAULT_SQL_TOP_P,
)
from zaic_2026_datamate.schema_linking.task_aligned_linker import SchemaLinkingResult
from zaic_2026_datamate.sql_generation.grammar_builder import (
    TYPED_SQL_STRUCTURE_GRAMMAR,
)
from zaic_2026_datamate.sql_generation.models import (
    ExecutionResult,
    QuestionItem,
    QuestionSubmission,
    SQLAttempt,
)
from zaic_2026_datamate.sql_generation.pipeline import (
    SQLGenerationPipeline,
    resolve_embed_gpu_memory_utilization,
)
from zaic_2026_datamate.sql_generation.result_formatter import (
    ResultFormatter,
    normalize_contract_string,
)
from zaic_2026_datamate.sql_generation.sql_generator import SQLGenerator


class ScriptedLLMEngine:
    """Deterministic fake LLM returning scripted outputs per wave and recording kwargs."""

    def __init__(self, wave_outputs: list[list[str]]) -> None:
        self.wave_outputs = wave_outputs
        self.calls: list[dict[str, Any]] = []
        self._call_idx = 0

    def generate(
        self,
        prompts: Any,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        stop: list[str] | None = None,
        seed: int | list[int] | None = None,
        thinking_token_budget: int | None = None,
        mode: str | None = None,
        enable_thinking: bool | None = None,
        **kwargs: Any,
    ) -> list[str]:
        self.calls.append({
            "prompts": prompts,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stop": stop,
            "seed": seed,
            "thinking_token_budget": thinking_token_budget,
            "mode": mode,
            "enable_thinking": enable_thinking,
            "kwargs": kwargs,
        })
        outputs = self.wave_outputs[self._call_idx]
        self._call_idx += 1
        assert len(outputs) == len(prompts)
        return outputs


def _build_test_db(db_path: Path) -> Path:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            'CREATE TABLE "Sales" ("item" TEXT, "revenue" REAL, "status" TEXT, "sale_date" TEXT)'
        )
        conn.executemany(
            'INSERT INTO "Sales" VALUES (?, ?, ?, ?)',
            [
                ("Cà phê sữa", 120000.0, "Hoàn thành", "2026-03-10"),
                ("Trà đào", 80000.0, "Hoàn thành", "2026-03-12"),
                ("Bánh mì", 50000.0, "Đã hủy", "2026-03-15"),
            ],
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def _sample_meta() -> dict[str, dict[str, Any]]:
    return {
        "Sales.item": {
            "table_name": "Sales",
            "col_name": "item",
            "sqlite_type": "TEXT",
            "data_format": "STRING",
            "distinct_count": 3,
            "minimal_profile": 'Cột "item" là tên món.',
            "maximal_profile": 'Cột "item" là tên món.',
        },
        "Sales.revenue": {
            "table_name": "Sales",
            "col_name": "revenue",
            "sqlite_type": "REAL",
            "data_format": "REAL",
            "distinct_count": 3,
            "minimal_profile": 'Cột "revenue" là doanh thu.',
            "maximal_profile": 'Cột "revenue" là doanh thu.',
        },
        "Sales.status": {
            "table_name": "Sales",
            "col_name": "status",
            "sqlite_type": "TEXT",
            "data_format": "STRING",
            "distinct_count": 2,
            "top_10_samples": {"Hoàn thành": 2, "Đã hủy": 1},
            "minimal_profile": 'Cột "status" là trạng thái.',
            "maximal_profile": 'Cột "status" là trạng thái.',
        },
        "Sales.sale_date": {
            "table_name": "Sales",
            "col_name": "sale_date",
            "sqlite_type": "TEXT",
            "data_format": "ISO_DATE",
            "distinct_count": 3,
            "minimal_profile": 'Cột "sale_date" là ngày bán.',
            "maximal_profile": 'Cột "sale_date" là ngày bán.',
        },
    }


def test_sql_generator_batched_waves_sampling_params_and_abstain_guardrail(
    tmp_path: Path,
) -> None:
    db_path = _build_test_db(tmp_path / "biz.db")
    meta = _sample_meta()

    questions = [
        QuestionItem("q1", "biz_1", "Doanh thu hoàn thành?", "2026-03-31"),
        QuestionItem("q2", "biz_1", "Có đơn nào > 500k không?", "2026-03-31"),
        QuestionItem("q3", "biz_1", "Doanh thu sản phẩm không tồn tại?", "2026-03-31"),
        QuestionItem("q4", "biz_1", "Lợi nhuận gộp là bao nhiêu?", "2026-03-31"),
    ]
    link_results = [
        SchemaLinkingResult(
            final_linked_schema={'"Sales"."revenue"', '"Sales"."status"'},
            canonical_schema={"Sales.revenue", "Sales.status"},
        )
        for _ in questions
    ]

    # Wave 0:
    # - q1: wrong column name -> sqlite_runtime_error -> retry wave 1
    # - q2: valid boolean = 0 -> false (MUST succeed on wave 0!)
    # - q3: returns 0 -> suspicious_zero_scalar -> retry wave 1 & wave 2 -> abstain!
    # - q4: unanswerable -> succeeds on wave 0 without SQLite execution
    wave0 = [
        'Suy luận q1</think>\nTYPE: number\nSELECT SUM("wrong_rev") FROM "Sales"',
        'Suy luận q2</think>\nTYPE: boolean\nSELECT CASE WHEN COUNT(*) > 0 THEN 1 ELSE 0 END FROM "Sales" WHERE "revenue" > 500000',
        'Suy luận q3</think>\nTYPE: number\nSELECT COALESCE(SUM("revenue"), 0) FROM "Sales" WHERE "item" = \'Không có\'',
        'Thiếu giá vốn</think>\nTYPE: unanswerable\nREASON: Không có cột giá vốn.',
    ]
    # Wave 1 (only q1 and q3):
    # - q1: fixes column name -> succeeds with 200000
    # - q3: still returns 0 -> retry wave 2
    wave1 = [
        'Sửa cột revenue</think>\nTYPE: number\nSELECT SUM("revenue") FROM "Sales" WHERE "status" = \'Hoàn thành\'',
        'Thử lại q3</think>\nTYPE: number\nSELECT COALESCE(SUM("revenue"), 0) FROM "Sales" WHERE "item" = \'Vẫn không có\'',
    ]
    # Wave 2 (only q3): still returns 0 -> triggers Abstain Guardrail
    wave2 = [
        'Thử lần cuối q3</think>\nTYPE: number\nSELECT COALESCE(SUM("revenue"), 0) FROM "Sales" WHERE "item" = \'Không có\'',
    ]

    fake_llm = ScriptedLLMEngine([wave0, wave1, wave2])
    generator = SQLGenerator(llm_engine=fake_llm, max_retries=2, num_candidates=1)
    gen_results = generator.generate_batch(
        questions=questions,
        linking_results=link_results,
        processed_metadata=meta,
        db_path=db_path,
        rulebook_text="Rulebook full",
        business_readme="## Quy Ước\nTính đơn Hoàn thành.",
    )

    # Verify Qwen3.5 thinking & fixed sampling parameters on Wave 0
    assert len(fake_llm.calls) == 3
    c0 = fake_llm.calls[0]
    assert c0["mode"] == "sql_gen"
    assert c0["enable_thinking"] is True
    assert c0["thinking_token_budget"] == 4096
    assert c0["max_tokens"] == 4608
    assert c0["temperature"] == DEFAULT_SQL_TEMPERATURE
    assert c0["stop"] == list(DEFAULT_SQL_STOP_TOKENS)
    assert c0["kwargs"]["top_p"] == DEFAULT_SQL_TOP_P
    assert c0["kwargs"]["top_k"] == DEFAULT_SQL_TOP_K
    assert c0["kwargs"]["min_p"] == DEFAULT_SQL_MIN_P
    assert c0["kwargs"]["presence_penalty"] == DEFAULT_SQL_PRESENCE_PENALTY
    assert c0["kwargs"]["repetition_penalty"] == DEFAULT_SQL_REPETITION_PENALTY
    expected_structured = {"grammar": TYPED_SQL_STRUCTURE_GRAMMAR}
    assert c0["kwargs"]["structured_outputs"] == expected_structured
    assert "quoted_ident" not in c0["kwargs"]["structured_outputs"]["grammar"]
    assert fake_llm.calls[1]["kwargs"]["structured_outputs"] == expected_structured
    assert fake_llm.calls[2]["kwargs"]["structured_outputs"] == expected_structured

    # Verify use_structured_grammar=False omits structured_outputs completely
    no_grammar_llm = ScriptedLLMEngine([
        ['Suy luận</think>\nTYPE: boolean\n```sql\nSELECT 1\n```']
    ])
    no_grammar_gen = SQLGenerator(
        llm_engine=no_grammar_llm,
        max_retries=0,
        use_structured_grammar=False,
        num_candidates=1,
    )
    no_grammar_gen.generate_batch(
        questions=[questions[1]],
        linking_results=[link_results[1]],
        processed_metadata=meta,
        db_path=db_path,
    )
    assert "structured_outputs" not in no_grammar_llm.calls[0]["kwargs"]

    # q1 recovered on Wave 1
    assert gen_results[0].abstain_triggered is False
    assert gen_results[0].retry_count == 1
    assert gen_results[0].execution is not None
    assert gen_results[0].execution.rows == [(200000.0,)]

    # q2 boolean = 0 accepted on Wave 0
    assert gen_results[1].abstain_triggered is False
    assert gen_results[1].retry_count == 0
    assert gen_results[1].execution is not None
    assert gen_results[1].execution.rows == [(0,)]

    # q3 abstained after 2 retries with suspicious_zero_scalar
    assert gen_results[2].abstain_triggered is True
    assert gen_results[2].abstain_reason == "suspicious_zero_scalar"
    assert gen_results[2].retry_count == 2
    assert gen_results[2].llm_calls == 3

    # q4 unanswerable preserved without execution
    assert gen_results[3].abstain_triggered is False
    assert gen_results[3].predicted_type == "unanswerable"
    assert gen_results[3].reason == "Không có cột giá vốn."
    assert gen_results[3].execution is None


def test_result_formatter_and_submission_contract() -> None:
    fmt = ResultFormatter()

    # Percent must NOT multiply by 100
    t_pct, v_pct, _ = fmt.format_result(
        ExecutionResult(success=True, columns=["p"], rows=[(0.45,)]),
        "percent",
    )
    assert (t_pct, v_pct) == ("percent", 0.45)

    # -0.0 normalized to 0 / 0.0
    t_num, v_num, _ = fmt.format_result(
        ExecutionResult(success=True, columns=["n"], rows=[(-0.0,)]),
        "number",
    )
    assert t_num == "number" and v_num == 0 and isinstance(v_num, int)

    t_pct0, v_pct0, _ = fmt.format_result(
        ExecutionResult(success=True, columns=["p"], rows=[(-0.0,)]),
        "percent",
    )
    assert t_pct0 == "percent" and v_pct0 == 0.0 and str(v_pct0) == "0.0"

    # ISO_DATETIME -> YYYY-MM-DD
    t_dt, v_dt, _ = fmt.format_result(
        ExecutionResult(success=True, columns=["d"], rows=[("2026-03-15 14:30:00",)]),
        "date",
    )
    assert (t_dt, v_dt) == ("date", "2026-03-15")

    # Boolean 0 -> False
    t_bool, v_bool, _ = fmt.format_result(
        ExecutionResult(success=True, columns=["b"], rows=[(0,)]),
        "boolean",
    )
    assert (t_bool, v_bool) == ("boolean", False)

    # String preserves case with NFC normalization
    t_str, v_str, _ = fmt.format_result(
        ExecutionResult(success=True, columns=["s"], rows=[("  Cà Phê Sữa  ",)]),
        "string",
    )
    assert (t_str, v_str) == ("string", "Cà Phê Sữa")
    assert normalize_contract_string("Cà-Phê_Sữa!") == "cà phê sữa"

    # Multi-number list (1 row x 2 cols -> [3, 10])
    t_list, v_list, _ = fmt.format_result(
        ExecutionResult(success=True, columns=["thung", "lon"], rows=[(3.0, 10.0)]),
        "list",
    )
    assert (t_list, v_list) == ("list", [3, 10])

    # Table uses real cursor column names
    t_tbl, v_tbl, _ = fmt.format_result(
        ExecutionResult(
            success=True,
            columns=["Tên món", "Doanh thu"],
            rows=[("Cà phê", 120000.0), ("Trà", 80000.556)],
        ),
        "table",
    )
    assert t_tbl == "table"
    assert v_tbl == {
        "columns": ["Tên món", "Doanh thu"],
        "rows": [["Cà phê", 120000], ["Trà", 80000.56]],
    }

    # Submission contract dicts
    assert QuestionSubmission(id="a1", type="abstain").to_submission_dict() == {
        "id": "a1",
        "type": "abstain",
    }
    unans_dict = QuestionSubmission(
        id="u1",
        type="unanswerable",
        reason="Thiếu bảng chi phí",
    ).to_submission_dict()
    assert unans_dict == {
        "id": "u1",
        "type": "unanswerable",
        "reason": "Thiếu bảng chi phí",
    }
    assert "answer" not in unans_dict


def test_embed_gpu_util_prod_vs_local_and_end_to_end_pipeline(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    assert resolve_embed_gpu_memory_utilization(None, local=False) == DEFAULT_PROD_EMBED_GPU_UTIL
    assert resolve_embed_gpu_memory_utilization(None, local=True) == DEFAULT_LOCAL_EMBED_GPU_UTIL
    assert resolve_embed_gpu_memory_utilization(0.15, local=False) == 0.15

    # Set up temporary split directory with one valid business and one missing business
    data_dir = tmp_path / "data"
    biz1_dir = data_dir / "biz_001"
    biz1_dir.mkdir(parents=True)
    (biz1_dir / "README.md").write_text("## Quy Ước\nTính đơn Hoàn thành.", encoding="utf-8")
    rulebook_path = tmp_path / "rulebook.md"
    rulebook_path.write_text("# Rulebook\nQuy tắc test.", encoding="utf-8")
    db_path = _build_test_db(tmp_path / "biz_001.db")

    questions_path = tmp_path / "questions.jsonl"
    questions = [
        {
            "id": "q_ok",
            "business_id": "biz_001",
            "question": "Tổng doanh thu đơn hoàn thành?",
            "as_of_date": "2026-03-31",
        },
        {
            "id": "q_missing_biz",
            "business_id": "biz_999",
            "question": "Câu hỏi doanh nghiệp không tồn tại?",
            "as_of_date": "2026-03-31",
        },
    ]
    questions_path.write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in questions) + "\n",
        encoding="utf-8",
    )

    class _FakeVectorIndexer:
        _embedder = object()

    class _FakeOrchestrator:
        def __init__(self, **kwargs: Any) -> None:
            self.cache_dir = Path(kwargs["cache_dir"])

        def has_valid_cache(self) -> bool:
            return True

        def __enter__(self) -> Self:
            return self

        def __exit__(
            self,
            exc_type: object,
            exc_val: object,
            exc_tb: object,
        ) -> None:
            return None

        def run_pipeline(self, force_rebuild: bool = False) -> dict[str, Any]:
            return {
                "metadata": _sample_meta(),
                "raw_profile": None,
                "value_indexer": None,
                "vector_indexer": _FakeVectorIndexer(),
                "db_path": db_path,
                "cache_dir": self.cache_dir,
                "from_cache": True,
            }

    monkeypatch.setattr(
        "zaic_2026_datamate.sql_generation.pipeline.ProfilingOrchestrator",
        _FakeOrchestrator,
    )

    sample_grounded_literals = [
        {
            "column": "Sales.status",
            "canonical_value": "Hoàn thành",
            "mention": "hoàn thành",
            "score": 1.0,
        }
    ]

    def _fake_link_batch(self: Any, qs: list[dict[str, Any]], **kwargs: Any) -> list[SchemaLinkingResult]:
        return [
            SchemaLinkingResult(
                final_linked_schema={'"Sales"."revenue"', '"Sales"."status"'},
                canonical_schema={"Sales.revenue", "Sales.status"},
                grounded_literals=list(sample_grounded_literals),
            )
            for _ in qs
        ]

    monkeypatch.setattr(
        "zaic_2026_datamate.sql_generation.pipeline.TaskAlignedSchemaLinker.link_batch",
        _fake_link_batch,
    )

    fake_llm = ScriptedLLMEngine([
        [
            'Tính tổng doanh thu</think>\nTYPE: number\nSELECT SUM("revenue") FROM "Sales" WHERE "status" = \'Hoàn thành\''
        ]
    ])

    result_dir = tmp_path / "result"
    pipeline = SQLGenerationPipeline(
        data_dir=data_dir,
        rulebook_path=rulebook_path,
        llm_engine=fake_llm,
        output_path=result_dir / "submission.jsonl",
        logs_dir=result_dir / "logs",
        cache_base_dir=tmp_path / "cache",
        questions_path=questions_path,
        local=False,
        num_candidates=1,
    )
    assert pipeline.embed_gpu_memory_utilization == DEFAULT_PROD_EMBED_GPU_UTIL

    submissions = pipeline.run()
    assert len(submissions) == 2

    lines = [
        json.loads(line)
        for line in (result_dir / "submission.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    by_id = {row["id"]: row for row in lines}
    assert by_id["q_ok"] == {"id": "q_ok", "type": "number", "answer": 200000}
    assert by_id["q_missing_biz"] == {"id": "q_missing_biz", "type": "abstain"}

    log_ok = json.loads((result_dir / "logs" / "q_ok.json").read_text(encoding="utf-8"))
    assert log_ok["final_predicted_type"] == "number"
    assert log_ok["final_predicted_answer"] == 200000
    assert log_ok["sql_generation"]["retry_count"] == 0
    assert log_ok["linking_summary"]["grounded_literals_count"] == 1
    assert log_ok["linking_summary"]["grounded_literals"] == sample_grounded_literals

    log_missing = json.loads(
        (result_dir / "logs" / "q_missing_biz.json").read_text(encoding="utf-8")
    )
    assert log_missing["final_predicted_type"] == "abstain"
    assert "business_dir_not_found" in log_missing["selection_reason"]


def test_sql_attempt_to_dict_sanitizes_blob_and_nonfinite_cells() -> None:
    attempt = SQLAttempt(
        attempt_index=0,
        raw_output="TYPE: table\nSELECT 1",
        thinking_trace="",
        predicted_type="table",
        extracted_sql="SELECT 1",
        sample_rows=[[b"\xff\xfe", b"hello", float("nan"), float("inf"), 42]],
    )
    serialized = json.dumps(attempt.to_dict(), allow_nan=False)
    parsed = json.loads(serialized)
    assert parsed["sample_rows"] == [["fffe", "hello", "nan", "inf", 42]]


def test_pipeline_preflight_profiling_fault_isolation_and_no_duplicate_submission_rows(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    data_dir = tmp_path / "data"
    biz_bad = data_dir / "biz_bad"
    biz_good = data_dir / "biz_good"
    biz_bad.mkdir(parents=True)
    biz_good.mkdir(parents=True)
    (biz_good / "README.md").write_text("## Quy Ước\nOK", encoding="utf-8")
    rulebook_path = tmp_path / "rulebook.md"
    rulebook_path.write_text("# Rulebook", encoding="utf-8")
    db_good = _build_test_db(tmp_path / "biz_good.db")

    questions = [
        QuestionItem("q_bad", "biz_bad", "Câu lỗi preflight?", "2026-03-31"),
        QuestionItem("q_good_1", "biz_good", "Doanh thu 1?", "2026-03-31"),
        QuestionItem("q_good_2", "biz_good", "Doanh thu 2?", "2026-03-31"),
    ]

    profile_split_calls: list[str] = []

    def _fake_profile_split(**kwargs: Any) -> dict[str, Any]:
        profile_split_calls.append(str(kwargs["biz_id"]))
        if kwargs["biz_id"] == "biz_bad":
            raise RuntimeError("corrupted csv")
        return {}

    class _FakeVec:
        _embedder = object()

    class _FakeOrch:
        def __init__(self, **kwargs: Any) -> None:
            self.biz_name = Path(kwargs["business_dir"]).name
            self.cache_dir = Path(kwargs["cache_dir"])

        def has_valid_cache(self) -> bool:
            return self.biz_name == "biz_good"

        def __enter__(self) -> Self:
            return self

        def __exit__(
            self,
            exc_type: object,
            exc_val: object,
            exc_tb: object,
        ) -> None:
            return None

        def run_pipeline(self, force_rebuild: bool = False) -> dict[str, Any]:
            return {
                "metadata": _sample_meta(),
                "raw_profile": None,
                "value_indexer": None,
                "vector_indexer": _FakeVec(),
                "db_path": db_good,
                "cache_dir": self.cache_dir,
                "from_cache": True,
            }

    fake_llm = ScriptedLLMEngine([
        [
            'T1</think>\nTYPE: number\nSELECT SUM("revenue") FROM "Sales" WHERE "status" = \'Hoàn thành\'',
            'T2</think>\nTYPE: number\nSELECT SUM("revenue") FROM "Sales" WHERE "status" = \'Hoàn thành\'',
        ]
    ])

    monkeypatch.setattr(
        "zaic_2026_datamate.sql_generation.pipeline.ProfilingOrchestrator",
        _FakeOrch,
    )
    monkeypatch.setattr(
        "zaic_2026_datamate.sql_generation.pipeline.profile_split",
        _fake_profile_split,
    )
    monkeypatch.setattr(
        "zaic_2026_datamate.sql_generation.pipeline.create_engine",
        lambda **kwargs: fake_llm,
    )
    monkeypatch.setattr(
        "zaic_2026_datamate.sql_generation.pipeline.TaskAlignedSchemaLinker.link_batch",
        lambda self, qs, **kwargs: [
            SchemaLinkingResult(
                final_linked_schema={'"Sales"."revenue"', '"Sales"."status"'},
                canonical_schema={"Sales.revenue", "Sales.status"},
            )
            for _ in qs
        ],
    )

    # Simulate a trace-log write failure on the second good question to ensure no duplicate rows
    original_write = __import__(
        "zaic_2026_datamate.sql_generation.pipeline",
        fromlist=["_write_json_atomic"],
    )._write_json_atomic

    def _flaky_write(path: Path, payload: Any) -> None:
        if path.name == "q_good_2.json":
            raise OSError("disk hiccup on trace log")
        original_write(path, payload)

    monkeypatch.setattr(
        "zaic_2026_datamate.sql_generation.pipeline._write_json_atomic",
        _flaky_write,
    )

    result_dir = tmp_path / "result"
    pipeline = SQLGenerationPipeline(
        data_dir=data_dir,
        rulebook_path=rulebook_path,
        llm_engine=None,
        output_path=result_dir / "submission.jsonl",
        logs_dir=result_dir / "logs",
        cache_base_dir=tmp_path / "cache",
        num_candidates=1,
    )

    submissions = pipeline.run(questions=questions)
    assert len(submissions) == 3
    # profile_split must be called only ONCE for biz_bad during preflight (never retried after LLM init)
    assert profile_split_calls == ["biz_bad"]

    lines = [
        json.loads(line)
        for line in (result_dir / "submission.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(lines) == 3
    ids = [row["id"] for row in lines]
    assert ids == ["q_bad", "q_good_1", "q_good_2"]
    assert lines[0] == {"id": "q_bad", "type": "abstain"}
    assert lines[1] == {"id": "q_good_1", "type": "number", "answer": 200000}
    assert lines[2] == {"id": "q_good_2", "type": "number", "answer": 200000}


def test_subset_split_inherits_parent_data_rulebook_calendar_and_cache_and_cli_questions(
    tmp_path: Path,
) -> None:
    from zaic_2026_datamate.constants import DEFAULT_PROFILE_CACHE_DIR
    from zaic_2026_datamate.ingestion import resolve_split_paths
    from zaic_2026_datamate.sql_generation.cli import build_parser

    # Build a synthetic parent split ("eval_base") and questions-only subset ("eval_base_sub")
    parent_split = tmp_path / "eval_base"
    (parent_split / "data" / "biz_001").mkdir(parents=True)
    (parent_split / "rulebook.md").write_text("# Parent Rulebook", encoding="utf-8")
    (parent_split / "calendar.csv").write_text("date\n2026-01-01\n", encoding="utf-8")

    subset_split = tmp_path / "eval_base_sub"
    subset_split.mkdir(parents=True)
    subset_questions = subset_split / "questions.jsonl"
    subset_questions.write_text(
        '{"id": "q1", "business_id": "biz_001", "question": "Test?", "as_of_date": "2026-01-01"}\n',
        encoding="utf-8",
    )

    resolved = resolve_split_paths(subset_split, require_questions=True)
    assert resolved["split_dir"] == subset_split.resolve()
    assert resolved["data_dir"] == (parent_split / "data").resolve()
    assert resolved["rulebook_path"] == (parent_split / "rulebook.md").resolve()
    assert resolved["calendar_path"] == (parent_split / "calendar.csv").resolve()
    assert resolved["questions_path"] == subset_questions.resolve()

    pipeline_sub = SQLGenerationPipeline.from_split(subset_split)
    assert pipeline_sub.data_dir == (parent_split / "data").resolve()
    assert pipeline_sub.rulebook_path == (parent_split / "rulebook.md").resolve()
    assert pipeline_sub.calendar_path == (parent_split / "calendar.csv").resolve()
    assert pipeline_sub.questions_path == subset_questions.resolve()
    assert pipeline_sub.cache_base_dir == (DEFAULT_PROFILE_CACHE_DIR / "eval_base").resolve()

    # Explicit --questions override works even when parent_split has no questions.jsonl
    custom_q = tmp_path / "custom_questions.jsonl"
    custom_q.write_text(
        '{"id": "q2", "business_id": "biz_001", "question": "Custom?", "as_of_date": "2026-01-01"}\n',
        encoding="utf-8",
    )
    pipeline_override = SQLGenerationPipeline.from_split(
        parent_split,
        questions_path=custom_q,
    )
    assert pipeline_override.questions_path == custom_q.resolve()
    assert pipeline_override.data_dir == (parent_split / "data").resolve()

    args = build_parser().parse_args([
        "--split",
        str(parent_split),
        "--questions",
        str(custom_q),
        "--limit",
        "10",
    ])
    assert args.questions == custom_q
    assert args.use_structured_grammar is True

    ab_args = build_parser().parse_args([
        "--split",
        str(parent_split),
        "--no-structured-grammar",
    ])
    assert ab_args.use_structured_grammar is False

    pipeline_ab = SQLGenerationPipeline.from_split(
        parent_split,
        questions_path=custom_q,
        use_structured_grammar=ab_args.use_structured_grammar,
    )
    assert pipeline_ab.use_structured_grammar is False
    assert args.limit == 10


def test_cli_seed_override_propagates_to_pipeline_and_generator(tmp_path: Path) -> None:
    from zaic_2026_datamate.constants import DEFAULT_SEED
    from zaic_2026_datamate.sql_generation.cli import build_parser

    default_args = build_parser().parse_args([])
    assert default_args.seed == DEFAULT_SEED

    custom_args = build_parser().parse_args(["--seed", "1234"])
    assert custom_args.seed == 1234

    split_dir = tmp_path / "split_seed"
    (split_dir / "data" / "biz_001").mkdir(parents=True)
    (split_dir / "questions.jsonl").write_text(
        '{"id": "q1", "business_id": "biz_001", "question": "Test?", "as_of_date": "2026-01-01"}\n',
        encoding="utf-8",
    )
    pipeline = SQLGenerationPipeline.from_split(split_dir, seed=custom_args.seed)
    assert pipeline.seed == 1234

    db_path = _build_test_db(tmp_path / "test.db")
    engine = ScriptedLLMEngine([
        ['TYPE: number\n```sql\nSELECT BAD_COL FROM "Sales";\n```'],
        ['TYPE: number\n```sql\nSELECT SUM("revenue") FROM "Sales";\n```'],
    ])
    generator = SQLGenerator(
        llm_engine=engine,
        max_retries=1,
        seed=1234,
        num_candidates=1,
    )
    results = generator.generate_batch(
        questions=[
            QuestionItem(
                id="q1",
                business_id="biz_001",
                question="Tổng doanh thu?",
                as_of_date="2026-03-31",
            )
        ],
        linking_results=[
            SchemaLinkingResult(
                final_linked_schema={'"Sales"."revenue"'},
                canonical_schema={"Sales.revenue"},
            )
        ],
        processed_metadata=_sample_meta(),
        db_path=db_path,
    )
    assert len(results) == 1
    assert [call["seed"] for call in engine.calls] == [1234, 1235]


def test_cli_linear_backend_override_propagates_to_vllm_engine(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    import sys
    import types

    from zaic_2026_datamate.profiling.profile_summarizer import create_engine
    from zaic_2026_datamate.sql_generation.cli import build_parser

    default_args = build_parser().parse_args([])
    assert default_args.linear_backend is None

    custom_args = build_parser().parse_args(["--linear-backend", "marlin"])
    assert custom_args.linear_backend == "marlin"

    split_dir = tmp_path / "split_lb"
    (split_dir / "data" / "biz_001").mkdir(parents=True)
    (split_dir / "questions.jsonl").write_text(
        '{"id": "q1", "business_id": "biz_001", "question": "Test?", "as_of_date": "2026-01-01"}\n',
        encoding="utf-8",
    )
    pipeline = SQLGenerationPipeline.from_split(
        split_dir,
        linear_backend=custom_args.linear_backend,
    )
    assert pipeline.linear_backend == "marlin"

    captured_llm_kwargs: list[dict[str, Any]] = []

    class FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            captured_llm_kwargs.append(kwargs)

    fake_vllm = types.SimpleNamespace(LLM=FakeLLM)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    create_engine(mode="sql_gen", linear_backend=None)
    assert "linear_backend" not in captured_llm_kwargs[-1]

    pipeline._ensure_llm_engine()
    assert captured_llm_kwargs[-1]["linear_backend"] == "marlin"


def test_sql_generator_self_consistency_7_candidates_seeds_and_abstain(
    tmp_path: Path,
) -> None:
    db_path = _build_test_db(tmp_path / "sc.db")
    meta = _sample_meta()

    questions = [
        QuestionItem("q_consensus", "biz_1", "Doanh thu hoàn thành?", "2026-03-31"),
        QuestionItem("q_low_conf", "biz_1", "Doanh thu mơ hồ?", "2026-03-31"),
    ]
    link_results = [
        SchemaLinkingResult(
            final_linked_schema={'"Sales"."revenue"', '"Sales"."status"'},
            canonical_schema={"Sales.revenue", "Sales.status"},
        )
        for _ in questions
    ]

    ok_200k = (
        'Suy luận</think>\nTYPE: number\n'
        '```sql\nSELECT SUM("revenue") FROM "Sales" WHERE "status" = \'Hoàn thành\'\n```'
    )
    ok_250k = (
        'Suy luận</think>\nTYPE: number\n'
        '```sql\nSELECT SUM("revenue") FROM "Sales"\n```'
    )
    ok_120k = (
        'Suy luận</think>\nTYPE: number\n'
        '```sql\nSELECT MAX("revenue") FROM "Sales"\n```'
    )
    bad_col = (
        'Sai cột</think>\nTYPE: number\n'
        '```sql\nSELECT SUM("bad_col") FROM "Sales"\n```'
    )

    # Wave 0 (2 questions x 7 candidates = 14 contiguous slots):
    # - q_consensus: 3x 200k, 1x bad_col (will repair to 200k on wave 1 -> 4/7), 2x 250k, 1x 120k
    # - q_low_conf:  3x 200k, 2x 250k, 2x 120k -> max 3/7 <= 0.5 -> abstain
    wave0 = [
        ok_200k,
        bad_col,
        ok_200k,
        ok_250k,
        ok_200k,
        ok_250k,
        ok_120k,
        ok_200k,
        ok_200k,
        ok_200k,
        ok_250k,
        ok_250k,
        ok_120k,
        ok_120k,
    ]
    # Wave 1: ONLY slot 1 (q_consensus, candidate 1) retries with seed 42 + 1*7 + 1 = 50
    wave1 = [ok_200k]

    fake_llm = ScriptedLLMEngine([wave0, wave1])
    generator = SQLGenerator(llm_engine=fake_llm, max_retries=1)
    assert generator.num_candidates == 7
    assert generator.abstain_threshold == 0.5

    results = generator.generate_batch(
        questions=questions,
        linking_results=link_results,
        processed_metadata=meta,
        db_path=db_path,
    )

    assert len(fake_llm.calls) == 2
    assert fake_llm.calls[0]["seed"] == [
        42, 43, 44, 45, 46, 47, 48,
        42, 43, 44, 45, 46, 47, 48,
    ]
    assert fake_llm.calls[1]["seed"] == [50]

    # Contiguous prompt grouping: first 7 prompts identical (q0), next 7 identical (q1)
    wave0_prompts = fake_llm.calls[0]["prompts"]
    assert all(p == wave0_prompts[0] for p in wave0_prompts[:7])
    assert all(p == wave0_prompts[7] for p in wave0_prompts[7:])

    # q_consensus reaches 4/7 -> answers 200000
    r_ok = results[0]
    assert r_ok.abstain_triggered is False
    assert r_ok.llm_calls == 8
    assert r_ok.self_consistency is not None
    assert r_ok.self_consistency.decision == "answer"
    assert r_ok.self_consistency.final_type == "number"
    assert r_ok.self_consistency.final_answer == 200000
    assert r_ok.self_consistency.selected_candidate_index == 0
    assert abs(r_ok.self_consistency.confidence_p - 4 / 7) < 1e-9
    assert abs(r_ok.self_consistency.expected_pa - 1 / 7) < 1e-9

    # q_low_conf has max 3/7 -> abstains
    r_abs = results[1]
    assert r_abs.abstain_triggered is True
    assert r_abs.llm_calls == 7
    assert r_abs.self_consistency is not None
    assert r_abs.self_consistency.decision == "abstain"
    assert r_abs.self_consistency.final_type == "abstain"
    assert "self_consistency_low_confidence_3_of_7" in (r_abs.abstain_reason or "")
    assert r_abs.self_consistency.expected_pa == 0.0


def test_pipeline_and_cli_self_consistency_defaults_and_trace_log(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    from zaic_2026_datamate.constants import (
        DEFAULT_SQL_ABSTAIN_THRESHOLD,
        DEFAULT_SQL_NUM_CANDIDATES,
    )
    from zaic_2026_datamate.sql_generation.cli import build_parser

    default_args = build_parser().parse_args([])
    assert default_args.num_candidates == DEFAULT_SQL_NUM_CANDIDATES == 7
    assert default_args.abstain_threshold == DEFAULT_SQL_ABSTAIN_THRESHOLD == 0.5

    custom_args = build_parser().parse_args([
        "--num-candidates",
        "5",
        "--abstain-threshold",
        "0.6",
    ])
    assert custom_args.num_candidates == 5
    assert custom_args.abstain_threshold == 0.6

    data_dir = tmp_path / "data"
    biz_dir = data_dir / "biz_001"
    biz_dir.mkdir(parents=True)
    (biz_dir / "README.md").write_text("## Quy Ước\nOK", encoding="utf-8")
    rulebook_path = tmp_path / "rulebook.md"
    rulebook_path.write_text("# Rulebook", encoding="utf-8")
    db_path = _build_test_db(tmp_path / "biz_001.db")

    class _FakeVec:
        _embedder = object()

    class _FakeOrch:
        def __init__(self, **kwargs: Any) -> None:
            self.cache_dir = Path(kwargs["cache_dir"])

        def has_valid_cache(self) -> bool:
            return True

        def __enter__(self) -> Self:
            return self

        def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
            return None

        def run_pipeline(self, force_rebuild: bool = False) -> dict[str, Any]:
            return {
                "metadata": _sample_meta(),
                "raw_profile": None,
                "value_indexer": None,
                "vector_indexer": _FakeVec(),
                "db_path": db_path,
                "cache_dir": self.cache_dir,
                "from_cache": True,
            }

    monkeypatch.setattr(
        "zaic_2026_datamate.sql_generation.pipeline.ProfilingOrchestrator",
        _FakeOrch,
    )
    monkeypatch.setattr(
        "zaic_2026_datamate.sql_generation.pipeline.TaskAlignedSchemaLinker.link_batch",
        lambda self, qs, **kwargs: [
            SchemaLinkingResult(
                final_linked_schema={'"Sales"."revenue"', '"Sales"."status"'},
                canonical_schema={"Sales.revenue", "Sales.status"},
            )
            for _ in qs
        ],
    )

    ok_200k = (
        'OK</think>\nTYPE: number\n'
        '```sql\nSELECT SUM("revenue") FROM "Sales" WHERE "status" = \'Hoàn thành\'\n```'
    )
    ok_250k = 'ALT</think>\nTYPE: number\n```sql\nSELECT SUM("revenue") FROM "Sales"\n```'

    # 5/7 agree on 200000 -> answer; 2/7 on 250000
    fake_llm = ScriptedLLMEngine([[ok_200k, ok_200k, ok_200k, ok_200k, ok_200k, ok_250k, ok_250k]])

    result_dir = tmp_path / "result_sc"
    pipeline = SQLGenerationPipeline(
        data_dir=data_dir,
        rulebook_path=rulebook_path,
        llm_engine=fake_llm,
        output_path=result_dir / "submission.jsonl",
        logs_dir=result_dir / "logs",
        cache_base_dir=tmp_path / "cache",
    )
    assert pipeline.num_candidates == 7
    assert pipeline.abstain_threshold == 0.5

    subs = pipeline.run(
        questions=[QuestionItem("q_sc_1", "biz_001", "Tổng doanh thu?", "2026-03-31")]
    )
    assert len(subs) == 1
    assert subs[0].to_submission_dict() == {
        "id": "q_sc_1",
        "type": "number",
        "answer": 200000,
    }

    log_data = json.loads((result_dir / "logs" / "q_sc_1.json").read_text(encoding="utf-8"))
    sc_log = log_data["sql_generation"]["self_consistency"]
    assert sc_log["decision"] == "answer"
    assert sc_log["seeds"] == [42, 43, 44, 45, 46, 47, 48]
    assert sc_log["num_candidates"] == 7
    assert sc_log["valid_candidates"] == 7
    assert abs(sc_log["confidence_p"] - round(5 / 7, 6)) < 1e-6
    assert abs(sc_log["expected_pa"] - round(2 * (5 / 7) - 1, 6)) < 1e-6
    assert len(sc_log["clusters"]) == 2
    assert sc_log["clusters"][0]["votes"] == 5
    assert len(sc_log["candidates"]) == 7


def test_sql_generator_recovers_from_deep_nesting_validation_error(
    tmp_path: Path,
) -> None:
    db_path = _build_test_db(tmp_path / "biz_deep.db")
    meta = _sample_meta()

    deep_expr = '"status"'
    for _ in range(50):
        deep_expr = f"REPLACE({deep_expr}, 'á', 'a')"

    wave0 = [
        f'Chuẩn hóa chuỗi</think>\nTYPE: number\nSELECT SUM("revenue") FROM "Sales" WHERE {deep_expr} = \'Hoan thanh\'',
    ]
    wave1 = [
        'Dùng giá trị chuẩn từ DDL</think>\nTYPE: number\nSELECT SUM("revenue") FROM "Sales" WHERE "status" = \'Hoàn thành\'',
    ]

    fake_llm = ScriptedLLMEngine([wave0, wave1])
    generator = SQLGenerator(llm_engine=fake_llm, max_retries=1, num_candidates=1)
    res = generator.generate_single(
        question_item=QuestionItem("q_deep", "biz_deep", "Tổng doanh thu?", "2026-03-31"),
        linking_result=SchemaLinkingResult(
            final_linked_schema={'"Sales"."revenue"', '"Sales"."status"'},
            canonical_schema={"Sales.revenue", "Sales.status"},
        ),
        processed_metadata=meta,
        db_path=db_path,
    )

    assert res.abstain_triggered is False
    assert res.retry_count == 1
    assert len(res.attempts) == 2
    assert any("lồng nhau quá sâu" in issue for issue in res.attempts[0].validation_issues)
    assert res.execution is not None
    assert res.execution.rows == [(200000.0,)]


def test_result_formatter_coerces_iso_date_and_month_from_string() -> None:
    formatter = ResultFormatter()

    t_date, a_date, _ = formatter.format_result(
        ExecutionResult(success=True, columns=["day"], rows=[("2025-11-15",)]),
        "string",
    )
    assert (t_date, a_date) == ("date", "2025-11-15")

    t_month, a_month, _ = formatter.format_result(
        ExecutionResult(success=True, columns=["month"], rows=[("2025-08",)]),
        "string",
    )
    assert (t_month, a_month) == ("date", "2025-08")

    # Invalid calendar dates must not be coerced to date
    t_invalid, a_invalid, _ = formatter.format_result(
        ExecutionResult(success=True, columns=["code"], rows=[("2025-02-30",)]),
        "string",
    )
    assert (t_invalid, a_invalid) == ("string", "2025-02-30")

    # Regular entity strings stay string
    t_str, a_str, _ = formatter.format_result(
        ExecutionResult(success=True, columns=["name"], rows=[("Sting dâu 330ml",)]),
        "string",
    )
    assert (t_str, a_str) == ("string", "Sting dâu 330ml")


def test_self_consistency_unifies_mixed_string_and_date_iso_candidates(
    tmp_path: Path,
) -> None:
    db_path = _build_test_db(tmp_path / "biz_date_sc.db")
    meta = _sample_meta()

    cand_date = 'Date</think>\nTYPE: date\n```sql\nSELECT \'2026-01-18\'\n```'
    cand_str = 'String</think>\nTYPE: string\n```sql\nSELECT \'2026-01-18\'\n```'

    # 3 date + 4 string would split without ResultFormatter coercion; with coercion all 7 merge
    fake_llm = ScriptedLLMEngine([
        [cand_date, cand_date, cand_date, cand_str, cand_str, cand_str, cand_str]
    ])
    generator = SQLGenerator(
        llm_engine=fake_llm,
        max_retries=0,
        num_candidates=7,
        abstain_threshold=0.5,
    )
    results = generator.generate_batch(
        questions=[QuestionItem("q_date_sc", "biz_date", "Ngày nào bán đắt nhất?", "2026-03-31")],
        linking_results=[
            SchemaLinkingResult(
                final_linked_schema={'"Sales"."revenue"', '"Sales"."status"'},
                canonical_schema={"Sales.revenue", "Sales.status"},
            )
        ],
        processed_metadata=meta,
        db_path=db_path,
    )
    assert len(results) == 1
    sc = results[0].self_consistency
    assert sc is not None
    assert sc.decision == "answer"
    assert sc.final_type == "date"
    assert sc.final_answer == "2026-01-18"
    assert len(sc.clusters) == 1
    assert sc.clusters[0].votes == 7


def test_sql_generator_isolates_per_question_and_slot_exceptions(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    db_path = _build_test_db(tmp_path / "biz_iso.db")
    meta = _sample_meta()

    ok_sql = 'OK</think>\nTYPE: number\n```sql\nSELECT SUM("revenue") FROM "Sales" WHERE "status" = \'Hoàn thành\'\n```'
    boom_sql = 'BOOM</think>\nTYPE: number\n```sql\nSELECT 1 AS "__TRIGGER_BOOM__"\n```'

    fake_llm = ScriptedLLMEngine([[boom_sql, ok_sql]])
    generator = SQLGenerator(llm_engine=fake_llm, max_retries=0, num_candidates=1)

    orig_validate = generator.validator.validate

    def _flaky_validate(sql: str) -> Any:
        if "__TRIGGER_BOOM__" in sql:
            raise RuntimeError("synthetic validator crash")
        return orig_validate(sql)

    monkeypatch.setattr(generator.validator, "validate", _flaky_validate)

    link_res = SchemaLinkingResult(
        final_linked_schema={'"Sales"."revenue"', '"Sales"."status"'},
        canonical_schema={"Sales.revenue", "Sales.status"},
    )
    results = generator.generate_batch(
        questions=[
            QuestionItem("q_boom", "biz_iso", "Câu lỗi?", "2026-03-31"),
            QuestionItem("q_ok", "biz_iso", "Tổng doanh thu?", "2026-03-31"),
        ],
        linking_results=[link_res, link_res],
        processed_metadata=meta,
        db_path=db_path,
    )
    assert len(results) == 2
    assert results[0].abstain_triggered is True
    assert results[0].abstain_reason == "candidate_exception:RuntimeError"
    assert results[1].abstain_triggered is False
    assert results[1].execution is not None
    assert results[1].execution.rows == [(200000.0,)]

