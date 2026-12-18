"""Unit tests for self-consistency equivalence clustering and PA-optimal abstain policy."""

from __future__ import annotations

import math
from typing import Any

import pytest

from zaic_2026_datamate.sql_generation.models import (
    DataMateAnswerType,
    SQLGenerationResult,
)
from zaic_2026_datamate.sql_generation.self_consistency import (
    CandidateOutcome,
    answers_equivalent,
    compute_expected_pa,
    select_self_consistency_answer,
)


def _outcome(
    idx: int,
    answer_type: DataMateAnswerType,
    answer: Any = None,
    *,
    reason: str | None = None,
    retry_count: int = 0,
    seed: int | None = None,
    abstain_reason: str | None = None,
) -> CandidateOutcome:
    return CandidateOutcome(
        candidate_index=idx,
        seed=(42 + idx) if seed is None else seed,
        formatted_type=answer_type,
        formatted_answer=answer,
        formatted_reason=reason,
        generation=SQLGenerationResult(
            predicted_type=None if answer_type == "abstain" else answer_type,
            reason=reason,
            retry_count=retry_count,
            llm_calls=retry_count + 1,
            abstain_triggered=(answer_type == "abstain"),
            abstain_reason=abstain_reason,
        ),
    )


def test_answers_equivalent_across_all_datamate_types() -> None:
    # number: int vs float equal, large int exact, bool rejected
    assert answers_equivalent("number", 120000, "number", 120000.0)
    assert not answers_equivalent("number", 10**18 + 1, "number", 10**18 + 2)
    assert not answers_equivalent("number", True, "number", 1)
    assert not answers_equivalent("number", 100, "percent", 100)

    # percent: 2-decimal rounding and sign
    assert answers_equivalent("percent", 12.341, "percent", 12.344)
    assert not answers_equivalent("percent", -12.34, "percent", 12.34)

    # string: NFC, lowercase, punctuation/whitespace normalization
    assert answers_equivalent("string", "Cà phê sữa", "string", "cà-phê  sữa!")
    assert not answers_equivalent("string", "Cà phê sữa", "string", "Trà đào")

    # date: exact ISO match
    assert answers_equivalent("date", "2025-09", "date", "2025-09")
    assert not answers_equivalent("date", "2025-09", "date", "2025-09-01")

    # boolean: strict bool match
    assert answers_equivalent("boolean", True, "boolean", True)
    assert not answers_equivalent("boolean", True, "boolean", False)
    assert not answers_equivalent("boolean", True, "boolean", 1)

    # list: ordered, position-by-position
    assert answers_equivalent(
        "list",
        ["Cà phê sữa", "Bạc xỉu"],
        "list",
        ["cà-phê sữa", "bạc xỉu!"],
    )
    assert not answers_equivalent(
        "list",
        ["Cà phê sữa", "Bạc xỉu"],
        "list",
        ["Bạc xỉu", "Cà phê sữa"],
    )

    # table: row-order insensitive multiset + normalized column-name reordering
    tbl_a = {
        "columns": ["Tên món", "Doanh thu"],
        "rows": [["Cà phê sữa", 120000], ["Trà đào", 80000.0], [None, 0]],
    }
    tbl_b = {
        "columns": ["doanh_thu", "tên-món"],
        "rows": [[0.0, None], [80000, "trà đào"], [120000.0, "cà phê sữa"]],
    }
    assert answers_equivalent("table", tbl_a, "table", tbl_b)

    # table: positional match fallback when column aliases differ
    tbl_alias = {
        "columns": ["item", "rev"],
        "rows": [["Trà đào", 80000], [None, 0], ["Cà phê sữa", 120000]],
    }
    assert answers_equivalent("table", tbl_a, "table", tbl_alias)

    # table: duplicate row multiplicity must match
    tbl_dup1 = {
        "columns": ["x"],
        "rows": [["A"], ["A"], ["B"]],
    }
    tbl_dup2 = {
        "columns": ["x"],
        "rows": [["A"], ["B"], ["B"]],
    }
    assert not answers_equivalent("table", tbl_dup1, "table", tbl_dup2)

    # unanswerable always matches unanswerable; abstain never matches anything
    assert answers_equivalent("unanswerable", None, "unanswerable", None)
    assert not answers_equivalent("abstain", None, "abstain", None)


def test_optimal_abstain_policy_7_candidates_consensus_and_threshold() -> None:
    # 4/7 agree on "Cà phê sữa" (with casing variation), 3/7 disagree -> p = 4/7 > 0.5 -> ANSWER
    outcomes = [
        _outcome(0, "string", "trà đào"),
        _outcome(1, "string", "cà-phê sữa", retry_count=1),
        _outcome(2, "string", "Cà phê sữa", retry_count=0),
        _outcome(3, "string", "bạc xỉu"),
        _outcome(4, "string", "Cà Phê Sữa", retry_count=0),
        _outcome(5, "abstain", None, abstain_reason="sqlite_runtime_error"),
        _outcome(6, "string", "cà phê sữa", retry_count=2),
    ]
    decision = select_self_consistency_answer(outcomes)
    assert decision.decision == "answer"
    assert decision.final_type == "string"
    # Representative picks lowest retry_count (0), then lowest candidate_index (2)
    assert decision.selected_candidate_index == 2
    assert decision.final_answer == "Cà phê sữa"
    assert decision.seeds == [42, 43, 44, 45, 46, 47, 48]
    assert decision.valid_candidates == 6
    assert decision.abstain_candidates == 1
    assert math.isclose(decision.confidence_p, 4 / 7)
    assert math.isclose(decision.expected_pa, 2 * (4 / 7) - 1)
    assert "self_consistency_consensus_4_of_7" in decision.selection_reason

    # 3/7 vs 3/7 vs 1/7 -> p = 3/7 <= 0.5 -> ABSTAIN
    split_outcomes = [
        _outcome(0, "number", 100),
        _outcome(1, "number", 100),
        _outcome(2, "number", 100),
        _outcome(3, "number", 200),
        _outcome(4, "number", 200),
        _outcome(5, "number", 200),
        _outcome(6, "number", 300),
    ]
    split_dec = select_self_consistency_answer(split_outcomes)
    assert split_dec.decision == "abstain"
    assert split_dec.final_type == "abstain"
    assert split_dec.final_answer is None
    assert split_dec.selected_candidate_index is None
    assert math.isclose(split_dec.confidence_p, 3 / 7)
    assert split_dec.expected_pa == 0.0
    assert "self_consistency_low_confidence_3_of_7" in split_dec.selection_reason

    # 3/7 valid + 4/7 abstain -> denominator stays K=7 so p = 3/7 <= 0.5 -> ABSTAIN
    sparse_outcomes = [
        _outcome(0, "number", 500),
        _outcome(1, "number", 500),
        _outcome(2, "number", 500),
        _outcome(3, "abstain", None),
        _outcome(4, "abstain", None),
        _outcome(5, "abstain", None),
        _outcome(6, "abstain", None),
    ]
    sparse_dec = select_self_consistency_answer(sparse_outcomes)
    assert sparse_dec.decision == "abstain"
    assert sparse_dec.final_type == "abstain"
    assert sparse_dec.valid_candidates == 3
    assert sparse_dec.abstain_candidates == 4
    assert math.isclose(sparse_dec.confidence_p, 3 / 7)
    assert sparse_dec.expected_pa == 0.0

    # Aggregate E[PA] = (1/N) * sum(max(2*p_i - 1, 0))
    agg_epa = compute_expected_pa([decision, split_dec, sparse_dec])
    assert math.isclose(agg_epa, (1 / 7 + 0.0 + 0.0) / 3)


def test_unanswerable_all_abstain_exact_half_and_tie_edge_cases() -> None:
    # 4/7 unanswerable with varying reasons -> consensus unanswerable
    unans_outcomes = [
        _outcome(0, "unanswerable", None, reason=None, retry_count=0),
        _outcome(1, "unanswerable", None, reason="Thiếu cột giá vốn.", retry_count=0),
        _outcome(2, "number", 100),
        _outcome(3, "unanswerable", None, reason="Không có dữ liệu chi phí.", retry_count=1),
        _outcome(4, "number", 200),
        _outcome(5, "unanswerable", None, reason="Thiếu bảng chi phí.", retry_count=0),
        _outcome(6, "abstain", None),
    ]
    unans_dec = select_self_consistency_answer(unans_outcomes)
    assert unans_dec.decision == "answer"
    assert unans_dec.final_type == "unanswerable"
    assert unans_dec.selected_candidate_index == 1
    assert unans_dec.final_reason == "Thiếu cột giá vốn."
    assert math.isclose(unans_dec.confidence_p, 4 / 7)

    # 7/7 abstain -> self_consistency_all_abstain
    all_abstain = [_outcome(i, "abstain", None) for i in range(7)]
    all_abs_dec = select_self_consistency_answer(all_abstain)
    assert all_abs_dec.decision == "abstain"
    assert all_abs_dec.selection_reason == "self_consistency_all_abstain"
    assert all_abs_dec.confidence_p == 0.0
    assert all_abs_dec.expected_pa == 0.0

    # Strict inequality p_i > 0.5: 3/6 == 0.5 must ABSTAIN
    half_outcomes = [_outcome(i, "number", 10 if i < 3 else 20) for i in range(6)]
    half_dec = select_self_consistency_answer(half_outcomes, abstain_threshold=0.5)
    assert half_dec.decision == "abstain"
    assert math.isclose(half_dec.confidence_p, 0.5)
    assert half_dec.expected_pa == 0.0

    # Top-cluster tie when threshold < 0.5 must still abstain safely
    tie_dec = select_self_consistency_answer(half_outcomes, abstain_threshold=0.3)
    assert tie_dec.decision == "abstain"
    assert "self_consistency_tie_abstain" in tie_dec.selection_reason

    # Validation checks
    with pytest.raises(ValueError, match="non-empty"):
        select_self_consistency_answer([])
    with pytest.raises(ValueError, match="abstain_threshold"):
        select_self_consistency_answer(half_outcomes, abstain_threshold=1.0)
    assert compute_expected_pa([]) == 0.0
