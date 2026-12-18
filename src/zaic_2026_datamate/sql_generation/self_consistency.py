"""Self-consistency equivalence clustering and PA-optimal abstain policy."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from zaic_2026_datamate.constants import DEFAULT_SQL_ABSTAIN_THRESHOLD
from zaic_2026_datamate.sql_generation.models import (
    DataMateAnswerType,
    SQLGenerationResult,
)
from zaic_2026_datamate.sql_generation.result_formatter import normalize_contract_string

SelfConsistencyAction = Literal["answer", "abstain"]


def _is_valid_number(value: Any) -> bool:
    """Return True if value is a finite int or float (excluding bool)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _canonicalize_cell(value: Any) -> tuple[str, Any]:
    """Convert a formatted scalar cell into a hashable, type-tagged canonical key."""
    if value is None:
        return ("none", None)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return ("nonfinite", str(value))
        if value == 0.0:
            return ("int", 0)
        if value.is_integer():
            return ("int", int(value))
        rounded = round(value, 2)
        if rounded == 0.0:
            return ("int", 0)
        return ("int", int(rounded)) if rounded.is_integer() else ("float", rounded)
    if isinstance(value, str):
        return ("str", normalize_contract_string(value))
    return ("other", str(value))


def _match_number(a: Any, b: Any) -> bool:
    """Exact numeric match preserving large integer precision and rejecting booleans."""
    if not (_is_valid_number(a) and _is_valid_number(b)):
        return False
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-9)


def _match_percent(a: Any, b: Any) -> bool:
    """Exact percentage match after rounding to 2 decimal places with sign preserved."""
    if not (_is_valid_number(a) and _is_valid_number(b)):
        return False
    return round(float(a), 2) == round(float(b), 2)


def _match_list(a: Any, b: Any) -> bool:
    """Ordered, position-by-position list equivalence."""
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b):
        return False
    for item_a, item_b in zip(a, b, strict=True):
        if isinstance(item_a, bool) or isinstance(item_b, bool):
            if not (isinstance(item_a, bool) and isinstance(item_b, bool) and item_a is item_b):
                return False
        elif _is_valid_number(item_a) and _is_valid_number(item_b):
            if not _match_number(item_a, item_b):
                return False
        elif isinstance(item_a, str) and isinstance(item_b, str):
            if normalize_contract_string(item_a) != normalize_contract_string(item_b):
                return False
        elif _canonicalize_cell(item_a) != _canonicalize_cell(item_b):
            return False
    return True


def _match_table(a: Any, b: Any) -> bool:
    """Table equivalence by normalized column names (or position) and row multiset."""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    cols_a = a.get("columns")
    rows_a = a.get("rows")
    cols_b = b.get("columns")
    rows_b = b.get("rows")

    if not (
        isinstance(cols_a, list)
        and isinstance(rows_a, list)
        and isinstance(cols_b, list)
        and isinstance(rows_b, list)
    ):
        return False
    if len(cols_a) != len(cols_b) or len(rows_a) != len(rows_b):
        return False

    n_cols = len(cols_a)
    if not all(isinstance(c, str) for c in cols_a) or not all(
        isinstance(c, str) for c in cols_b
    ):
        return False
    if not all(isinstance(r, list) and len(r) == n_cols for r in rows_a):
        return False
    if not all(isinstance(r, list) and len(r) == n_cols for r in rows_b):
        return False

    norm_cols_a = [normalize_contract_string(c) for c in cols_a]
    norm_cols_b = [normalize_contract_string(c) for c in cols_b]

    if (
        len(set(norm_cols_a)) == n_cols
        and len(set(norm_cols_b)) == n_cols
        and set(norm_cols_a) == set(norm_cols_b)
    ):
        b_col_index = {name: idx for idx, name in enumerate(norm_cols_b)}
        col_order = [b_col_index[name] for name in norm_cols_a]
    else:
        col_order = list(range(n_cols))

    counter_a = Counter(
        tuple(_canonicalize_cell(cell) for cell in row)
        for row in rows_a
    )
    counter_b = Counter(
        tuple(_canonicalize_cell(row[idx]) for idx in col_order)
        for row in rows_b
    )
    return counter_a == counter_b


def answers_equivalent(
    type_a: str,
    ans_a: Any,
    type_b: str,
    ans_b: Any,
) -> bool:
    """Check whether two formatted DataMate candidate answers are contract-equivalent."""
    if type_a != type_b or type_a == "abstain":
        return False
    if type_a == "unanswerable":
        return True
    if type_a == "number":
        return _match_number(ans_a, ans_b)
    if type_a == "percent":
        return _match_percent(ans_a, ans_b)
    if type_a == "string":
        return (
            isinstance(ans_a, str)
            and isinstance(ans_b, str)
            and normalize_contract_string(ans_a) == normalize_contract_string(ans_b)
        )
    if type_a == "date":
        return isinstance(ans_a, str) and isinstance(ans_b, str) and ans_a == ans_b
    if type_a == "boolean":
        return isinstance(ans_a, bool) and isinstance(ans_b, bool) and ans_a is ans_b
    if type_a == "list":
        return _match_list(ans_a, ans_b)
    if type_a == "table":
        return _match_table(ans_a, ans_b)
    return False


@dataclass
class CandidateOutcome:
    """Single formatted candidate result participating in self-consistency voting."""

    candidate_index: int
    seed: int
    formatted_type: DataMateAnswerType
    formatted_answer: Any
    formatted_reason: str | None
    generation: SQLGenerationResult

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate summary and attempts to a JSON-safe dictionary."""
        return {
            "candidate_index": self.candidate_index,
            "seed": self.seed,
            "formatted_type": self.formatted_type,
            "formatted_answer": self.formatted_answer,
            "formatted_reason": self.formatted_reason,
            "predicted_type": self.generation.predicted_type,
            "final_sql": self.generation.final_sql,
            "retry_count": self.generation.retry_count,
            "llm_calls": self.generation.llm_calls,
            "abstain_triggered": self.generation.abstain_triggered,
            "abstain_reason": self.generation.abstain_reason,
            "attempts": [attempt.to_dict() for attempt in self.generation.attempts],
        }


@dataclass
class VoteCluster:
    """Equivalence cluster aggregating matching non-abstain candidate answers."""

    cluster_index: int
    answer_type: DataMateAnswerType
    representative_answer: Any
    representative_reason: str | None
    representative_candidate_index: int
    votes: int
    probability: float
    candidate_indices: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize cluster vote statistics to a JSON-safe dictionary."""
        return {
            "cluster_index": self.cluster_index,
            "type": self.answer_type,
            "answer": self.representative_answer,
            "reason": self.representative_reason,
            "representative_candidate_index": self.representative_candidate_index,
            "votes": self.votes,
            "probability": round(self.probability, 6),
            "candidate_indices": list(self.candidate_indices),
        }


@dataclass
class SelfConsistencyDecision:
    """Final self-consistency voting outcome and PA-optimal abstain decision."""

    final_type: DataMateAnswerType
    final_answer: Any
    final_reason: str | None
    selected_candidate_index: int | None
    confidence_p: float
    expected_pa: float
    abstain_threshold: float
    decision: SelfConsistencyAction
    selection_reason: str
    num_candidates: int
    valid_candidates: int
    abstain_candidates: int
    seeds: list[int] = field(default_factory=list)
    clusters: list[VoteCluster] = field(default_factory=list)
    candidates: list[CandidateOutcome] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize full self-consistency decision telemetry for trace logs."""
        return {
            "decision": self.decision,
            "final_type": self.final_type,
            "final_answer": self.final_answer,
            "final_reason": self.final_reason,
            "selected_candidate_index": self.selected_candidate_index,
            "confidence_p": round(self.confidence_p, 6),
            "expected_pa": round(self.expected_pa, 6),
            "abstain_threshold": self.abstain_threshold,
            "selection_reason": self.selection_reason,
            "num_candidates": self.num_candidates,
            "valid_candidates": self.valid_candidates,
            "abstain_candidates": self.abstain_candidates,
            "seeds": list(self.seeds),
            "clusters": [cluster.to_dict() for cluster in self.clusters],
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }


def _select_cluster_representative(members: list[CandidateOutcome]) -> CandidateOutcome:
    """Pick the deterministic representative candidate from an equivalence cluster."""
    return min(
        members,
        key=lambda cand: (
            cand.generation.retry_count,
            0
            if (
                cand.formatted_type == "unanswerable"
                and isinstance(cand.formatted_reason, str)
                and bool(cand.formatted_reason.strip())
            )
            else 1,
            cand.candidate_index,
        ),
    )


def select_self_consistency_answer(
    candidates: Sequence[CandidateOutcome],
    *,
    abstain_threshold: float = DEFAULT_SQL_ABSTAIN_THRESHOLD,
) -> SelfConsistencyDecision:
    """Aggregate candidate answers via equivalence voting and apply optimal abstain policy.

    Under Penalized Accuracy (+1 correct, 0 abstain, -1 wrong), answering with
    estimated correctness probability ``p_i`` yields expected score ``2 * p_i - 1``,
    so the optimal policy answers if and only if ``p_i > abstain_threshold`` (default 0.5),
    with ``p_i = top_votes / num_candidates`` (keeping failed/abstain candidates in the
    denominator so failures reduce confidence).
    """
    if not candidates:
        raise ValueError("candidates must be non-empty.")
    threshold = float(abstain_threshold)
    if not (0.0 <= threshold < 1.0):
        raise ValueError(
            f"abstain_threshold must lie in [0.0, 1.0), got {abstain_threshold!r}."
        )

    candidate_list = list(candidates)
    num_candidates = len(candidate_list)
    seeds = [cand.seed for cand in candidate_list]

    valid_outcomes = [
        cand for cand in candidate_list if cand.formatted_type != "abstain"
    ]
    valid_count = len(valid_outcomes)
    abstain_count = num_candidates - valid_count

    if not valid_outcomes:
        fallback_reason = (
            candidate_list[0].generation.abstain_reason or "formatter_abstain_guardrail"
            if num_candidates == 1
            else "self_consistency_all_abstain"
        )
        return SelfConsistencyDecision(
            final_type="abstain",
            final_answer=None,
            final_reason=None,
            selected_candidate_index=None,
            confidence_p=0.0,
            expected_pa=0.0,
            abstain_threshold=threshold,
            decision="abstain",
            selection_reason=fallback_reason,
            num_candidates=num_candidates,
            valid_candidates=0,
            abstain_candidates=abstain_count,
            seeds=seeds,
            clusters=[],
            candidates=candidate_list,
        )

    raw_clusters: list[list[CandidateOutcome]] = []
    for outcome in valid_outcomes:
        matched_cluster: list[CandidateOutcome] | None = None
        for cluster_members in raw_clusters:
            anchor = cluster_members[0]
            if answers_equivalent(
                outcome.formatted_type,
                outcome.formatted_answer,
                anchor.formatted_type,
                anchor.formatted_answer,
            ):
                matched_cluster = cluster_members
                break
        if matched_cluster is not None:
            matched_cluster.append(outcome)
        else:
            raw_clusters.append([outcome])

    ranked_raw: list[tuple[list[CandidateOutcome], CandidateOutcome]] = [
        (members, _select_cluster_representative(members))
        for members in raw_clusters
    ]
    ranked_raw.sort(
        key=lambda item: (
            -len(item[0]),
            min(m.generation.retry_count for m in item[0]),
            item[1].candidate_index,
        )
    )

    clusters: list[VoteCluster] = [
        VoteCluster(
            cluster_index=idx,
            answer_type=rep.formatted_type,
            representative_answer=rep.formatted_answer,
            representative_reason=rep.formatted_reason,
            representative_candidate_index=rep.candidate_index,
            votes=len(members),
            probability=len(members) / num_candidates,
            candidate_indices=[m.candidate_index for m in members],
        )
        for idx, (members, rep) in enumerate(ranked_raw)
    ]

    top_cluster = clusters[0]
    top_rep = ranked_raw[0][1]
    confidence_p = top_cluster.probability
    expected_pa = max(2.0 * confidence_p - 1.0, 0.0)

    exceeds_threshold = (
        confidence_p > threshold
        and not math.isclose(confidence_p, threshold, rel_tol=0.0, abs_tol=1e-12)
    )
    has_top_tie = len(clusters) > 1 and clusters[1].votes == top_cluster.votes

    if exceeds_threshold and not has_top_tie:
        if num_candidates == 1:
            if top_cluster.answer_type == "unanswerable":
                sel_reason = "model_declared_unanswerable"
            else:
                sel_reason = f"sql_execution_ok_wave_{top_rep.generation.retry_count}"
        else:
            sel_reason = (
                f"self_consistency_consensus_{top_cluster.votes}_of_{num_candidates}"
                f"_p_{confidence_p:.4f}"
            )
        return SelfConsistencyDecision(
            final_type=top_cluster.answer_type,
            final_answer=top_cluster.representative_answer,
            final_reason=top_cluster.representative_reason,
            selected_candidate_index=top_cluster.representative_candidate_index,
            confidence_p=confidence_p,
            expected_pa=expected_pa,
            abstain_threshold=threshold,
            decision="answer",
            selection_reason=sel_reason,
            num_candidates=num_candidates,
            valid_candidates=valid_count,
            abstain_candidates=abstain_count,
            seeds=seeds,
            clusters=clusters,
            candidates=candidate_list,
        )

    if has_top_tie and exceeds_threshold:
        abstain_reason = (
            f"self_consistency_tie_abstain_{top_cluster.votes}_of_{num_candidates}"
            f"_p_{confidence_p:.4f}"
        )
    else:
        abstain_reason = (
            f"self_consistency_low_confidence_{top_cluster.votes}_of_{num_candidates}"
            f"_p_{confidence_p:.4f}"
        )

    return SelfConsistencyDecision(
        final_type="abstain",
        final_answer=None,
        final_reason=None,
        selected_candidate_index=None,
        confidence_p=confidence_p,
        expected_pa=expected_pa,
        abstain_threshold=threshold,
        decision="abstain",
        selection_reason=abstain_reason,
        num_candidates=num_candidates,
        valid_candidates=valid_count,
        abstain_candidates=abstain_count,
        seeds=seeds,
        clusters=clusters,
        candidates=candidate_list,
    )


def compute_expected_pa(decisions: Sequence[SelfConsistencyDecision]) -> float:
    """Compute aggregate E[PA] = (1/N) * sum(max(2 * p_i - 1, 0)) over a batch."""
    if not decisions:
        return 0.0
    return sum(max(2.0 * d.confidence_p - 1.0, 0.0) for d in decisions) / len(decisions)


__all__ = [
    "CandidateOutcome",
    "SelfConsistencyAction",
    "SelfConsistencyDecision",
    "VoteCluster",
    "answers_equivalent",
    "compute_expected_pa",
    "select_self_consistency_answer",
]
