"""Component-opaque two-stage allocator for AMS continuation alternatives.

The first stage pays the ordinary OS/recovery/transition cost of a budget.
AME supplies a set of correlated next frontiers, never branch probabilities.
For each alternative the controller may reallocate once at the next cut.  The
terminal factor is worst-case *avoidable* delay (minimax regret), so an
intrinsically slower component cannot dominate merely because of its type.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from gmm.online.allocator import (
    ExpectedCostAllocation,
)


class MinimaxRecourseAllocatorError(ValueError):
    pass


_COST_TIE_ABS_SECONDS = 1e-9


def _nonnegative(name: str, value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise MinimaxRecourseAllocatorError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or result < 0.0:
        raise MinimaxRecourseAllocatorError(f"{name} must be finite and nonnegative")
    return result


@dataclass(frozen=True)
class OpaqueSuccessorServiceQuote:
    alternative_id: str
    candidate_id: str
    mean_seconds: float
    comparison_uncertainty_seconds: float

    def __post_init__(self) -> None:
        if not self.alternative_id or not self.candidate_id:
            raise MinimaxRecourseAllocatorError("successor quote identity is empty")
        _nonnegative("successor mean", self.mean_seconds)
        _nonnegative(
            "successor comparison uncertainty",
            self.comparison_uncertainty_seconds,
        )


@dataclass(frozen=True)
class OpaqueRecourseTransitionQuote:
    source_candidate_id: str
    target_candidate_id: str
    upper_seconds: float

    def __post_init__(self) -> None:
        if not self.source_candidate_id or not self.target_candidate_id:
            raise MinimaxRecourseAllocatorError("recourse transition identity is empty")
        _nonnegative("recourse transition upper", self.upper_seconds)


def rank_minimax_recourse_candidates(
    base: ExpectedCostAllocation,
    *,
    successor_quotes: Sequence[OpaqueSuccessorServiceQuote],
    transition_quotes: Sequence[OpaqueRecourseTransitionQuote],
) -> ExpectedCostAllocation:
    """Add a one-step minimax-regret terminal factor to a closed base cost.

    If AME has no successor alternatives, the exact base allocation object is
    returned.  No component type, page count, native cache state, or branch
    probability is accepted by this interface.
    """

    successors = tuple(successor_quotes)
    if not successors:
        return base
    base_scores = {str(row["candidate_id"]): dict(row) for row in base.scores}
    candidates = set(base_scores)
    if not candidates or base.current_candidate_id not in candidates:
        raise MinimaxRecourseAllocatorError("base candidate domain is invalid")
    if any(row.get("admitted") is not True for row in base_scores.values()):
        raise MinimaxRecourseAllocatorError(
            "recourse requires an admitted base candidate domain"
        )
    by_alternative: dict[str, dict[str, OpaqueSuccessorServiceQuote]] = {}
    for quote in successors:
        row = by_alternative.setdefault(quote.alternative_id, {})
        if quote.candidate_id in row:
            raise MinimaxRecourseAllocatorError("successor quote is duplicated")
        row[quote.candidate_id] = quote
    future_domains = {tuple(sorted(row)) for row in by_alternative.values()}
    if len(future_domains) != 1:
        raise MinimaxRecourseAllocatorError(
            "every successor alternative must cover one future candidate domain"
        )
    future_candidates = set(next(iter(future_domains)))
    if not candidates.issubset(future_candidates):
        raise MinimaxRecourseAllocatorError(
            "future recourse domain must include every current candidate"
        )
    transitions = {}
    for quote in transition_quotes:
        key = (quote.source_candidate_id, quote.target_candidate_id)
        if key in transitions:
            raise MinimaxRecourseAllocatorError(
                "recourse transition quote is duplicated"
            )
        if (
            quote.source_candidate_id not in candidates
            or quote.target_candidate_id not in future_candidates
        ):
            raise MinimaxRecourseAllocatorError(
                "recourse transition is outside the candidate domain"
            )
        transitions[key] = quote
    if any((candidate, candidate) not in transitions for candidate in candidates):
        raise MinimaxRecourseAllocatorError(
            "every candidate requires a zero-move recourse quote"
        )

    terminal = {}
    for source in sorted(candidates):
        alternative_rows = []
        for alternative, services in sorted(by_alternative.items()):
            baseline = min(
                services.values(),
                key=lambda item: (item.mean_seconds, item.candidate_id),
            )
            reachable = []
            for target, service in services.items():
                transition = transitions.get((source, target))
                if transition is None:
                    continue
                reachable.append(
                    (
                        service.mean_seconds + transition.upper_seconds,
                        target,
                        service,
                        transition,
                    )
                )
            if not reachable:
                raise MinimaxRecourseAllocatorError(
                    "a current candidate has no recourse action"
                )
            value, target, service, transition = min(
                reachable, key=lambda item: (item[0], item[1])
            )
            regret = max(0.0, value - baseline.mean_seconds)
            comparison_uncertainty = (
                0.0
                if target == baseline.candidate_id
                else math.sqrt(
                    service.comparison_uncertainty_seconds**2
                    + baseline.comparison_uncertainty_seconds**2
                )
            )
            alternative_rows.append(
                {
                    "alternative_id": alternative,
                    "regret_seconds": regret,
                    "recourse_candidate_id": target,
                    "transition_upper_seconds": transition.upper_seconds,
                    "comparison_uncertainty_seconds": comparison_uncertainty,
                }
            )
        worst = max(
            alternative_rows,
            key=lambda item: (
                float(item["regret_seconds"]),
                float(item["comparison_uncertainty_seconds"]),
                str(item["alternative_id"]),
            ),
        )
        terminal[source] = {
            "terminal_regret_seconds": float(worst["regret_seconds"]),
            "terminal_comparison_uncertainty_seconds": float(
                worst["comparison_uncertainty_seconds"]
            ),
            "worst_alternative_id": str(worst["alternative_id"]),
            "alternatives": alternative_rows,
        }

    scores = []
    for candidate, base_row in sorted(base_scores.items()):
        term = terminal[candidate]
        adjusted = float(base_row["expected_total_seconds"]) + float(
            term["terminal_regret_seconds"]
        )
        comparison_uncertainty = math.sqrt(
            float(base_row["comparison_uncertainty_seconds"]) ** 2
            + float(term["terminal_comparison_uncertainty_seconds"]) ** 2
        )
        scores.append(
            {
                **base_row,
                "base_expected_total_seconds": float(
                    base_row["expected_total_seconds"]
                ),
                "expected_total_seconds": adjusted,
                "comparison_uncertainty_seconds": comparison_uncertainty,
                **term,
            }
        )
    by_id = {str(row["candidate_id"]): row for row in scores}
    minimum_cost = min(float(row["expected_total_seconds"]) for row in scores)
    numerically_tied = [
        row
        for row in scores
        if math.isclose(
            float(row["expected_total_seconds"]),
            minimum_cost,
            rel_tol=1e-12,
            abs_tol=_COST_TIE_ABS_SECONDS,
        )
    ]
    preferred = min(
        numerically_tied,
        key=lambda row: (
            0 if row["candidate_id"] == base.current_candidate_id else 1,
            int(row["movement_bytes"]),
            str(row["candidate_id"]),
        ),
    )
    current = by_id[base.current_candidate_id]
    improvement = float(current["expected_total_seconds"]) - float(
        preferred["expected_total_seconds"]
    )
    if improvement <= _COST_TIE_ABS_SECONDS:
        improvement = 0.0
    terminal_current_uncertainty = float(
        current["terminal_comparison_uncertainty_seconds"]
    )
    required = math.sqrt(
        float(preferred["comparison_uncertainty_seconds"]) ** 2
        + terminal_current_uncertainty**2
    ) * float(base.confidence_multiplier)
    authorized = (
        str(preferred["candidate_id"])
        if improvement > max(required, _COST_TIE_ABS_SECONDS)
        else base.current_candidate_id
    )
    return ExpectedCostAllocation(
        preferred_candidate_id=str(preferred["candidate_id"]),
        authorized_candidate_id=authorized,
        current_candidate_id=base.current_candidate_id,
        expected_improvement_seconds=improvement,
        required_improvement_seconds=required,
        confidence_multiplier=base.confidence_multiplier,
        status=(
            "EXPECTED_COST_SWITCH_AUTHORIZED"
            if authorized != base.current_candidate_id
            else (
                "EXPECTED_COST_HOLD"
                if preferred["candidate_id"] == base.current_candidate_id
                else "EXPECTED_COST_PREFERENCE_UNCERTAIN"
            )
        ),
        scores=tuple(scores),
    )


def rank_minimax_immediate_frontier_candidates(
    base: ExpectedCostAllocation,
    *,
    successor_quotes: Sequence[OpaqueSuccessorServiceQuote],
) -> ExpectedCostAllocation:
    """Price an imminent successor that arrives before budget recourse.

    Agent continuations commonly materialize the next request much faster than
    a component can resize.  The budget selected now must therefore serve one
    STAY/RETURN successor before the controller can react.  For each semantic
    alternative, this factor charges only the avoidable service delay relative
    to that alternative's best frozen-lattice budget; alternatives remain a
    set and are never added or assigned probabilities.
    """

    successors = tuple(successor_quotes)
    if not successors:
        return base
    base_scores = {str(row["candidate_id"]): dict(row) for row in base.scores}
    candidates = set(base_scores)
    if not candidates or base.current_candidate_id not in candidates:
        raise MinimaxRecourseAllocatorError("base candidate domain is invalid")
    if any(row.get("admitted") is not True for row in base_scores.values()):
        raise MinimaxRecourseAllocatorError(
            "immediate frontier requires an admitted base candidate domain"
        )
    by_alternative: dict[str, dict[str, OpaqueSuccessorServiceQuote]] = {}
    for quote in successors:
        row = by_alternative.setdefault(quote.alternative_id, {})
        if quote.candidate_id in row:
            raise MinimaxRecourseAllocatorError("successor quote is duplicated")
        row[quote.candidate_id] = quote
    future_domains = {tuple(sorted(row)) for row in by_alternative.values()}
    if len(future_domains) != 1:
        raise MinimaxRecourseAllocatorError(
            "every successor alternative must cover one future candidate domain"
        )
    future_candidates = set(next(iter(future_domains)))
    if not candidates.issubset(future_candidates):
        raise MinimaxRecourseAllocatorError(
            "future frontier domain must include every current candidate"
        )

    terminal = {}
    for candidate in sorted(candidates):
        alternative_rows = []
        for alternative, services in sorted(by_alternative.items()):
            baseline = min(
                services.values(),
                key=lambda item: (item.mean_seconds, item.candidate_id),
            )
            service = services[candidate]
            regret = max(0.0, service.mean_seconds - baseline.mean_seconds)
            comparison_uncertainty = (
                0.0
                if candidate == baseline.candidate_id
                else math.sqrt(
                    service.comparison_uncertainty_seconds**2
                    + baseline.comparison_uncertainty_seconds**2
                )
            )
            alternative_rows.append(
                {
                    "alternative_id": alternative,
                    "regret_seconds": regret,
                    "alternative_best_candidate_id": baseline.candidate_id,
                    "comparison_uncertainty_seconds": comparison_uncertainty,
                }
            )
        worst = max(
            alternative_rows,
            key=lambda item: (
                float(item["regret_seconds"]),
                float(item["comparison_uncertainty_seconds"]),
                str(item["alternative_id"]),
            ),
        )
        terminal[candidate] = {
            "terminal_regret_seconds": float(worst["regret_seconds"]),
            "terminal_comparison_uncertainty_seconds": float(
                worst["comparison_uncertainty_seconds"]
            ),
            "worst_alternative_id": str(worst["alternative_id"]),
            "alternatives": alternative_rows,
        }

    scores = []
    for candidate, base_row in sorted(base_scores.items()):
        term = terminal[candidate]
        adjusted = float(base_row["expected_total_seconds"]) + float(
            term["terminal_regret_seconds"]
        )
        comparison_uncertainty = math.sqrt(
            float(base_row["comparison_uncertainty_seconds"]) ** 2
            + float(term["terminal_comparison_uncertainty_seconds"]) ** 2
        )
        scores.append(
            {
                **base_row,
                "base_expected_total_seconds": float(
                    base_row["expected_total_seconds"]
                ),
                "expected_total_seconds": adjusted,
                "comparison_uncertainty_seconds": comparison_uncertainty,
                **term,
            }
        )
    by_id = {str(row["candidate_id"]): row for row in scores}
    minimum_cost = min(float(row["expected_total_seconds"]) for row in scores)
    numerically_tied = [
        row
        for row in scores
        if math.isclose(
            float(row["expected_total_seconds"]),
            minimum_cost,
            rel_tol=1e-12,
            abs_tol=_COST_TIE_ABS_SECONDS,
        )
    ]
    preferred = min(
        numerically_tied,
        key=lambda row: (
            0 if row["candidate_id"] == base.current_candidate_id else 1,
            int(row["movement_bytes"]),
            str(row["candidate_id"]),
        ),
    )
    current = by_id[base.current_candidate_id]
    improvement = float(current["expected_total_seconds"]) - float(
        preferred["expected_total_seconds"]
    )
    if improvement <= _COST_TIE_ABS_SECONDS:
        improvement = 0.0
    required = math.sqrt(
        float(preferred["comparison_uncertainty_seconds"]) ** 2
        + float(current["terminal_comparison_uncertainty_seconds"]) ** 2
    ) * float(base.confidence_multiplier)
    authorized = (
        str(preferred["candidate_id"])
        if improvement > max(required, _COST_TIE_ABS_SECONDS)
        else base.current_candidate_id
    )
    return ExpectedCostAllocation(
        preferred_candidate_id=str(preferred["candidate_id"]),
        authorized_candidate_id=authorized,
        current_candidate_id=base.current_candidate_id,
        expected_improvement_seconds=improvement,
        required_improvement_seconds=required,
        confidence_multiplier=base.confidence_multiplier,
        status=(
            "EXPECTED_COST_SWITCH_AUTHORIZED"
            if authorized != base.current_candidate_id
            else (
                "EXPECTED_COST_HOLD"
                if preferred["candidate_id"] == base.current_candidate_id
                else "EXPECTED_COST_PREFERENCE_UNCERTAIN"
            )
        ),
        scores=tuple(scores),
    )
