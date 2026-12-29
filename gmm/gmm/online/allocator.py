"""Component-agnostic expected-cost allocator with confidence-gated switching."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Tuple


class ExpectedCostAllocatorError(ValueError):
    pass


def _finite(name: str, value: Any, *, nonnegative: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ExpectedCostAllocatorError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or (nonnegative and result < 0.0):
        raise ExpectedCostAllocatorError(
            f"{name} must be finite"
            + (" and nonnegative" if nonnegative else "")
        )
    return result


@dataclass(frozen=True)
class ExpectedComponentCostQuote:
    component_instance_id: str
    source_budget_bytes: int
    target_budget_bytes: int
    service_mean_seconds: float | None
    service_uncertainty_seconds: float | None
    recovery_mean_seconds: float | None
    recovery_uncertainty_seconds: float | None
    transition_mean_seconds: float | None
    transition_uncertainty_seconds: float | None
    comparison_uncertainty_seconds: float | None
    semantic_epoch: int
    physical_epoch: str
    feasible: bool
    current_frontier_horizon_censored: bool | None = None
    minimum_service_budget_bytes: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.component_instance_id, str) or not self.component_instance_id:
            raise ExpectedCostAllocatorError("component id must be nonempty")
        for name, value in (
            ("source budget", self.source_budget_bytes),
            ("target budget", self.target_budget_bytes),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ExpectedCostAllocatorError(
                    f"{name} must be nonnegative"
                )
        values = (
            self.service_mean_seconds,
            self.service_uncertainty_seconds,
            self.recovery_mean_seconds,
            self.recovery_uncertainty_seconds,
            self.transition_mean_seconds,
            self.transition_uncertainty_seconds,
            self.comparison_uncertainty_seconds,
        )
        if any(value is None for value in values) and not all(
            value is None for value in values
        ):
            raise ExpectedCostAllocatorError(
                "expected cost fields must be jointly present or absent"
            )
        for value in values:
            if value is not None:
                _finite("expected cost field", value, nonnegative=True)
        if (
            not isinstance(self.semantic_epoch, int)
            or isinstance(self.semantic_epoch, bool)
            or self.semantic_epoch < 0
        ):
            raise ExpectedCostAllocatorError("semantic epoch is invalid")
        if not isinstance(self.physical_epoch, str) or not self.physical_epoch:
            raise ExpectedCostAllocatorError("physical epoch is empty")
        if self.current_frontier_horizon_censored not in {True, False, None}:
            raise ExpectedCostAllocatorError(
                "current-frontier censoring status is invalid"
            )
        if (
            not isinstance(self.minimum_service_budget_bytes, int)
            or isinstance(self.minimum_service_budget_bytes, bool)
            or self.minimum_service_budget_bytes < 0
        ):
            raise ExpectedCostAllocatorError(
                "minimum service budget must be nonnegative bytes"
            )
        if self.feasible and self.target_budget_bytes < self.minimum_service_budget_bytes:
            raise ExpectedCostAllocatorError(
                "a feasible quote is below its public service budget floor"
            )

    @property
    def available(self) -> bool:
        return self.service_mean_seconds is not None

    @property
    def expected_total_seconds(self) -> float | None:
        if not self.available:
            return None
        return sum(
            (
                float(self.service_mean_seconds),
                float(self.recovery_mean_seconds),
                float(self.transition_mean_seconds),
            )
        )

    @property
    def uncertainty_seconds(self) -> float | None:
        if not self.available:
            return None
        return math.sqrt(
            sum(
                value**2
                for value in (
                    float(self.service_uncertainty_seconds),
                    float(self.recovery_uncertainty_seconds),
                    float(self.transition_uncertainty_seconds),
                )
            )
        )

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.expected-component-cost-quote.v1",
            "component_instance_id": self.component_instance_id,
            "source_budget_bytes": self.source_budget_bytes,
            "target_budget_bytes": self.target_budget_bytes,
            "service_mean_seconds": self.service_mean_seconds,
            "service_uncertainty_seconds": self.service_uncertainty_seconds,
            "recovery_mean_seconds": self.recovery_mean_seconds,
            "recovery_uncertainty_seconds": self.recovery_uncertainty_seconds,
            "transition_mean_seconds": self.transition_mean_seconds,
            "transition_uncertainty_seconds": self.transition_uncertainty_seconds,
            "expected_total_seconds": self.expected_total_seconds,
            "uncertainty_seconds": self.uncertainty_seconds,
            "comparison_uncertainty_seconds": (
                self.comparison_uncertainty_seconds
            ),
            "available": self.available,
            "feasible": self.feasible,
            "semantic_epoch": self.semantic_epoch,
            "physical_epoch": self.physical_epoch,
            "current_frontier_horizon_censored": (
                self.current_frontier_horizon_censored
            ),
            "minimum_service_budget_bytes": self.minimum_service_budget_bytes,
            "native_component_state_exposed": False,
            "side_effects": False,
        }


@dataclass(frozen=True)
class ExpectedGlobalCostCandidate:
    candidate_id: str
    pool_budget_bytes: int
    reserve_bytes: int
    quotes: Tuple[ExpectedComponentCostQuote, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id:
            raise ExpectedCostAllocatorError("candidate id must be nonempty")
        if (
            not isinstance(self.pool_budget_bytes, int)
            or isinstance(self.pool_budget_bytes, bool)
            or self.pool_budget_bytes <= 0
        ):
            raise ExpectedCostAllocatorError("pool budget must be positive")
        if (
            not isinstance(self.reserve_bytes, int)
            or isinstance(self.reserve_bytes, bool)
            or self.reserve_bytes < 0
        ):
            raise ExpectedCostAllocatorError("reserve must be nonnegative")
        components = [item.component_instance_id for item in self.quotes]
        if not components or len(components) != len(set(components)):
            raise ExpectedCostAllocatorError(
                "candidate must quote every component once"
            )
        total = sum(item.target_budget_bytes for item in self.quotes) + self.reserve_bytes
        if total != self.pool_budget_bytes:
            raise ExpectedCostAllocatorError("candidate does not conserve bytes")


@dataclass(frozen=True)
class ExpectedCostAllocation:
    preferred_candidate_id: str
    authorized_candidate_id: str
    current_candidate_id: str
    expected_improvement_seconds: float
    required_improvement_seconds: float
    confidence_multiplier: float
    status: str
    scores: Tuple[Mapping[str, Any], ...]
    serialized_service_recovery: bool = False
    recovered_component_ids: Tuple[str, ...] = ()

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.expected-cost-allocation.v1",
            "objective": "MIN_EXPECTED_ROOT_FLOW_TIME_SECONDS",
            "uncertainty_role": "ACTION_CONFIDENCE_GATE_ONLY",
            "preferred_candidate_id": self.preferred_candidate_id,
            "authorized_candidate_id": self.authorized_candidate_id,
            "current_candidate_id": self.current_candidate_id,
            "expected_improvement_seconds": self.expected_improvement_seconds,
            "required_improvement_seconds": self.required_improvement_seconds,
            "confidence_multiplier": self.confidence_multiplier,
            "status": self.status,
            "scores": list(self.scores),
            "serialized_service_recovery": self.serialized_service_recovery,
            "recovered_component_ids": list(self.recovered_component_ids),
            "native_component_state_exposed": False,
            "actuation": None,
            "side_effects": False,
        }


def rank_expected_cost_candidates(
    candidates: Sequence[ExpectedGlobalCostCandidate],
    *,
    current_candidate_id: str,
    hysteresis_seconds: float = 0.0,
    confidence_multiplier: float = 1.0,
) -> ExpectedCostAllocation:
    """Rank by expected cost; use uncertainty only to authorize a switch."""

    hysteresis = _finite(
        "expected-cost hysteresis", hysteresis_seconds, nonnegative=True
    )
    multiplier = _finite(
        "confidence multiplier", confidence_multiplier, nonnegative=True
    )
    domain = tuple(candidates)
    ids = [item.candidate_id for item in domain]
    if not ids or len(ids) != len(set(ids)):
        raise ExpectedCostAllocatorError("candidate domain is empty or duplicated")
    if current_candidate_id not in ids:
        raise ExpectedCostAllocatorError("candidate domain omits current")
    component_domains = {
        tuple(sorted(item.component_instance_id for item in candidate.quotes))
        for candidate in domain
    }
    if len(component_domains) != 1:
        raise ExpectedCostAllocatorError("candidate component domains differ")
    pool_budgets = {candidate.pool_budget_bytes for candidate in domain}
    if len(pool_budgets) != 1:
        raise ExpectedCostAllocatorError("candidate pool budgets differ")
    by_component_cut_identity: dict[
        str, set[tuple[int, int, str]]
    ] = {}
    for candidate in domain:
        for quote in candidate.quotes:
            by_component_cut_identity.setdefault(
                quote.component_instance_id, set()
            ).add(
                (
                    quote.source_budget_bytes,
                    quote.semantic_epoch,
                    quote.physical_epoch,
                )
            )
    if any(
        len(identities) != 1
        for identities in by_component_cut_identity.values()
    ):
        raise ExpectedCostAllocatorError(
            "candidate quotes do not share one source budget and epoch cut"
        )
    # Semantic epochs are CMM-local clocks.  The per-component cut identity
    # check above already requires every candidate target for one component
    # to share its source/semantic/physical cut.  Requiring numerical equality
    # across components incorrectly couples independent lifecycle streams
    # (for example, a Qwen execution CMM and an IVF weight CMM).
    scores = []
    for candidate in domain:
        all_quotes_available = all(item.available for item in candidate.quotes)
        feasible_component_ids = tuple(
            sorted(
                item.component_instance_id
                for item in candidate.quotes
                if item.available and item.feasible
            )
        )
        admitted = bool(
            all_quotes_available
            and len(feasible_component_ids) == len(candidate.quotes)
        )
        movement_bytes = sum(
            abs(item.target_budget_bytes - item.source_budget_bytes)
            for item in candidate.quotes
        )
        total = (
            sum(float(item.expected_total_seconds) for item in candidate.quotes)
            if admitted
            else None
        )
        uncertainty = (
            math.sqrt(
                sum(float(item.uncertainty_seconds) ** 2 for item in candidate.quotes)
            )
            if admitted
            else None
        )
        comparison_uncertainty = (
            math.sqrt(
                sum(
                    float(item.comparison_uncertainty_seconds) ** 2
                    for item in candidate.quotes
                )
            )
            if admitted
            else None
        )
        scores.append(
            {
                "candidate_id": candidate.candidate_id,
                "expected_total_seconds": total,
                "uncertainty_seconds": uncertainty,
                "comparison_uncertainty_seconds": comparison_uncertainty,
                "movement_bytes": movement_bytes,
                "admitted": admitted,
                # A fixed-size pool can be smaller than the sum of concurrent
                # opaque service floors.  In that overload state, global
                # feasibility is impossible, but a candidate that makes at
                # least one component runnable is still a valid serialized
                # liveness recovery.  This remains component-neutral: only
                # public byte floors and feasibility bits cross the boundary.
                "all_quotes_available": all_quotes_available,
                "service_feasible_component_count": len(
                    feasible_component_ids
                ),
                "service_feasible_component_ids": list(
                    feasible_component_ids
                ),
                "aggregate_service_shortfall_bytes": sum(
                    max(
                        0,
                        int(item.minimum_service_budget_bytes)
                        - int(item.target_budget_bytes),
                    )
                    for item in candidate.quotes
                    if item.available
                ),
                "recovery_admitted": bool(
                    all_quotes_available and feasible_component_ids
                ),
            }
        )
    admitted = [item for item in scores if item["admitted"]]
    by_id = {item["candidate_id"]: item for item in admitted}
    if current_candidate_id not in by_id:
        score_by_id = {str(item["candidate_id"]): item for item in scores}
        current_score = score_by_id[current_candidate_id]
        # Missing expected-cost support is not evidence that the incumbent
        # cannot serve.  This commonly occurs for a few cuts immediately after
        # a safe budget transition while the CMM is collecting rate samples at
        # the new point.  Liveness recovery is authorized only from explicit,
        # available component feasibility bits; otherwise the model must warm
        # in place instead of moving memory again without a comparable
        # incumbent.
        if not bool(current_score["all_quotes_available"]):
            raise ExpectedCostAllocatorError(
                "current candidate expected cost is unavailable"
            )
        # Restoring service feasibility is a lexicographic invariant, not a
        # weighted performance preference.  Select the nearest public budget
        # vector that satisfies every component's opaque byte floor and
        # authorize it immediately; cost optimization resumes next epoch.
        if not admitted:
            # If no component can run at the incumbent, waiting for a vector
            # that satisfies every simultaneous floor deadlocks the whole
            # pool.  Select the nearest candidate that restores progress for
            # the largest number of components.  Once one component runs, its
            # dynamic floor can fall and ordinary global feasibility is
            # reconsidered on the next observation cut.
            serialized = [
                item
                for item in scores
                if item["recovery_admitted"]
                and int(item["service_feasible_component_count"])
                > int(current_score["service_feasible_component_count"])
            ]
            if not serialized:
                raise ExpectedCostAllocatorError(
                    "no candidate can restore current service feasibility"
                )
            best = min(
                serialized,
                key=lambda item: (
                    -int(item["service_feasible_component_count"]),
                    int(item["movement_bytes"]),
                    int(item["aggregate_service_shortfall_bytes"]),
                    item["candidate_id"],
                ),
            )
            return ExpectedCostAllocation(
                preferred_candidate_id=str(best["candidate_id"]),
                authorized_candidate_id=str(best["candidate_id"]),
                current_candidate_id=current_candidate_id,
                expected_improvement_seconds=0.0,
                required_improvement_seconds=0.0,
                confidence_multiplier=multiplier,
                status="SERVICE_FEASIBILITY_RECOVERY_REQUIRED",
                scores=tuple(scores),
                serialized_service_recovery=True,
                recovered_component_ids=tuple(
                    str(item)
                    for item in best["service_feasible_component_ids"]
                ),
            )
        best = min(
            admitted,
            key=lambda item: (
                int(item["movement_bytes"]),
                float(item["expected_total_seconds"]),
                item["candidate_id"],
            ),
        )
        return ExpectedCostAllocation(
            preferred_candidate_id=str(best["candidate_id"]),
            authorized_candidate_id=str(best["candidate_id"]),
            current_candidate_id=current_candidate_id,
            expected_improvement_seconds=0.0,
            required_improvement_seconds=0.0,
            confidence_multiplier=multiplier,
            status="SERVICE_FEASIBILITY_RECOVERY_REQUIRED",
            scores=tuple(scores),
        )
    best = min(
        admitted,
        key=lambda item: (
            float(item["expected_total_seconds"]),
            0 if item["candidate_id"] == current_candidate_id else 1,
            int(item["movement_bytes"]),
            item["candidate_id"],
        ),
    )
    current = by_id[current_candidate_id]
    improvement = float(current["expected_total_seconds"]) - float(
        best["expected_total_seconds"]
    )
    # Every target quote is paired with the declared source budget at the
    # same observation cut.  Common current-rate error cancels inside the CMM;
    # adding two absolute-cost uncertainties would count it twice.
    comparison_uncertainty = float(best["comparison_uncertainty_seconds"])
    required = hysteresis + multiplier * comparison_uncertainty
    authorize = (
        best["candidate_id"] != current_candidate_id and improvement > required
    )
    return ExpectedCostAllocation(
        preferred_candidate_id=str(best["candidate_id"]),
        authorized_candidate_id=(
            str(best["candidate_id"]) if authorize else current_candidate_id
        ),
        current_candidate_id=current_candidate_id,
        expected_improvement_seconds=improvement,
        required_improvement_seconds=required,
        confidence_multiplier=multiplier,
        status=(
            "EXPECTED_COST_SWITCH_AUTHORIZED"
            if authorize
            else "EXPECTED_COST_PREFERENCE_UNCERTAIN"
            if best["candidate_id"] != current_candidate_id
            else "EXPECTED_COST_HOLD"
        ),
        scores=tuple(scores),
    )
