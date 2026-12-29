"""Closed, component-neutral budget quote contract for the online GMM.

The global allocator in this module knows only byte budgets and bounded costs.
Component-private state is lowered by an adapter before a quote reaches this
boundary.  In particular, this module intentionally has no dependency on a
component implementation or CMM preview schema.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Tuple


class BudgetQuoteError(ValueError):
    """Raised when a public quote violates the component-opacity contract."""


OBJECTIVE_UNIT = "ROOT_FLOW_TIME_SECONDS"
LEGACY_REPLAY_UNIT = "ROOT_RESERVATION_WAVES"
_OBJECTIVE_UNITS = {OBJECTIVE_UNIT, LEGACY_REPLAY_UNIT}
FEASIBLE = "FEASIBLE"
INFEASIBLE = "INFEASIBLE"
UNKNOWN = "UNKNOWN"
EXACT = "EXACT"
BOUNDED = "BOUNDED"
ROBUST_DESCENT = "ROBUST_DESCENT"
AMBIGUOUS_MINIMUM_BYTE_PROBE = "AMBIGUOUS_MINIMUM_BYTE_PROBE"
ROBUST_OPPOSITION = "ROBUST_OPPOSITION"

_FEASIBILITY = {FEASIBLE, INFEASIBLE, UNKNOWN}
_EXACTNESS = {EXACT, BOUNDED, UNKNOWN}


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise BudgetQuoteError("quote payload must be finite canonical JSON") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BudgetQuoteError(f"{name} must be a nonempty string")
    return value


def _nonnegative_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise BudgetQuoteError(f"{name} must be a nonnegative integer")
    return value


def _finite(name: str, value: Any, *, nonnegative: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise BudgetQuoteError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or (nonnegative and result < 0.0):
        qualifier = " and nonnegative" if nonnegative else ""
        raise BudgetQuoteError(f"{name} must be finite{qualifier}")
    return result


def _sha256(name: str, value: Any) -> str:
    result = _text(name, value)
    if len(result) != 64 or any(ch not in "0123456789abcdef" for ch in result):
        raise BudgetQuoteError(f"{name} must be a lowercase SHA-256 digest")
    return result


def _closed_fields(name: str, value: Mapping[str, Any], expected: set[str]) -> None:
    if not isinstance(value, Mapping) or set(value) != expected:
        missing = sorted(expected - set(value)) if isinstance(value, Mapping) else []
        extra = sorted(set(value) - expected) if isinstance(value, Mapping) else []
        raise BudgetQuoteError(
            f"{name} fields do not match the closed schema; "
            f"missing={missing}, extra={extra}"
        )


@dataclass(frozen=True)
class ObjectiveInterval:
    """One conservative interval in the contract-wide objective unit."""

    lower: float
    upper: float
    unit: str = OBJECTIVE_UNIT

    def __post_init__(self) -> None:
        lower = _finite("interval lower", self.lower, nonnegative=True)
        upper = _finite("interval upper", self.upper, nonnegative=True)
        if lower > upper:
            raise BudgetQuoteError("objective interval is inverted")
        if self.unit not in _OBJECTIVE_UNITS:
            raise BudgetQuoteError(
                "budget quotes must use a declared component-neutral objective unit"
            )

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "lower": float(self.lower),
            "upper": float(self.upper),
            "unit": self.unit,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ObjectiveInterval":
        _closed_fields("objective interval", value, {"lower", "upper", "unit"})
        return cls(
            lower=value["lower"],
            upper=value["upper"],
            unit=value["unit"],
        )


@dataclass(frozen=True)
class ComponentBudgetQuote:
    """The complete public object visible to a component-agnostic GMM."""

    component_instance_id: str
    source_budget_bytes: int
    target_budget_bytes: int
    service_debt: ObjectiveInterval
    recovery_debt: ObjectiveInterval
    transition_cost: ObjectiveInterval
    feasibility: str
    exactness: str
    confidence: float
    semantic_epoch: int
    physical_epoch: str
    private_effect_set_digest: str
    side_effects: bool = False

    def __post_init__(self) -> None:
        _text("component_instance_id", self.component_instance_id)
        _nonnegative_int("source_budget_bytes", self.source_budget_bytes)
        _nonnegative_int("target_budget_bytes", self.target_budget_bytes)
        if self.feasibility not in _FEASIBILITY:
            raise BudgetQuoteError("unsupported feasibility")
        if self.exactness not in _EXACTNESS:
            raise BudgetQuoteError("unsupported exactness")
        confidence = _finite("confidence", self.confidence, nonnegative=True)
        if confidence > 1.0:
            raise BudgetQuoteError("confidence must lie in [0, 1]")
        _nonnegative_int("semantic_epoch", self.semantic_epoch)
        _text("physical_epoch", self.physical_epoch)
        _sha256("private_effect_set_digest", self.private_effect_set_digest)
        if self.side_effects:
            raise BudgetQuoteError("a read-only budget quote cannot have side effects")
        if self.feasibility == FEASIBLE and self.exactness == UNKNOWN:
            raise BudgetQuoteError("a feasible quote cannot have unknown exactness")
        if (
            len(
                {
                    self.service_debt.unit,
                    self.recovery_debt.unit,
                    self.transition_cost.unit,
                }
            )
            != 1
        ):
            raise BudgetQuoteError("one quote cannot mix objective units")

    def _body(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.component-budget-quote.v1",
            "component_instance_id": self.component_instance_id,
            "source_budget_bytes": self.source_budget_bytes,
            "target_budget_bytes": self.target_budget_bytes,
            "service_debt_interval": self.service_debt.to_mapping(),
            "recovery_debt_interval": self.recovery_debt.to_mapping(),
            "transition_cost_interval": self.transition_cost.to_mapping(),
            "feasibility": self.feasibility,
            "exactness": self.exactness,
            "confidence": float(self.confidence),
            "semantic_epoch": self.semantic_epoch,
            "physical_epoch": self.physical_epoch,
            "private_effect_set_digest": self.private_effect_set_digest,
            "side_effects": False,
        }

    @property
    def quote_digest(self) -> str:
        return _digest(self._body())

    def to_mapping(self) -> Mapping[str, Any]:
        return {**self._body(), "quote_digest": self.quote_digest}

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ComponentBudgetQuote":
        fields = {
            "schema_version",
            "component_instance_id",
            "source_budget_bytes",
            "target_budget_bytes",
            "service_debt_interval",
            "recovery_debt_interval",
            "transition_cost_interval",
            "feasibility",
            "exactness",
            "confidence",
            "semantic_epoch",
            "physical_epoch",
            "private_effect_set_digest",
            "side_effects",
            "quote_digest",
        }
        _closed_fields("component budget quote", value, fields)
        if value["schema_version"] != "ame.component-budget-quote.v1":
            raise BudgetQuoteError("unsupported budget quote schema")
        result = cls(
            component_instance_id=value["component_instance_id"],
            source_budget_bytes=value["source_budget_bytes"],
            target_budget_bytes=value["target_budget_bytes"],
            service_debt=ObjectiveInterval.from_mapping(value["service_debt_interval"]),
            recovery_debt=ObjectiveInterval.from_mapping(
                value["recovery_debt_interval"]
            ),
            transition_cost=ObjectiveInterval.from_mapping(
                value["transition_cost_interval"]
            ),
            feasibility=value["feasibility"],
            exactness=value["exactness"],
            confidence=value["confidence"],
            semantic_epoch=value["semantic_epoch"],
            physical_epoch=value["physical_epoch"],
            private_effect_set_digest=value["private_effect_set_digest"],
            side_effects=value["side_effects"],
        )
        if value["quote_digest"] != result.quote_digest:
            raise BudgetQuoteError("budget quote digest mismatch")
        return result


@dataclass(frozen=True)
class BudgetQuoteCurve:
    """One component's finite public response curve for a coherent epoch."""

    component_instance_id: str
    quotes: Tuple[ComponentBudgetQuote, ...]

    def __post_init__(self) -> None:
        _text("component_instance_id", self.component_instance_id)
        if not self.quotes:
            raise BudgetQuoteError("budget quote curve cannot be empty")
        if any(
            item.component_instance_id != self.component_instance_id
            for item in self.quotes
        ):
            raise BudgetQuoteError("quote curve mixes component instances")
        targets = [item.target_budget_bytes for item in self.quotes]
        if len(targets) != len(set(targets)):
            raise BudgetQuoteError("quote curve target budgets must be unique")
        bindings = {
            (
                item.source_budget_bytes,
                item.semantic_epoch,
                item.physical_epoch,
            )
            for item in self.quotes
        }
        if len(bindings) != 1:
            raise BudgetQuoteError("quote curve mixes source or epoch bindings")

    @property
    def curve_digest(self) -> str:
        return _digest(
            {
                "schema_version": "ame.component-budget-quote-curve.v1",
                "component_instance_id": self.component_instance_id,
                "quote_digests": [
                    item.quote_digest
                    for item in sorted(
                        self.quotes, key=lambda row: row.target_budget_bytes
                    )
                ],
            }
        )

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.component-budget-quote-curve.v1",
            "component_instance_id": self.component_instance_id,
            "quotes": [
                item.to_mapping()
                for item in sorted(self.quotes, key=lambda row: row.target_budget_bytes)
            ],
            "curve_digest": self.curve_digest,
        }


@dataclass(frozen=True)
class GlobalBudgetCandidate:
    """One global vector assembled exclusively from public component quotes."""

    candidate_id: str
    pool_budget_bytes: int
    reserve_bytes: int
    quotes: Tuple[ComponentBudgetQuote, ...]

    def __post_init__(self) -> None:
        _text("candidate_id", self.candidate_id)
        pool = _nonnegative_int("pool_budget_bytes", self.pool_budget_bytes)
        reserve = _nonnegative_int("reserve_bytes", self.reserve_bytes)
        if not self.quotes:
            raise BudgetQuoteError("global candidate requires component quotes")
        components = [item.component_instance_id for item in self.quotes]
        if len(components) != len(set(components)):
            raise BudgetQuoteError("global candidate repeats a component")
        total = sum(item.target_budget_bytes for item in self.quotes) + reserve
        if total != pool:
            raise BudgetQuoteError(
                "global candidate target budgets plus reserve must conserve the pool"
            )

    @property
    def admitted(self) -> bool:
        return all(item.feasibility == FEASIBLE for item in self.quotes)

    @property
    def total_cost(self) -> ObjectiveInterval:
        units = {
            interval.unit
            for item in self.quotes
            for interval in (
                item.service_debt,
                item.recovery_debt,
                item.transition_cost,
            )
        }
        if len(units) != 1:
            raise BudgetQuoteError("global candidate mixes objective units")
        # Current service is a bottleneck term: concurrent components should
        # not be charged as sequential work. Recovery and transition debts are
        # independently incurred by the candidate and therefore add.
        lower = max(item.service_debt.lower for item in self.quotes) + sum(
            item.recovery_debt.lower + item.transition_cost.lower
            for item in self.quotes
        )
        upper = max(item.service_debt.upper for item in self.quotes) + sum(
            item.recovery_debt.upper + item.transition_cost.upper
            for item in self.quotes
        )
        return ObjectiveInterval(lower=lower, upper=upper, unit=units.pop())

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.global-budget-candidate.v1",
            "candidate_id": self.candidate_id,
            "pool_budget_bytes": self.pool_budget_bytes,
            "reserve_bytes": self.reserve_bytes,
            "quotes": [
                item.to_mapping()
                for item in sorted(
                    self.quotes, key=lambda row: row.component_instance_id
                )
            ],
            "admitted": self.admitted,
            "total_cost_interval": self.total_cost.to_mapping(),
        }


@dataclass(frozen=True)
class GenericBudgetAllocation:
    """Fail-closed robust selection over a finite set of opaque quotes."""

    current_candidate_id: str
    selected_candidate_id: str
    robust_winner_candidate_id: str | None
    reason: str
    candidates: Tuple[GlobalBudgetCandidate, ...]
    hysteresis_seconds: float

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.generic-budget-allocation.v1",
            "information_boundary": "COMPONENT_NEUTRAL_BUDGET_QUOTES_ONLY",
            "current_candidate_id": self.current_candidate_id,
            "selected_candidate_id": self.selected_candidate_id,
            "robust_winner_candidate_id": self.robust_winner_candidate_id,
            "reason": self.reason,
            "hysteresis_seconds": self.hysteresis_seconds,
            "candidates": [item.to_mapping() for item in self.candidates],
            "side_effects": False,
        }


def rank_global_budget_candidates(
    candidates: Sequence[GlobalBudgetCandidate],
    *,
    current_candidate_id: str,
    hysteresis_seconds: float = 0.0,
) -> GenericBudgetAllocation:
    """Select only when one candidate robustly dominates all alternatives."""

    current_candidate_id = _text("current_candidate_id", current_candidate_id)
    hysteresis = _finite("hysteresis_seconds", hysteresis_seconds, nonnegative=True)
    domain = tuple(candidates)
    if not domain:
        raise BudgetQuoteError("allocator candidate domain cannot be empty")
    ids = [item.candidate_id for item in domain]
    if len(ids) != len(set(ids)):
        raise BudgetQuoteError("allocator candidate ids must be unique")
    by_id = {item.candidate_id: item for item in domain}
    if current_candidate_id not in by_id:
        raise BudgetQuoteError("current candidate is outside the domain")
    pools = {item.pool_budget_bytes for item in domain}
    components = {
        tuple(sorted(quote.component_instance_id for quote in item.quotes))
        for item in domain
    }
    if len(pools) != 1 or len(components) != 1:
        raise BudgetQuoteError("candidate domain mixes pool or component domains")

    admitted = tuple(item for item in domain if item.admitted)
    if not admitted:
        return GenericBudgetAllocation(
            current_candidate_id=current_candidate_id,
            selected_candidate_id=current_candidate_id,
            robust_winner_candidate_id=None,
            reason="NO_ADMITTED_CANDIDATE_HOLD_CURRENT",
            candidates=domain,
            hysteresis_seconds=hysteresis,
        )

    robust = []
    for candidate in admitted:
        alternatives = [item for item in admitted if item is not candidate]
        if all(
            candidate.total_cost.upper + hysteresis < item.total_cost.lower
            for item in alternatives
        ):
            robust.append(candidate)
    if len(robust) > 1:
        raise BudgetQuoteError("more than one candidate cannot robustly dominate")
    if robust:
        selected = robust[0]
        return GenericBudgetAllocation(
            current_candidate_id=current_candidate_id,
            selected_candidate_id=selected.candidate_id,
            robust_winner_candidate_id=selected.candidate_id,
            reason="ROBUST_COMPONENT_NEUTRAL_QUOTE_DOMINANCE",
            candidates=domain,
            hysteresis_seconds=hysteresis,
        )

    if by_id[current_candidate_id].admitted:
        selected_id = current_candidate_id
        reason = "OVERLAPPING_COST_INTERVALS_HOLD_CURRENT"
    else:
        selected_id = min(
            admitted,
            key=lambda item: (
                item.total_cost.upper,
                item.total_cost.lower,
                item.candidate_id,
            ),
        ).candidate_id
        reason = "CURRENT_NOT_ADMITTED_SELECT_MINIMUM_UPPER_BOUND"
    return GenericBudgetAllocation(
        current_candidate_id=current_candidate_id,
        selected_candidate_id=selected_id,
        robust_winner_candidate_id=None,
        reason=reason,
        candidates=domain,
        hysteresis_seconds=hysteresis,
    )
