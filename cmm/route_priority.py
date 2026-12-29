"""Lower continuation alternatives into component-neutral route priority.

An unresolved ``MAY_CALL`` source must not be collapsed either to immediate
termination or to a certain future call.  The compiler therefore keeps an
interval of shortest-remaining-route priority.  A root that stays has one
materialized stage; a root that calls and returns has three lower-bound stages
(current source, target, return source).  Exact ``MUST_RETURN`` roots have two.

The GMM sees only aggregate root mass, byte deltas, and the resulting alignment
interval.  It never sees a native page, cache statistic, request identity, or
component type, and no branch probability is fitted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Tuple

from ams.effects import ComponentMayCallEffect
from gmm.online.contracts import (
    AMBIGUOUS_MINIMUM_BYTE_PROBE,
    ROBUST_DESCENT,
    ROBUST_OPPOSITION,
)


class SemanticRoutePriorityIntervalError(ValueError):
    pass


_SIGN_TOLERANCE = 1e-12


def _mass(name: str, value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise SemanticRoutePriorityIntervalError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or result < 0.0:
        raise SemanticRoutePriorityIntervalError(
            f"{name} must be finite and nonnegative"
        )
    return result


@dataclass(frozen=True)
class ComponentRoutePriorityInterval:
    component_instance_id: str
    lower_root_priority: float
    upper_root_priority: float
    exact_must_return_source_mass: float
    unresolved_may_call_source_mass: float
    ordinary_current_stage_mass: float
    priority_mass_unit: str = "ROOT"
    latent_must_return_source_mass: float = 0.0

    def __post_init__(self) -> None:
        if not self.component_instance_id:
            raise SemanticRoutePriorityIntervalError("component id is empty")
        values = (
            self.lower_root_priority,
            self.upper_root_priority,
            self.exact_must_return_source_mass,
            self.unresolved_may_call_source_mass,
            self.ordinary_current_stage_mass,
            self.latent_must_return_source_mass,
        )
        if any(not math.isfinite(float(value)) or float(value) < 0 for value in values):
            raise SemanticRoutePriorityIntervalError("priority interval is invalid")
        if self.lower_root_priority > self.upper_root_priority:
            raise SemanticRoutePriorityIntervalError("priority interval is inverted")
        if not self.priority_mass_unit:
            raise SemanticRoutePriorityIntervalError("priority mass unit is empty")

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "component_instance_id": self.component_instance_id,
            "lower_root_priority": self.lower_root_priority,
            "upper_root_priority": self.upper_root_priority,
            "exact_must_return_source_mass": self.exact_must_return_source_mass,
            "unresolved_may_call_source_mass": self.unresolved_may_call_source_mass,
            "ordinary_current_stage_mass": self.ordinary_current_stage_mass,
            "latent_must_return_source_mass": self.latent_must_return_source_mass,
            "priority_mass_unit": self.priority_mass_unit,
            "remaining_stage_lower_bounds": {
                "ordinary_current": 1,
                "exact_must_return_source": 2,
                "may_call_and_return": 3,
            },
        }


@dataclass(frozen=True)
class RoutePriorityAlignmentInterval:
    lower_root_bytes: float
    upper_root_bytes: float
    classification: str
    movement_bytes: int

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "lower_alignment_root_bytes": self.lower_root_bytes,
            "upper_alignment_root_bytes": self.upper_root_bytes,
            "classification": self.classification,
            "movement_bytes": self.movement_bytes,
            "branch_probability_used": False,
            "future_trace_suffix_used": False,
            "component_type_used": False,
            "native_component_state_used": False,
            "page_count_used": False,
        }


def compile_route_priority_intervals(
    frontier: Mapping[str, Any],
    may_call_effects: Sequence[ComponentMayCallEffect],
) -> Tuple[ComponentRoutePriorityInterval, ...]:
    attained_raw = frontier.get("attained_request_mass")
    use_attained_depth = isinstance(attained_raw, Mapping) and bool(attained_raw)
    progress_raw = attained_raw if use_attained_depth else frontier.get("progress_mass")
    edges_raw = (
        frontier.get("must_return_attained_request_mass_by_edge")
        if use_attained_depth
        else frontier.get(
            "must_return_root_mass_by_edge",
            frontier.get("exact_return_root_mass_by_edge"),
        )
    )
    if not isinstance(progress_raw, Mapping) or not isinstance(edges_raw, list):
        raise SemanticRoutePriorityIntervalError(
            "frontier lacks progress or MUST_RETURN edges"
        )
    progress = {
        str(component): _mass("progress mass", value)
        for component, value in progress_raw.items()
    }
    # ``exact_source`` is an obligation over all materialized continuations,
    # including suspended ones.  It is therefore not required to fit inside
    # the currently runnable ``progress`` mass.  The interval's current-stage
    # terms use the runnable portion; the remainder is retained explicitly as
    # latent obligation and is not treated as malformed input.
    exact_source = {component: 0.0 for component in progress}
    for raw in edges_raw:
        if not isinstance(raw, Mapping):
            raise SemanticRoutePriorityIntervalError("MUST_RETURN edge is malformed")
        source = str(raw.get("source_component_id") or "")
        target = str(raw.get("target_component_id") or "")
        mass = _mass(
            "MUST_RETURN mass",
            raw.get(
                "attained_request_mass" if use_attained_depth else "root_mass"
            ),
        )
        if not source or not target or source == target or mass <= 0.0:
            raise SemanticRoutePriorityIntervalError("MUST_RETURN edge is invalid")
        # A suspended continuation may retain a MUST_RETURN edge after its
        # source component has no currently runnable request.  Keep that mass
        # in ``exact_source`` so it is represented as a latent obligation;
        # the interval construction below deliberately excludes latent mass
        # from the current-stage priority rather than terminating the online
        # controller on a legitimate request-free gap.
        exact_source[source] = exact_source.get(source, 0.0) + mass
    may_call_sources = {
        effect.source_component_id
        for effect in may_call_effects
        if effect.target_component_ids
    }
    domain = set(progress) | set(exact_source)
    if not may_call_sources.issubset(domain):
        # An inactive declared source contributes no current priority.
        may_call_sources &= domain

    intervals = []
    for component in sorted(domain):
        total = progress.get(component, 0.0)
        exact = exact_source.get(component, 0.0)
        latent = max(0.0, exact - total)
        exact = min(exact, total)
        unresolved = max(0.0, total - exact)
        may_call = unresolved if component in may_call_sources else 0.0
        ordinary = unresolved - may_call
        fixed = ordinary + exact / 2.0
        intervals.append(
            ComponentRoutePriorityInterval(
                component_instance_id=component,
                lower_root_priority=fixed + may_call / 3.0,
                upper_root_priority=fixed + may_call,
                exact_must_return_source_mass=exact,
                unresolved_may_call_source_mass=may_call,
                ordinary_current_stage_mass=ordinary,
                priority_mass_unit=(
                    "ROOT_WEIGHT_TIMES_MATERIALIZED_REQUEST_ORDINAL"
                    if use_attained_depth
                    else "ROOT"
                ),
                latent_must_return_source_mass=latent,
            )
        )
    return tuple(intervals)


def align_candidate_bytes(
    intervals: Sequence[ComponentRoutePriorityInterval],
    *,
    source_budget_bytes: Mapping[str, int],
    target_budget_bytes: Mapping[str, int],
    source_reserve_bytes: int = 0,
    target_reserve_bytes: int = 0,
) -> RoutePriorityAlignmentInterval:
    by_component = {item.component_instance_id: item for item in intervals}
    if set(source_budget_bytes) != set(target_budget_bytes) or not set(
        by_component
    ).issubset(source_budget_bytes):
        raise SemanticRoutePriorityIntervalError("budget domains differ")
    source_reserve = int(source_reserve_bytes)
    target_reserve = int(target_reserve_bytes)
    if source_reserve < 0 or target_reserve < 0:
        raise SemanticRoutePriorityIntervalError("reserve must be nonnegative")
    if sum(int(value) for value in source_budget_bytes.values()) + source_reserve != (
        sum(int(value) for value in target_budget_bytes.values()) + target_reserve
    ):
        raise SemanticRoutePriorityIntervalError(
            "candidate plus reserve does not conserve bytes"
        )
    lower = upper = 0.0
    # Reserve has zero semantic priority, but it is part of the globally
    # conserved byte vector and therefore contributes to L1 movement.
    movement = abs(target_reserve - source_reserve)
    for component in sorted(source_budget_bytes):
        source = int(source_budget_bytes[component])
        target = int(target_budget_bytes[component])
        if source <= 0 or target <= 0:
            raise SemanticRoutePriorityIntervalError("budget must be positive")
        delta = target - source
        movement += abs(delta)
        interval = by_component.get(component)
        lo = 0.0 if interval is None else interval.lower_root_priority
        hi = 0.0 if interval is None else interval.upper_root_priority
        lower += delta * (lo if delta >= 0 else hi)
        upper += delta * (hi if delta >= 0 else lo)
    if lower > _SIGN_TOLERANCE:
        classification = ROBUST_DESCENT
    elif upper <= _SIGN_TOLERANCE:
        classification = ROBUST_OPPOSITION
    else:
        classification = AMBIGUOUS_MINIMUM_BYTE_PROBE
    return RoutePriorityAlignmentInterval(
        lower_root_bytes=lower,
        upper_root_bytes=upper,
        classification=classification,
        movement_bytes=movement,
    )
