"""Amortize opaque component recovery over AME remaining-route epochs.

An OS controller can repeatedly change an allocation while its queue/rate
estimate moves, even though every action is serving the same qualitative
agent-program bottleneck.  Each change may destroy component-private state and
pay another recovery cost.  AME supplies a component-neutral regenerative
boundary: the sign vector of shortest-remaining mandatory-route pressure.

For an edge ``source -> target`` the pressure is the same structural term used
by semantic backpressure admission::

    must_return_mass(source, target) / 2 - realized_return_mass(source, target)

The lease permits one committed action per unchanged pressure-sign vector.
Magnitude changes do not open a new epoch.  A public service-safety failure is
an escape hatch, so PL stability never overrides OS safety.  No page count,
component type, native state, or future trace suffix is consumed.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping


class SemanticRouteEpochLeaseError(ValueError):
    pass


_SIGN_TOLERANCE = 1e-12


def _nonnegative(name: str, value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise SemanticRouteEpochLeaseError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or result < 0.0:
        raise SemanticRouteEpochLeaseError(
            f"{name} must be finite and nonnegative"
        )
    return result


def _edge_mass(
    frontier: Mapping[str, Any], field: str, *, fallback: str | None = None
) -> dict[tuple[str, str], float]:
    raw_rows = frontier.get(field)
    if raw_rows is None and fallback is not None:
        raw_rows = frontier.get(fallback)
    if raw_rows is None:
        raw_rows = []
    if not isinstance(raw_rows, list):
        raise SemanticRouteEpochLeaseError(f"frontier {field} is malformed")
    result: dict[tuple[str, str], float] = {}
    for raw in raw_rows:
        if not isinstance(raw, Mapping):
            raise SemanticRouteEpochLeaseError("route edge is malformed")
        source = str(raw.get("source_component_id") or "")
        target = str(raw.get("target_component_id") or "")
        mass = _nonnegative("route root mass", raw.get("root_mass"))
        if not source or not target or source == target or mass <= 0.0:
            raise SemanticRouteEpochLeaseError("route edge is invalid")
        key = (source, target)
        result[key] = result.get(key, 0.0) + mass
    return result


def remaining_route_sign_projection(
    frontier: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Compile the magnitude-free route-pressure identity of one live cut."""

    if not isinstance(frontier, Mapping):
        raise SemanticRouteEpochLeaseError("frontier must be an object")
    upstream = _edge_mass(
        frontier,
        "must_return_root_mass_by_edge",
        fallback="exact_return_root_mass_by_edge",
    )
    realized = _edge_mass(frontier, "realized_return_root_mass_by_edge")
    rows = []
    for source, target in sorted(set(upstream) | set(realized)):
        pressure = upstream.get((source, target), 0.0) / 2.0 - realized.get(
            (source, target), 0.0
        )
        if pressure > _SIGN_TOLERANCE:
            sign = "UPSTREAM_SHORTER"
        elif pressure < -_SIGN_TOLERANCE:
            sign = "REALIZED_DOWNSTREAM_SHORTER"
        else:
            sign = "BALANCED"
        rows.append(
            {
                "source_component_id": source,
                "target_component_id": target,
                "pressure_sign": sign,
            }
        )
    return {
        "schema_version": "ame.remaining-route-sign-projection.v1",
        "edge_signs": rows,
        "remaining_stage_lower_bounds": {
            "must_return_source": 2,
            "realized_target": 1,
        },
    }


def remaining_route_epoch_digest(frontier: Mapping[str, Any]) -> str:
    payload = json.dumps(
        remaining_route_sign_projection(frontier),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class SemanticRouteEpochLeaseDecision:
    route_epoch_digest: str
    route_epoch: int
    route_epoch_changed: bool
    action_already_committed: bool
    action_candidate_present: bool
    incumbent_service_safe: bool
    suppress_action: bool
    reason: str
    pressure_sign_projection: Mapping[str, Any]

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.semantic-route-epoch-lease-decision.v1",
            "route_epoch_digest": self.route_epoch_digest,
            "route_epoch": self.route_epoch,
            "route_epoch_changed": self.route_epoch_changed,
            "action_already_committed": self.action_already_committed,
            "action_candidate_present": self.action_candidate_present,
            "incumbent_service_safe": self.incumbent_service_safe,
            "suppress_action": self.suppress_action,
            "reason": self.reason,
            "pressure_sign_projection": self.pressure_sign_projection,
            "future_trace_suffix_used": False,
            "branch_probability_used": False,
            "component_native_state_used": False,
            "component_type_used": False,
            "page_count_used": False,
        }


class SemanticRouteEpochLease:
    """Permit one committed allocation per route-pressure sign episode."""

    def __init__(self) -> None:
        self._digest: str | None = None
        self._epoch = -1
        self._committed = False

    def observe(
        self,
        *,
        frontier: Mapping[str, Any],
        action_candidate_present: bool,
        incumbent_service_safe: bool,
    ) -> SemanticRouteEpochLeaseDecision:
        projection = remaining_route_sign_projection(frontier)
        digest = remaining_route_epoch_digest(frontier)
        changed = digest != self._digest
        if changed:
            self._digest = digest
            self._epoch += 1
            self._committed = False
        suppress = bool(
            action_candidate_present
            and self._committed
            and incumbent_service_safe
        )
        if not action_candidate_present:
            reason = "NO_ACTION_CANDIDATE"
        elif not incumbent_service_safe:
            reason = "SERVICE_SAFETY_OVERRIDE"
        elif self._committed:
            reason = "UNCHANGED_ROUTE_PRESSURE_EPOCH"
        else:
            reason = "FIRST_ACTION_IN_ROUTE_PRESSURE_EPOCH"
        return SemanticRouteEpochLeaseDecision(
            route_epoch_digest=digest,
            route_epoch=self._epoch,
            route_epoch_changed=changed,
            action_already_committed=self._committed,
            action_candidate_present=action_candidate_present,
            incumbent_service_safe=incumbent_service_safe,
            suppress_action=suppress,
            reason=reason,
            pressure_sign_projection=projection,
        )

    def mark_action_committed(self, *, route_epoch_digest: str) -> None:
        if route_epoch_digest != self._digest:
            raise SemanticRouteEpochLeaseError(
                "cannot commit an action for a stale route epoch"
            )
        self._committed = True


class SemanticProtectedBudgetGuard:
    """Keep a live return destination inside a route-epoch trust region.

    The ordinary GMM quote surface may repeatedly select sourceward moves while
    a child component has a large runnable queue.  That is locally reasonable,
    but it can compound into eviction of the destination of a live
    ``MUST_RETURN`` edge before the next return request arrives.  This guard
    turns the existing component-neutral shrink parameter into an *episode*
    bound: for every unchanged route-pressure sign vector, a return destination
    may shrink by at most ``fraction`` from the budget at the beginning of that
    episode.  A changed sign vector starts a new baseline.

    Only public component ids, opaque route edges, and byte budgets are used.
    No model, page, session, or native cache state crosses this boundary.
    """

    def __init__(self, maximum_shrink_fraction: float) -> None:
        try:
            fraction = float(maximum_shrink_fraction)
        except (TypeError, ValueError) as exc:
            raise SemanticRouteEpochLeaseError(
                "maximum protected shrink fraction must be numeric"
            ) from exc
        if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            raise SemanticRouteEpochLeaseError(
                "maximum protected shrink fraction must be in [0, 1]"
            )
        self._fraction = fraction
        self._digest: str | None = None
        self._epoch = -1
        self._baseline: dict[str, int] = {}

    def observe(
        self,
        *,
        frontier: Mapping[str, Any],
        current_budgets: Mapping[str, int],
    ) -> Mapping[str, Any]:
        if not isinstance(current_budgets, Mapping) or not current_budgets:
            raise SemanticRouteEpochLeaseError("current budgets are required")
        normalized = {}
        for component, value in current_budgets.items():
            if not isinstance(component, str) or not component:
                raise SemanticRouteEpochLeaseError("component id is invalid")
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise SemanticRouteEpochLeaseError(
                    "current budgets must be positive integer bytes"
                )
            normalized[component] = int(value)
        projection = remaining_route_sign_projection(frontier)
        digest = remaining_route_epoch_digest(frontier)
        changed = digest != self._digest
        if changed:
            self._digest = digest
            self._epoch += 1
            self._baseline = dict(normalized)

        target_components: set[str] = set()
        for field in (
            "must_return_root_mass_by_edge",
            "exact_return_root_mass_by_edge",
            "realized_return_root_mass_by_edge",
        ):
            rows = frontier.get(field) or []
            if not isinstance(rows, list):
                raise SemanticRouteEpochLeaseError(
                    f"frontier {field} is malformed"
                )
            for row in rows:
                if not isinstance(row, Mapping):
                    raise SemanticRouteEpochLeaseError("route edge is malformed")
                target = str(row.get("target_component_id") or "")
                mass = _nonnegative("route root mass", row.get("root_mass"))
                if target and mass > 0.0:
                    target_components.add(target)
        floors = {
            target: int(self._baseline[target] * (1.0 - self._fraction))
            for target in sorted(target_components)
            if target in self._baseline
        }
        return {
            "schema_version": "ame.semantic-protected-budget-guard.v1",
            "route_epoch_digest": digest,
            "route_epoch": self._epoch,
            "route_epoch_changed": changed,
            "maximum_shrink_fraction": self._fraction,
            "baseline_budget_bytes": dict(sorted(self._baseline.items())),
            "protected_target_floor_bytes": dict(sorted(floors.items())),
            "protected_target_components": sorted(floors),
            "pressure_sign_projection": projection,
            "future_trace_suffix_used": False,
            "component_native_state_used": False,
            "component_type_used": False,
            "page_count_used": False,
        }
