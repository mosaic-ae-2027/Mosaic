"""Bound speculative source retention before a ``MAY_CALL`` return exists.

An unresolved ``MAY_CALL(source, targets)`` gives the allocator an interval:
the source may terminate locally, or it may call a target and later resume.
That interval can justify one source-ward byte probe, but repeated source-ward
expansion without a materialized return is not new program evidence.  This
lease therefore permits at most one committed source-ward action while the
source is live and no target-to-source return has materialized.

Target-ward actions are never limited.  A materialized return permits another
source-ward action only when that action is a robust descent over the complete
continuation-priority interval.  A small amount of returned work therefore
cannot turn an ambiguous source expansion into an unlimited staircase.  The
policy consumes only component identifiers, aggregate AME mass, interval
classification, and GPU-memory byte deltas; it has no component type or
component-private cache state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Tuple

from ams.effects import ComponentMayCallEffect


class UnrealizedMayCallProbeLeaseError(ValueError):
    pass


def _mass_map(frontier: Mapping[str, Any]) -> dict[str, float]:
    raw = frontier.get("attained_request_mass")
    unit = "ROOT_WEIGHT_TIMES_MATERIALIZED_REQUEST_ORDINAL"
    if not isinstance(raw, Mapping) or not raw:
        raw = frontier.get("progress_mass")
        unit = "ROOT"
    if not isinstance(raw, Mapping):
        raise UnrealizedMayCallProbeLeaseError(
            "frontier lacks attained-request or progress mass"
        )
    result = {}
    for component, value in raw.items():
        if not isinstance(component, str) or not component:
            raise UnrealizedMayCallProbeLeaseError("component id is invalid")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise UnrealizedMayCallProbeLeaseError("mass must be numeric") from exc
        if not math.isfinite(number) or number < 0.0:
            raise UnrealizedMayCallProbeLeaseError(
                "mass must be finite and nonnegative"
            )
        result[component] = number
    result["__AME_MASS_UNIT__"] = unit  # private parsing sentinel
    return result


def _realized_return_edges(
    frontier: Mapping[str, Any],
) -> dict[tuple[str, str], float]:
    raw = frontier.get("realized_return_attained_request_mass_by_edge")
    mass_field = "attained_request_mass"
    if not isinstance(raw, list):
        raw = frontier.get("realized_return_root_mass_by_edge", [])
        mass_field = "root_mass"
    if not isinstance(raw, list):
        raise UnrealizedMayCallProbeLeaseError(
            "realized-return edge collection is malformed"
        )
    result: dict[tuple[str, str], float] = {}
    for row in raw:
        if not isinstance(row, Mapping):
            raise UnrealizedMayCallProbeLeaseError(
                "realized-return edge is malformed"
            )
        source = str(row.get("source_component_id") or "")
        target = str(row.get("target_component_id") or "")
        try:
            mass = float(row.get(mass_field))
        except (TypeError, ValueError) as exc:
            raise UnrealizedMayCallProbeLeaseError(
                "realized-return mass must be numeric"
            ) from exc
        if (
            not source
            or not target
            or source == target
            or not math.isfinite(mass)
            or mass <= 0.0
        ):
            raise UnrealizedMayCallProbeLeaseError(
                "realized-return edge is invalid"
            )
        key = (source, target)
        result[key] = result.get(key, 0.0) + mass
    return result


@dataclass(frozen=True)
class UnrealizedMayCallProbeLeaseDecision:
    action_candidate_present: bool
    incumbent_service_safe: bool
    sourceward_effect_digests: Tuple[str, ...]
    already_probed_effect_digests: Tuple[str, ...]
    realized_effect_digests: Tuple[str, ...]
    realized_robust_bypass_effect_digests: Tuple[str, ...]
    inactive_effect_digests: Tuple[str, ...]
    suppress_action: bool
    reason: str
    priority_mass_unit: str

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.unrealized-may-call-probe-lease-decision.v1",
            "action_candidate_present": self.action_candidate_present,
            "incumbent_service_safe": self.incumbent_service_safe,
            "sourceward_effect_digests": list(self.sourceward_effect_digests),
            "already_probed_effect_digests": list(
                self.already_probed_effect_digests
            ),
            "realized_effect_digests": list(self.realized_effect_digests),
            "realized_robust_bypass_effect_digests": list(
                self.realized_robust_bypass_effect_digests
            ),
            "inactive_effect_digests": list(self.inactive_effect_digests),
            "suppress_action": self.suppress_action,
            "reason": self.reason,
            "priority_mass_unit": self.priority_mass_unit,
            "policy": (
                "ONE_SOURCEWARD_PROBE_UNLESS_REALIZED_ROBUST_DESCENT"
            ),
            "budget_unit": "GPU_MEMORY_BYTES",
            "future_trace_suffix_used": False,
            "branch_probability_used": False,
            "component_native_state_used": False,
            "component_type_used": False,
            "page_count_used": False,
        }


class UnrealizedMayCallProbeLease:
    """Permit one source-ward probe per live, pre-return MAY_CALL episode."""

    def __init__(self, effects: Sequence[ComponentMayCallEffect]) -> None:
        if not effects:
            raise UnrealizedMayCallProbeLeaseError("MAY_CALL effects are empty")
        digests = [effect.declaration_digest for effect in effects]
        if len(set(digests)) != len(digests):
            raise UnrealizedMayCallProbeLeaseError("effect digest is duplicated")
        self._effects = tuple(effects)
        self._committed: set[str] = set()

    def observe(
        self,
        *,
        frontier: Mapping[str, Any],
        source_budget_bytes: Mapping[str, int] | None,
        target_budget_bytes: Mapping[str, int] | None,
        source_reserve_bytes: int = 0,
        target_reserve_bytes: int = 0,
        action_candidate_present: bool,
        incumbent_service_safe: bool,
        sourceward_robust_descent: bool,
    ) -> UnrealizedMayCallProbeLeaseDecision:
        masses = _mass_map(frontier)
        mass_unit = str(masses.pop("__AME_MASS_UNIT__"))
        realized_edges = _realized_return_edges(frontier)
        if action_candidate_present:
            if not isinstance(source_budget_bytes, Mapping) or not isinstance(
                target_budget_bytes, Mapping
            ):
                raise UnrealizedMayCallProbeLeaseError(
                    "an action candidate requires source and target byte vectors"
                )
            if set(source_budget_bytes) != set(target_budget_bytes):
                raise UnrealizedMayCallProbeLeaseError("budget domains differ")
            try:
                source_reserve = int(source_reserve_bytes)
                target_reserve = int(target_reserve_bytes)
            except (TypeError, ValueError) as exc:
                raise UnrealizedMayCallProbeLeaseError(
                    "reserve bytes must be an integer"
                ) from exc
            if source_reserve < 0 or target_reserve < 0:
                raise UnrealizedMayCallProbeLeaseError(
                    "reserve bytes must be nonnegative"
                )
            if (
                sum(int(value) for value in source_budget_bytes.values())
                + source_reserve
                != sum(int(value) for value in target_budget_bytes.values())
                + target_reserve
            ):
                raise UnrealizedMayCallProbeLeaseError(
                    "candidate does not conserve GPU-memory bytes including reserve"
                )

        sourceward = []
        realized = []
        inactive = []
        for effect in self._effects:
            source = effect.source_component_id
            targets = effect.target_component_ids
            live_mass = masses.get(source, 0.0) + sum(
                masses.get(target, 0.0) for target in targets
            )
            return_mass = sum(
                realized_edges.get((target, source), 0.0) for target in targets
            )
            if live_mass <= 0.0:
                self._committed.discard(effect.declaration_digest)
                inactive.append(effect.declaration_digest)
                continue
            if return_mass > 0.0:
                realized.append(effect.declaration_digest)
            if not action_candidate_present:
                continue
            assert source_budget_bytes is not None
            assert target_budget_bytes is not None
            source_delta = int(target_budget_bytes[source]) - int(
                source_budget_bytes[source]
            )
            target_delta = sum(
                int(target_budget_bytes[target]) - int(source_budget_bytes[target])
                for target in targets
            )
            if source_delta > 0 and target_delta < 0:
                sourceward.append(effect.declaration_digest)

        already_probed = sorted(set(sourceward) & self._committed)
        realized_robust_bypass = sorted(
            set(already_probed) & set(realized)
            if sourceward_robust_descent
            else ()
        )
        blocking_probe = sorted(
            set(already_probed) - set(realized_robust_bypass)
        )
        suppress = bool(
            action_candidate_present
            and blocking_probe
            and incumbent_service_safe
        )
        if not action_candidate_present:
            reason = "NO_ACTION_CANDIDATE"
        elif not sourceward:
            reason = "NOT_AN_UNREALIZED_SOURCEWARD_ACTION"
        elif not incumbent_service_safe:
            reason = "SERVICE_SAFETY_OVERRIDE"
        elif realized_robust_bypass:
            reason = "REALIZED_RETURN_ROBUST_SOURCEWARD_DESCENT"
        elif blocking_probe:
            reason = "UNREALIZED_MAY_CALL_SOURCE_PROBE_ALREADY_COMMITTED"
        else:
            reason = "FIRST_UNREALIZED_MAY_CALL_SOURCEWARD_PROBE"
        return UnrealizedMayCallProbeLeaseDecision(
            action_candidate_present=action_candidate_present,
            incumbent_service_safe=incumbent_service_safe,
            sourceward_effect_digests=tuple(sorted(sourceward)),
            already_probed_effect_digests=tuple(already_probed),
            realized_effect_digests=tuple(sorted(realized)),
            realized_robust_bypass_effect_digests=tuple(
                realized_robust_bypass
            ),
            inactive_effect_digests=tuple(sorted(inactive)),
            suppress_action=suppress,
            reason=reason,
            priority_mass_unit=mass_unit,
        )

    def mark_action_committed(
        self, *, decision: UnrealizedMayCallProbeLeaseDecision
    ) -> None:
        self._committed.update(decision.sourceward_effect_digests)
