"""Actuation-time revalidation of a component-opaque semantic byte move.

The allocator may spend long enough compiling public recovery quotes that the
request-level semantic epoch used for the original decision has expired.  A
wall-clock extension is unsafe: the workload may have changed direction.  A
strict exact-epoch requirement is also not live at high concurrency because
request generations advance faster than a multi-component CMM transaction can
bind.

This module implements the middle ground used by the online controller.  It
compiles the newest persisted AME continuation cut, derives only the public
root-conserving materialized pressure, and checks that the proposed component
byte delta remains a strict descent direction.  No component type, cache
layout, page count, hit rate, or native request state crosses this boundary.
Physical feasibility is still revalidated independently by fresh CMM stamps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from orchestration.semantic.frontier import (
    RuntimeFrontierError,
    compile_runtime_frontier,
)
from orchestration.semantic.pressure_probe import (
    MaterializedPressureProbeError,
    materialized_pressure,
)


LATEST_MATERIALIZED_DIRECTION_REVALIDATION = (
    "LATEST_MATERIALIZED_DIRECTION_REVALIDATION"
)
REJECTED = "REJECTED"


class SemanticDirectionRevalidationError(ValueError):
    pass


def _value(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _positive_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise SemanticDirectionRevalidationError(f"{name} must be positive")
    return int(value)


def _nonnegative_finite(name: str, value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise SemanticDirectionRevalidationError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or result < 0.0:
        raise SemanticDirectionRevalidationError(
            f"{name} must be finite and nonnegative"
        )
    return result


def _budget_delta(
    current: Mapping[str, Any], target: Mapping[str, Any]
) -> dict[str, int]:
    if not current or set(current) != set(target):
        raise SemanticDirectionRevalidationError("budget domains differ")
    result = {}
    for component in sorted(current):
        source = current[component]
        destination = target[component]
        if any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
            for value in (source, destination)
        ):
            raise SemanticDirectionRevalidationError(
                "budgets must be positive integer bytes"
            )
        result[str(component)] = int(destination) - int(source)
    if not any(result.values()):
        raise SemanticDirectionRevalidationError("budget move is zero")
    return result


@dataclass(frozen=True)
class LatestSemanticDirectionAuthorization:
    allowed: bool
    mode: str
    reason: str
    source_sequence: int
    latest_sequence: int | None
    latest_generation: int | None
    generation_beacon: int | None
    latest_cut_age_seconds: float | None
    maximum_cut_age_seconds: float
    stable_cut_count: int
    required_stable_cuts: int
    byte_delta: Mapping[str, int]
    materialized_pressure: Mapping[str, float]
    alignment_root_bytes: float | None
    semantic_digest: str | None

    @property
    def authorized_generation(self) -> int | None:
        return self.latest_generation if self.allowed else None

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.latest-semantic-direction-authorization.v1",
            "allowed": self.allowed,
            "mode": self.mode,
            "reason": self.reason,
            "source_sequence": self.source_sequence,
            "latest_sequence": self.latest_sequence,
            "latest_generation": self.latest_generation,
            "generation_beacon": self.generation_beacon,
            "latest_cut_age_seconds": self.latest_cut_age_seconds,
            "maximum_cut_age_seconds": self.maximum_cut_age_seconds,
            "stable_cut_count": self.stable_cut_count,
            "required_stable_cuts": self.required_stable_cuts,
            "byte_delta": dict(sorted(self.byte_delta.items())),
            "materialized_remaining_route_pressure": dict(
                sorted(self.materialized_pressure.items())
            ),
            "alignment_root_bytes": self.alignment_root_bytes,
            "semantic_digest": self.semantic_digest,
            "scope": "LATEST_AGGREGATE_COMPONENT_BYTE_DIRECTION",
            "objective_test": "STRICT_POSITIVE_PRESSURE_BYTE_ALIGNMENT",
            "physical_feasibility_revalidated_separately": True,
            "future_trace_suffix_used": False,
            "branch_probability_used": False,
            "component_native_state_used": False,
            "component_type_used": False,
            "page_count_used": False,
            "cache_hit_rate_used": False,
        }


def authorize_latest_semantic_direction(
    source_identity: Mapping[str, Any],
    latest_epoch: Any | None,
    generation_beacon: int | None,
    *,
    current_budget_bytes: Mapping[str, Any],
    target_budget_bytes: Mapping[str, Any],
    now_monotonic_ns: int,
    maximum_cut_age_seconds: float,
    stable_cut_count: int,
    required_stable_cuts: int,
    semantic_veto: bool,
) -> LatestSemanticDirectionAuthorization:
    """Authorize iff the newest public semantic cut still supports the move."""

    source_sequence = _positive_int("source sequence", source_identity.get("sequence"))
    source_generation = _positive_int(
        "source generation", source_identity.get("generation")
    )
    now_ns = _positive_int("current time", now_monotonic_ns)
    maximum_age = _nonnegative_finite(
        "maximum cut age", maximum_cut_age_seconds
    )
    stable = _positive_int("stable cut count", stable_cut_count)
    required = _positive_int("required stable cuts", required_stable_cuts)
    delta = _budget_delta(current_budget_bytes, target_budget_bytes)

    latest_sequence_raw = _value(latest_epoch, "sequence")
    latest_generation_raw = _value(latest_epoch, "semantic_generation")
    latest_sequence = (
        int(latest_sequence_raw)
        if isinstance(latest_sequence_raw, int)
        and not isinstance(latest_sequence_raw, bool)
        else None
    )
    latest_generation = (
        int(latest_generation_raw)
        if isinstance(latest_generation_raw, int)
        and not isinstance(latest_generation_raw, bool)
        else None
    )
    published_raw = _value(latest_epoch, "published_at_monotonic_ns")
    age = None
    if (
        isinstance(published_raw, int)
        and not isinstance(published_raw, bool)
        and published_raw > 0
        and published_raw <= now_ns
    ):
        age = (now_ns - int(published_raw)) / 1e9

    failed = []
    if latest_epoch is None or _value(latest_epoch, "run_id") != source_identity.get(
        "run_id"
    ):
        failed.append("RUN_IDENTITY_CHANGED")
    if (
        latest_sequence is None
        or latest_generation is None
        or latest_sequence < source_sequence
        or latest_generation < source_generation
    ):
        failed.append("LATEST_SEMANTIC_HEAD_NOT_MONOTONE")
    if (
        not isinstance(generation_beacon, int)
        or isinstance(generation_beacon, bool)
        or latest_generation is None
        or generation_beacon < latest_generation
    ):
        failed.append("GENERATION_BEACON_BEHIND_PERSISTED_CUT")
    if stable < required:
        failed.append("AGGREGATE_DIRECTION_NOT_PERSISTENT")
    if maximum_age <= 0.0 or age is None or age > maximum_age:
        failed.append("LATEST_SEMANTIC_CUT_STALE")
    if semantic_veto:
        failed.append("SEMANTIC_VETO")

    pressure: Mapping[str, float] = {}
    alignment = None
    semantic_digest = None
    if not failed:
        bindings = _value(latest_epoch, "resource_scope_bindings")
        events = _value(latest_epoch, "proxy_active_requests")
        try:
            if not isinstance(bindings, Mapping) or not isinstance(events, (list, tuple)):
                raise SemanticDirectionRevalidationError(
                    "latest semantic snapshot is malformed"
                )
            roots = {
                str(row.get("root_id") or "")
                for rows in bindings.values()
                for row in rows
                if isinstance(row, Mapping)
            }
            roots.discard("")
            if not roots:
                raise SemanticDirectionRevalidationError(
                    "latest semantic snapshot has no live roots"
                )
            frontier = compile_runtime_frontier(
                bindings,
                {},
                root_weights={root: 1.0 for root in sorted(roots)},
                current_events=events,
            )
            public_frontier = frontier.to_mapping()
            raw_pressure = materialized_pressure(public_frontier)
            pressure = {
                component: float(raw_pressure.get(component, 0.0))
                for component in sorted(delta)
            }
            unknown = set(raw_pressure) - set(delta)
            if unknown:
                raise SemanticDirectionRevalidationError(
                    "semantic and budget component domains differ"
                )
            alignment = sum(pressure[component] * change for component, change in delta.items())
            semantic_digest = str(frontier.semantic_digest)
            if alignment <= 0.0:
                failed.append("LATEST_PRESSURE_OPPOSES_OR_DOES_NOT_SUPPORT_MOVE")
        except (
            RuntimeFrontierError,
            MaterializedPressureProbeError,
            SemanticDirectionRevalidationError,
            TypeError,
            ValueError,
        ) as exc:
            failed.append(f"LATEST_SEMANTIC_FRONTIER_INVALID:{type(exc).__name__}")

    allowed = not failed
    return LatestSemanticDirectionAuthorization(
        allowed=allowed,
        mode=LATEST_MATERIALIZED_DIRECTION_REVALIDATION if allowed else REJECTED,
        reason=(
            "LATEST_PUBLIC_PRESSURE_STRICTLY_ALIGNS_WITH_BYTE_MOVE"
            if allowed
            else "+".join(failed)
        ),
        source_sequence=source_sequence,
        latest_sequence=latest_sequence,
        latest_generation=latest_generation,
        generation_beacon=generation_beacon,
        latest_cut_age_seconds=age,
        maximum_cut_age_seconds=maximum_age,
        stable_cut_count=stable,
        required_stable_cuts=required,
        byte_delta=delta,
        materialized_pressure=pressure,
        alignment_root_bytes=alignment,
        semantic_digest=semantic_digest,
    )
