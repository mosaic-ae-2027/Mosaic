"""Bounded authorization for aggregate semantic decisions under concurrency.

Request-level AME generations form a seqlock for constructing one coherent
decision cut.  They are deliberately high-frequency: at 100-way concurrency,
requiring that exact generation to survive CMM binding can starve every
otherwise stable action.  This module separates those concerns.

An exact identity remains the strongest authorization.  If the request-level
head has advanced, a component-neutral action may instead use a short lease
when the allocator already observed the same aggregate byte target for the
required number of coherent cuts.  The lease establishes bounded performance
staleness only; fresh CMM stamps and the journaled transaction protocol remain
responsible for physical feasibility and memory safety.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ams.authorization import semantic_authorization_is_current


class BoundedSemanticAuthorizationError(ValueError):
    pass


EXACT_EPOCH = "EXACT_EPOCH"
PERSISTENT_AGGREGATE_DIRECTION_LEASE = "PERSISTENT_AGGREGATE_DIRECTION_LEASE"
REJECTED = "REJECTED"


def _value(epoch: Any, name: str) -> Any:
    if isinstance(epoch, Mapping):
        return epoch.get(name)
    return getattr(epoch, name, None)


def _positive_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise BoundedSemanticAuthorizationError(f"{name} must be positive")
    return int(value)


def _nonnegative_finite(name: str, value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise BoundedSemanticAuthorizationError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or result < 0.0:
        raise BoundedSemanticAuthorizationError(
            f"{name} must be finite and nonnegative"
        )
    return result


def _direction_is_nonzero(direction: Sequence[tuple[str, int]]) -> bool:
    seen = set()
    nonzero = False
    for component, sign in direction:
        if not isinstance(component, str) or not component or component in seen:
            raise BoundedSemanticAuthorizationError("byte direction is malformed")
        if sign not in {-1, 0, 1}:
            raise BoundedSemanticAuthorizationError("byte direction sign is invalid")
        seen.add(component)
        nonzero = nonzero or sign != 0
    return bool(seen) and nonzero


@dataclass(frozen=True)
class BoundedSemanticAuthorization:
    allowed: bool
    mode: str
    evidence_age_seconds: float
    maximum_lease_seconds: float
    source_sequence: int
    latest_sequence: int | None
    source_generation: int
    latest_persisted_generation: int | None
    generation_beacon: int | None
    stable_cut_count: int
    required_stable_cuts: int
    reason: str

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.bounded-semantic-authorization.v1",
            "allowed": self.allowed,
            "mode": self.mode,
            "reason": self.reason,
            "evidence_age_seconds": self.evidence_age_seconds,
            "maximum_lease_seconds": self.maximum_lease_seconds,
            "source_sequence": self.source_sequence,
            "latest_sequence": self.latest_sequence,
            "source_generation": self.source_generation,
            "latest_persisted_generation": self.latest_persisted_generation,
            "generation_beacon": self.generation_beacon,
            "stable_cut_count": self.stable_cut_count,
            "required_stable_cuts": self.required_stable_cuts,
            "scope": "AGGREGATE_COMPONENT_BYTE_DIRECTION",
            "physical_feasibility_revalidated_separately": True,
            "future_trace_suffix_used": False,
            "branch_probability_used": False,
            "component_native_state_used": False,
            "component_type_used": False,
            "page_count_used": False,
        }


def authorize_bounded_semantic_action(
    identity: Mapping[str, Any],
    latest_epoch: Any | None,
    generation_beacon: int | None,
    *,
    evidence_monotonic_ns: int,
    now_monotonic_ns: int,
    stable_cut_count: int,
    required_stable_cuts: int,
    maximum_lease_seconds: float,
    semantic_veto: bool,
    byte_direction: Sequence[tuple[str, int]],
) -> BoundedSemanticAuthorization:
    """Authorize one exact cut or a short persistent aggregate-direction lease."""

    source_sequence = _positive_int("source sequence", identity.get("sequence"))
    source_generation = _positive_int(
        "source generation", identity.get("generation")
    )
    evidence_ns = _positive_int("evidence time", evidence_monotonic_ns)
    now_ns = _positive_int("current time", now_monotonic_ns)
    if now_ns < evidence_ns:
        raise BoundedSemanticAuthorizationError("evidence time is in the future")
    stable = _positive_int("stable cut count", stable_cut_count)
    required = _positive_int("required stable cuts", required_stable_cuts)
    lease = _nonnegative_finite("maximum lease", maximum_lease_seconds)
    direction_valid = _direction_is_nonzero(tuple(byte_direction))
    age = (now_ns - evidence_ns) / 1e9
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

    if semantic_authorization_is_current(identity, latest_epoch, generation_beacon):
        return BoundedSemanticAuthorization(
            True,
            EXACT_EPOCH,
            age,
            lease,
            source_sequence,
            latest_sequence,
            source_generation,
            latest_generation,
            generation_beacon,
            stable,
            required,
            "EXACT_REQUEST_LEVEL_SEMANTIC_IDENTITY",
        )

    same_run = bool(
        latest_epoch is not None
        and _value(latest_epoch, "run_id") == identity.get("run_id")
    )
    monotone_head = bool(
        latest_sequence is not None
        and latest_generation is not None
        and latest_sequence >= source_sequence
        and latest_generation >= source_generation
        and isinstance(generation_beacon, int)
        and not isinstance(generation_beacon, bool)
        and generation_beacon >= latest_generation
    )
    persistent = stable >= required
    fresh = lease > 0.0 and age <= lease
    allowed = bool(
        same_run
        and monotone_head
        and persistent
        and fresh
        and not semantic_veto
        and direction_valid
    )
    failed = []
    if not same_run:
        failed.append("RUN_IDENTITY_CHANGED")
    if not monotone_head:
        failed.append("SEMANTIC_HEAD_NOT_MONOTONE")
    if not persistent:
        failed.append("AGGREGATE_DIRECTION_NOT_PERSISTENT")
    if not fresh:
        failed.append("SEMANTIC_LEASE_EXPIRED")
    if semantic_veto:
        failed.append("SEMANTIC_VETO")
    if not direction_valid:
        failed.append("ZERO_BYTE_DIRECTION")
    return BoundedSemanticAuthorization(
        allowed,
        PERSISTENT_AGGREGATE_DIRECTION_LEASE if allowed else REJECTED,
        age,
        lease,
        source_sequence,
        latest_sequence,
        source_generation,
        latest_generation,
        generation_beacon,
        stable,
        required,
        (
            "BOUNDED_STALENESS_WITH_FRESH_PHYSICAL_REVALIDATION"
            if allowed
            else "+".join(failed)
        ),
    )
