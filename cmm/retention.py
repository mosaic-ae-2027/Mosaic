"""Private, component-neutral lowering of AMS residency intent.

This module deliberately sits below the public GMM quote boundary.  A CMM
adapter maps native resident state to :class:`PrivateRetentionAtom` objects,
and this lowerer chooses which objects are entitled to occupy the residual
budget after the CMM's own service reserve.  The GMM sees neither atom nor
scope identity; it receives the already lowered recovery-cost quote.

    The safety tier admits exact ``MUST/BLOCKS_FRONTIER`` obligations.  An
    optional second tier can opportunistically retain already-progressed
    ``MAY`` continuations after the safety tier is satisfied; it never assigns
    them recovery value or future-call probability.  A request already waiting
    for admission is an observed handoff-urgency signal: it is not a forecast,
    but it tells the private CMM which live semantic continuation is needed
    now.  The exact tier uses a
    Pareto-pruned subset dynamic program, which is practical for the tens of
    live continuations in the target agent workloads.  Its primary value is
    avoided recovery work: observed progress is lifecycle evidence and only a
    tie-break.  Thus a long, expensive-to-reconstruct parent prefix cannot
    lose residency merely because an unrelated continuation made more calls.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Tuple


class SemanticRetentionPlanError(ValueError):
    pass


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
        raise SemanticRetentionPlanError(
            "retention payload must be finite canonical JSON"
        ) from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SemanticRetentionPlanError(f"{name} must be a nonempty string")
    return value


def _sha256(name: str, value: Any) -> str:
    result = _text(name, value)
    if len(result) != 64:
        raise SemanticRetentionPlanError(f"{name} must be a SHA-256 digest")
    try:
        int(result, 16)
    except ValueError as exc:
        raise SemanticRetentionPlanError(f"{name} must be a SHA-256 digest") from exc
    return result


def _nonnegative_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise SemanticRetentionPlanError(f"{name} must be a nonnegative integer")
    return value


def _finite(name: str, value: Any, *, nonnegative: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise SemanticRetentionPlanError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or (nonnegative and result < 0.0):
        suffix = " and nonnegative" if nonnegative else ""
        raise SemanticRetentionPlanError(f"{name} must be finite{suffix}")
    return result


@dataclass(frozen=True)
class PrivateRetentionAtom:
    """One physically deduplicated, CMM-private residency object.

    ``resident_bytes`` and ``recovery_seconds`` are native-adapter outputs,
    but their units are component-neutral.  ``opaque_scope_digest`` is the
    private AMS/CMM join key and is never included in a public GMM quote.
    """

    component_instance_id: str
    opaque_scope_digest: str
    resident_bytes: int
    recovery_seconds: float
    root_weight: float
    lifecycle: str
    return_class: str
    frontier_relation: str
    semantic_epoch: int
    physical_state_digest: str
    attained_progress_ordinal: int = 0
    pending_request_count: int = 0

    def __post_init__(self) -> None:
        _text("component_instance_id", self.component_instance_id)
        _sha256("opaque_scope_digest", self.opaque_scope_digest)
        _nonnegative_int("resident_bytes", self.resident_bytes)
        if self.resident_bytes <= 0:
            raise SemanticRetentionPlanError("resident_bytes must be positive")
        _finite("recovery_seconds", self.recovery_seconds, nonnegative=True)
        _finite("root_weight", self.root_weight, nonnegative=True)
        if self.lifecycle not in {"LIVE", "SUSPENDED", "COMPLETED"}:
            raise SemanticRetentionPlanError("unsupported lifecycle")
        if self.return_class not in {"MUST", "MAY", "NEVER"}:
            raise SemanticRetentionPlanError("unsupported return_class")
        if self.frontier_relation not in {
            "ON_FRONTIER",
            "BLOCKS_FRONTIER",
            "OFF_FRONTIER",
        }:
            raise SemanticRetentionPlanError("unsupported frontier_relation")
        _nonnegative_int("semantic_epoch", self.semantic_epoch)
        _sha256("physical_state_digest", self.physical_state_digest)
        _nonnegative_int("attained_progress_ordinal", self.attained_progress_ordinal)
        _nonnegative_int("pending_request_count", self.pending_request_count)

    @property
    def exact_obligation(self) -> bool:
        # A calibrated recovery magnitude ranks exact obligations, but it is
        # not what makes a materialized MUST-resume lifecycle fact exact.  A
        # CMM may therefore honor such an obligation before a component-local
        # recovery profile is warm; in that case the zero-valued atoms are
        # selected only by the observed handoff/progress tie-breakers and
        # contribute no recovery seconds to the public GMM quote.
        return (
            self.lifecycle == "SUSPENDED"
            and self.return_class == "MUST"
            and self.frontier_relation in {"BLOCKS_FRONTIER", "ON_FRONTIER"}
            and self.root_weight > 0.0
        )

    @property
    def opportunistic_residency(self) -> bool:
        """Whether the atom may be retained without a MUST claim.

        This is deliberately a weak CMM hint: a scope must be suspended and
        have made observable progress, but no probability of another request
        is inferred.  The planner uses it only with residual bytes left after
        exact obligations.
        """

        return (
            self.lifecycle == "SUSPENDED"
            and self.return_class == "MAY"
            and self.frontier_relation in {"ON_FRONTIER", "OFF_FRONTIER"}
            # A waiting handoff is itself observed lifecycle evidence.  Some
            # child continuations have not accumulated an attained-progress
            # ordinal yet, but are already queued for a possible resume; they
            # should still compete for the bounded opportunistic set.
            and (
                self.attained_progress_ordinal > 0
                or self.pending_request_count > 0
            )
        )

    @property
    def avoided_recovery_seconds(self) -> float:
        if not self.exact_obligation:
            return 0.0
        return float(self.root_weight) * float(self.recovery_seconds)

    def to_private_mapping(self) -> Mapping[str, Any]:
        return {
            "component_instance_id": self.component_instance_id,
            "opaque_scope_digest": self.opaque_scope_digest,
            "resident_bytes": self.resident_bytes,
            "recovery_seconds": float(self.recovery_seconds),
            "root_weight": float(self.root_weight),
            "lifecycle": self.lifecycle,
            "return_class": self.return_class,
            "frontier_relation": self.frontier_relation,
            "semantic_epoch": self.semantic_epoch,
            "physical_state_digest": self.physical_state_digest,
            "attained_progress_ordinal": self.attained_progress_ordinal,
            "pending_request_count": self.pending_request_count,
        }


@dataclass(frozen=True)
class PrivateSemanticRetentionPlan:
    component_instance_id: str
    target_budget_bytes: int
    service_reserve_bytes: int
    retention_capacity_bytes: int
    selected_scope_digests: Tuple[str, ...]
    selected_resident_bytes: int
    selected_avoided_recovery_seconds: float
    admitted_exact_recovery_seconds: float
    residual_recovery_seconds: float
    semantic_epoch: int
    physical_state_digest: str
    atom_set_digest: str
    plan_digest: str

    def to_private_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.private-semantic-retention-plan.v1",
            "component_instance_id": self.component_instance_id,
            "target_budget_bytes": self.target_budget_bytes,
            "service_reserve_bytes": self.service_reserve_bytes,
            "retention_capacity_bytes": self.retention_capacity_bytes,
            "selected_scope_digests": list(self.selected_scope_digests),
            "selected_resident_bytes": self.selected_resident_bytes,
            "selected_avoided_recovery_seconds": (
                self.selected_avoided_recovery_seconds
            ),
            "admitted_exact_recovery_seconds": (self.admitted_exact_recovery_seconds),
            "residual_recovery_seconds": self.residual_recovery_seconds,
            "semantic_epoch": self.semantic_epoch,
            "physical_state_digest": self.physical_state_digest,
            "atom_set_digest": self.atom_set_digest,
            "plan_digest": self.plan_digest,
        }

    def public_cost_projection(self) -> Mapping[str, Any]:
        """The only retention fields that may contribute to a public quote."""

        return {
            "target_budget_bytes": self.target_budget_bytes,
            "recovery_debt_seconds": self.residual_recovery_seconds,
            "semantic_epoch": self.semantic_epoch,
            "physical_state_digest": self.physical_state_digest,
            "private_plan_digest": self.plan_digest,
        }


@dataclass(frozen=True)
class _State:
    used_bytes: int
    retained_incumbents: int
    pending_requests: int
    attained_progress: int
    value_seconds: float
    selected: Tuple[str, ...]


def _better(left: _State, right: _State) -> _State:
    """Choose the deterministic best state for an identical byte footprint."""

    # Recovery work is the quantity the private CMM actually avoids.  An
    # observed handoff is useful only when two scopes have the same recovery
    # value; otherwise one short queued request must not displace a long
    # parent prefix.
    left_key = (
        -left.value_seconds,
        -left.retained_incumbents,
        -left.pending_requests,
        -len(left.selected),
        -left.attained_progress,
        left.selected,
    )
    right_key = (
        -right.value_seconds,
        -right.retained_incumbents,
        -right.pending_requests,
        -len(right.selected),
        -right.attained_progress,
        right.selected,
    )
    return left if left_key <= right_key else right


def _prune(states: Mapping[int, _State]) -> dict[int, _State]:
    """Discard states dominated by a no-larger, no-lower-value state.

    Recovery value is the primary objective.  Observed pending handoffs are a
    deterministic tie-break, followed by attained progress.
    """

    result: dict[int, _State] = {}
    best_value = -math.inf
    best_incumbents = -1
    best_pending = -1
    best_selected_count = -1
    best_progress = -1
    for used, state in sorted(states.items()):
        if state.value_seconds > best_value + 1e-12 or (
            math.isclose(state.value_seconds, best_value, abs_tol=1e-12)
            and state.retained_incumbents > best_incumbents
        ) or (
            math.isclose(state.value_seconds, best_value, abs_tol=1e-12)
            and state.retained_incumbents == best_incumbents
            and state.pending_requests > best_pending
        ) or (
            math.isclose(state.value_seconds, best_value, abs_tol=1e-12)
            and state.retained_incumbents == best_incumbents
            and state.pending_requests == best_pending
            and len(state.selected) > best_selected_count
        ) or (
            math.isclose(state.value_seconds, best_value, abs_tol=1e-12)
            and state.retained_incumbents == best_incumbents
            and state.pending_requests == best_pending
            and len(state.selected) == best_selected_count
            and state.attained_progress > best_progress
        ):
            result[used] = state
            best_incumbents = state.retained_incumbents
            best_pending = state.pending_requests
            best_selected_count = len(state.selected)
            best_value = state.value_seconds
            best_progress = state.attained_progress
    return result


def lower_exact_semantic_retention_plan(
    *,
    component_instance_id: str,
    target_budget_bytes: int,
    service_reserve_bytes: int,
    atoms: Sequence[PrivateRetentionAtom],
    opportunistic_atoms: Sequence[PrivateRetentionAtom] = (),
    max_selected_scopes: int | None = None,
    incumbent_scope_digests: Sequence[str] = (),
) -> PrivateSemanticRetentionPlan:
    """Solve the exact finite retention problem for one target byte budget."""

    component = _text("component_instance_id", component_instance_id)
    target = _nonnegative_int("target_budget_bytes", target_budget_bytes)
    reserve = _nonnegative_int("service_reserve_bytes", service_reserve_bytes)
    if reserve > target:
        raise SemanticRetentionPlanError(
            "service reserve cannot exceed the target budget"
        )
    rows = tuple(atoms)
    optional_rows = tuple(opportunistic_atoms)
    if not rows:
        rows = optional_rows
    if not rows:
        raise SemanticRetentionPlanError("retention atom set must not be empty")
    if any(item.component_instance_id != component for item in rows):
        raise SemanticRetentionPlanError("retention atom component mismatch")
    scopes = [item.opaque_scope_digest for item in rows]
    if len(scopes) != len(set(scopes)):
        raise SemanticRetentionPlanError("retention atom scopes must be unique")
    optional_scopes = {item.opaque_scope_digest for item in optional_rows}
    if not optional_scopes.issubset(set(scopes)):
        raise SemanticRetentionPlanError(
            "opportunistic atoms must be included in the retention atom set"
        )
    incumbents = frozenset(
        _sha256("incumbent_scope_digest", item)
        for item in incumbent_scope_digests
    )
    epochs = {item.semantic_epoch for item in rows}
    physical = {item.physical_state_digest for item in rows}
    if len(epochs) != 1 or len(physical) != 1:
        raise SemanticRetentionPlanError(
            "retention atoms must share one semantic and physical epoch"
        )

    capacity = target - reserve
    if max_selected_scopes is not None:
        if (
            not isinstance(max_selected_scopes, int)
            or isinstance(max_selected_scopes, bool)
            or max_selected_scopes <= 0
        ):
            raise SemanticRetentionPlanError(
                "max_selected_scopes must be a positive integer"
            )
    eligible = tuple(
        sorted(
            (item for item in rows if item.exact_obligation),
            key=lambda item: item.opaque_scope_digest,
        )
    )
    states: dict[int, _State] = {
        0: _State(
            used_bytes=0,
            retained_incumbents=0,
            pending_requests=0,
            attained_progress=0,
            value_seconds=0.0,
            selected=(),
        )
    }
    for atom in eligible:
        next_states = dict(states)
        for state in states.values():
            if (
                max_selected_scopes is not None
                and len(state.selected) >= max_selected_scopes
            ):
                continue
            used = state.used_bytes + atom.resident_bytes
            if used > capacity:
                continue
            candidate = _State(
                used_bytes=used,
                retained_incumbents=(
                    state.retained_incumbents
                    + int(atom.opaque_scope_digest in incumbents)
                ),
                pending_requests=(
                    state.pending_requests + atom.pending_request_count
                ),
                attained_progress=(
                    state.attained_progress + atom.attained_progress_ordinal
                ),
                value_seconds=(state.value_seconds + atom.avoided_recovery_seconds),
                selected=tuple(sorted(state.selected + (atom.opaque_scope_digest,))),
            )
            prior = next_states.get(used)
            next_states[used] = (
                candidate if prior is None else _better(candidate, prior)
            )
        states = _prune(next_states)

    best = min(
        states.values(),
        key=lambda state: (
            -state.value_seconds,
            -state.retained_incumbents,
            -state.pending_requests,
            -len(state.selected),
            -state.attained_progress,
            state.used_bytes,
            state.selected,
        ),
    )
    # Optional continuation retention is intentionally a second pass.  It
    # cannot displace an exact obligation and it contributes no recovery value
    # to the public quote.  The deterministic density order is a local CMM
    # policy, not a future trajectory estimate.
    optional_selected: list[str] = []
    optional_used = 0
    remaining = capacity - best.used_bytes
    optional_candidates = sorted(
        (
            item
            for item in optional_rows
            if item.opportunistic_residency
            and item.opaque_scope_digest not in set(best.selected)
        ),
        key=lambda item: (
            # Optional atoms have no public recovery value.  Preserve a
            # feasible incumbent before using progress density to fill newly
            # available capacity, avoiding gratuitous lock-set churn between
            # otherwise equivalent CMM plans.
            0 if item.opaque_scope_digest in incumbents else 1,
            -float(item.attained_progress_ordinal)
            / max(1, int(item.resident_bytes)),
            -int(item.attained_progress_ordinal),
            int(item.resident_bytes),
            item.opaque_scope_digest,
        ),
    )
    for item in optional_candidates:
        if (
            max_selected_scopes is not None
            and len(best.selected) + len(optional_selected) >= max_selected_scopes
        ):
            break
        if optional_used + int(item.resident_bytes) > remaining:
            continue
        optional_selected.append(item.opaque_scope_digest)
        optional_used += int(item.resident_bytes)
    selected = tuple(sorted(best.selected + tuple(optional_selected)))
    # Keep the canonical numeric representation stable when ``eligible`` is
    # empty.  The CMM normalizer represents recovery seconds as floats before
    # recomputing the plan digest, so Python's integer zero from ``sum(())``
    # would otherwise make an otherwise valid release-all plan fail closed.
    total_value = sum(
        (item.avoided_recovery_seconds for item in eligible),
        0.0,
    )
    atom_set_digest = _digest(
        {
            "schema_version": "ame.private-retention-atom-set.v1",
            "component_instance_id": component,
            "atoms": [
                item.to_private_mapping()
                for item in sorted(rows, key=lambda item: item.opaque_scope_digest)
            ],
        }
    )
    body = {
        "schema_version": "ame.private-semantic-retention-plan.v1",
        "component_instance_id": component,
        "target_budget_bytes": target,
        "service_reserve_bytes": reserve,
        "retention_capacity_bytes": capacity,
        "selected_scope_digests": list(selected),
        "selected_resident_bytes": best.used_bytes + optional_used,
        "selected_avoided_recovery_seconds": best.value_seconds,
        "admitted_exact_recovery_seconds": total_value,
        "residual_recovery_seconds": max(0.0, total_value - best.value_seconds),
        "semantic_epoch": next(iter(epochs)),
        "physical_state_digest": next(iter(physical)),
        "atom_set_digest": atom_set_digest,
    }
    return PrivateSemanticRetentionPlan(
        component_instance_id=component,
        target_budget_bytes=target,
        service_reserve_bytes=reserve,
        retention_capacity_bytes=capacity,
        selected_scope_digests=selected,
        selected_resident_bytes=best.used_bytes + optional_used,
        selected_avoided_recovery_seconds=best.value_seconds,
        admitted_exact_recovery_seconds=total_value,
        residual_recovery_seconds=body["residual_recovery_seconds"],
        semantic_epoch=body["semantic_epoch"],
        physical_state_digest=body["physical_state_digest"],
        atom_set_digest=atom_set_digest,
        plan_digest=_digest(body),
    )


def make_empty_semantic_retention_plan(
    *,
    component_instance_id: str,
    target_budget_bytes: int,
    service_reserve_bytes: int,
    semantic_epoch: int,
    physical_state_digest: str,
) -> PrivateSemanticRetentionPlan:
    """Create a bound release-all plan when no exact obligation is resident."""

    component = _text("component_instance_id", component_instance_id)
    target = _nonnegative_int("target_budget_bytes", target_budget_bytes)
    reserve = _nonnegative_int("service_reserve_bytes", service_reserve_bytes)
    epoch = _nonnegative_int("semantic_epoch", semantic_epoch)
    physical = _sha256("physical_state_digest", physical_state_digest)
    if reserve > target:
        raise SemanticRetentionPlanError(
            "service reserve cannot exceed the target budget"
        )
    atom_set_digest = _digest(
        {
            "schema_version": "ame.private-retention-atom-set.v1",
            "component_instance_id": component,
            "atoms": [],
        }
    )
    body = {
        "schema_version": "ame.private-semantic-retention-plan.v1",
        "component_instance_id": component,
        "target_budget_bytes": target,
        "service_reserve_bytes": reserve,
        "retention_capacity_bytes": target - reserve,
        "selected_scope_digests": [],
        "selected_resident_bytes": 0,
        "selected_avoided_recovery_seconds": 0.0,
        "admitted_exact_recovery_seconds": 0.0,
        "residual_recovery_seconds": 0.0,
        "semantic_epoch": epoch,
        "physical_state_digest": physical,
        "atom_set_digest": atom_set_digest,
    }
    return PrivateSemanticRetentionPlan(
        component_instance_id=component,
        target_budget_bytes=target,
        service_reserve_bytes=reserve,
        retention_capacity_bytes=target - reserve,
        selected_scope_digests=(),
        selected_resident_bytes=0,
        selected_avoided_recovery_seconds=0.0,
        admitted_exact_recovery_seconds=0.0,
        residual_recovery_seconds=0.0,
        semantic_epoch=epoch,
        physical_state_digest=physical,
        atom_set_digest=atom_set_digest,
        plan_digest=_digest(body),
    )
