"""Temporal action gate for component-opaque expected-cost allocations.

The expected-cost allocator establishes *spatial* evidence at one observation
cut: a target has lower paired expected cost than the incumbent by more than
the declared switching margin.  This module adds orthogonal *temporal*
evidence.  It authorizes a physical action only after the same non-incumbent
target remains authorized at consecutive fresh cuts.

The gate deliberately consumes only the allocator's public result.  It does
not inspect tokens, sessions, cache objects, component types, or the private
certificates used to lower component quotes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping


class ExpectedCostActionGateError(ValueError):
    pass


@dataclass(frozen=True)
class PostActuationEvidence:
    """Public evidence that the previous byte action has been observed.

    Queue counters immediately after a capacity change contain both workload
    demand and work displaced by the controller's own action.  This cut is not
    an independent observation of a new workload phase.  The evidence gate
    uses only component-neutral arrival, completion, pending, and timestamp
    counters to wait until the induced work has made observable progress.
    """

    action_id: str | None
    status: str
    component_evidence: tuple[Mapping[str, Any], ...]

    @property
    def settled(self) -> bool:
        return self.status in {
            "NO_PENDING_ACTUATION",
            "POST_ACTUATION_EVIDENCE_SETTLED",
        }

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "gmm.post-actuation-evidence.v1",
            "action_id": self.action_id,
            "status": self.status,
            "settled": self.settled,
            "component_evidence": [dict(row) for row in self.component_evidence],
            "evidence_input": (
                "PUBLIC_ARRIVAL_COMPLETION_PENDING_COUNTERS"
            ),
            "policy": "RECEDING_ACTION_REQUIRES_SETTLED_CAUSAL_RESPONSE",
            "native_component_state_used": False,
            "component_type_used": False,
            "future_trace_suffix_used": False,
            "side_effects": False,
        }


class PostActuationEvidenceGate:
    """Close the loop only after the last action's response is observable.

    This is one uniform receding-horizon rule for every byte action, not a
    direction-reversal exception.  A liveness/service-feasibility repair may
    bypass it; ordinary optimization waits until public conservation counters
    show that action-induced work displacement has been serviced (or the
    affected component has drained).
    """

    def __init__(self) -> None:
        self._episode: dict[str, Any] | None = None
        self._latest = PostActuationEvidence(
            action_id=None,
            status="NO_PENDING_ACTUATION",
            component_evidence=(),
        )

    @staticmethod
    def _public_counters(row: Mapping[str, Any] | None) -> dict[str, int] | None:
        if not isinstance(row, Mapping):
            return None
        try:
            counters = {
                "arrival_count": int(row.get("arrival_count", 0) or 0),
                "completion_count": int(row.get("completion_count", 0) or 0),
                "pending_count": int(row.get("pending_count", 0) or 0),
                "last_update_ts_us": int(row.get("last_update_ts_us", 0) or 0),
            }
        except (TypeError, ValueError):
            return None
        if any(value < 0 for value in counters.values()):
            return None
        counters["in_flight_count"] = max(
            0, counters["arrival_count"] - counters["completion_count"]
        )
        counters["running_count_lower"] = max(
            0, counters["in_flight_count"] - counters["pending_count"]
        )
        return counters

    def mark_action(
        self,
        *,
        action_id: str,
        source_budget_bytes: Mapping[str, int],
        target_budget_bytes: Mapping[str, int],
        serving_info: Mapping[str, Any] | None,
        finished_at_monotonic_ns: int,
    ) -> None:
        if not str(action_id):
            raise ExpectedCostActionGateError("action_id must be nonempty")
        if set(source_budget_bytes) != set(target_budget_bytes):
            raise ExpectedCostActionGateError(
                "source and target component domains must match"
            )
        affected: dict[str, Any] = {}
        serving = serving_info if isinstance(serving_info, Mapping) else {}
        for component in sorted(source_budget_bytes):
            source = int(source_budget_bytes[component])
            target = int(target_budget_bytes[component])
            if source == target:
                continue
            affected[str(component)] = {
                "source_budget_bytes": source,
                "target_budget_bytes": target,
                "pre": self._public_counters(serving.get(component)),
                "anchor": None,
                "required_completions": None,
                "displacement_lower_bound": None,
            }
        if not affected:
            raise ExpectedCostActionGateError(
                "post-actuation evidence requires a nonempty byte action"
            )
        self._episode = {
            "action_id": str(action_id),
            "finished_at_monotonic_ns": int(finished_at_monotonic_ns),
            "components": affected,
        }
        self._latest = PostActuationEvidence(
            action_id=str(action_id),
            status="WAITING_FOR_FRESH_POST_ACTUATION_CUT",
            component_evidence=(),
        )

    def observe(
        self, serving_info: Mapping[str, Any] | None
    ) -> PostActuationEvidence:
        episode = self._episode
        if episode is None:
            self._latest = PostActuationEvidence(
                action_id=None,
                status="NO_PENDING_ACTUATION",
                component_evidence=(),
            )
            return self._latest

        serving = serving_info if isinstance(serving_info, Mapping) else {}
        rows: list[Mapping[str, Any]] = []
        all_settled = True
        action_finished_us = int(episode["finished_at_monotonic_ns"]) // 1_000
        for component, state in episode["components"].items():
            current = self._public_counters(serving.get(component))
            pre = state["pre"]
            fresh_after_action = bool(
                current is not None
                and current["last_update_ts_us"] > action_finished_us
                and (
                    pre is None
                    or current["last_update_ts_us"]
                    > pre["last_update_ts_us"]
                )
            )
            if not fresh_after_action:
                if pre is not None and pre["in_flight_count"] == 0:
                    rows.append(
                        {
                            "component_id": component,
                            "status": "IDLE_AT_ACTION_BOUNDARY",
                            "remaining_required_completions": 0,
                            "action_induced_work_displacement_lower_bound": 0,
                        }
                    )
                    continue
                all_settled = False
                rows.append(
                    {
                        "component_id": component,
                        "status": "WAITING_FOR_FRESH_COUNTERS",
                        "remaining_required_completions": None,
                        "action_induced_work_displacement_lower_bound": None,
                    }
                )
                continue

            anchor = state["anchor"]
            if anchor is None:
                anchor = dict(current)
                state["anchor"] = anchor
                if pre is None or (
                    current["arrival_count"] < pre["arrival_count"]
                    or current["completion_count"] < pre["completion_count"]
                ):
                    displacement = 0
                else:
                    new_arrivals = max(
                        0,
                        current["arrival_count"] - pre["arrival_count"],
                    )
                    completions = max(
                        0,
                        current["completion_count"]
                        - pre["completion_count"],
                    )
                    queue_jump = max(
                        0,
                        current["pending_count"]
                        - pre["pending_count"]
                        - new_arrivals,
                    )
                    running_drop = max(
                        0,
                        pre["running_count_lower"]
                        - current["running_count_lower"]
                        - completions,
                    )
                    displacement = max(queue_jump, running_drop)
                required = (
                    int(displacement)
                    if displacement > 0
                    else 1
                    if current["in_flight_count"] > 0
                    else 0
                )
                state["displacement_lower_bound"] = int(displacement)
                state["required_completions"] = int(required)

            required = int(state["required_completions"] or 0)
            completed_after_anchor = max(
                0,
                current["completion_count"]
                - anchor["completion_count"],
            )
            remaining = (
                0
                if current["in_flight_count"] == 0
                else max(0, required - completed_after_anchor)
            )
            settled = remaining == 0
            all_settled = all_settled and settled
            rows.append(
                {
                    "component_id": component,
                    "status": (
                        "CAUSAL_RESPONSE_OBSERVED"
                        if settled
                        else "WAITING_FOR_ACTION_EFFECT_SETTLEMENT"
                    ),
                    "source_budget_bytes": int(
                        state["source_budget_bytes"]
                    ),
                    "target_budget_bytes": int(
                        state["target_budget_bytes"]
                    ),
                    "action_induced_work_displacement_lower_bound": int(
                        state["displacement_lower_bound"] or 0
                    ),
                    "required_completions": required,
                    "observed_completions_after_anchor": (
                        completed_after_anchor
                    ),
                    "remaining_required_completions": remaining,
                    "current_in_flight_count": current["in_flight_count"],
                    "current_pending_count": current["pending_count"],
                }
            )

        status = (
            "POST_ACTUATION_EVIDENCE_SETTLED"
            if all_settled
            else "POST_ACTUATION_EVIDENCE_UNSETTLED"
        )
        self._latest = PostActuationEvidence(
            action_id=str(episode["action_id"]),
            status=status,
            component_evidence=tuple(rows),
        )
        if all_settled:
            self._episode = None
        return self._latest

    def to_mapping(self) -> Mapping[str, Any]:
        return self._latest.to_mapping()


def _nonnegative_finite(name: str, value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ExpectedCostActionGateError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or result < 0.0:
        raise ExpectedCostActionGateError(
            f"{name} must be finite and nonnegative"
        )
    return result


@dataclass(frozen=True)
class WaitingDebtBatchingCertificate:
    """Ski-rental certificate for progress toward a discrete service step."""

    observed_waiting_seconds_lower: float
    receiver_weighted_waiting_mass: float
    global_active_mass: float
    next_service_breakpoint_progress_fraction: float
    estimated_actions_to_breakpoint: int
    waiting_debt_root_seconds: float
    transition_cost_upper_root_seconds: float
    transition_upper_seconds: float
    service_feasible: bool
    status: str

    @property
    def authorized(self) -> bool:
        return self.status == "WAITING_DEBT_BATCH_AUTHORIZED"

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.waiting-debt-batching.v1",
            "observed_waiting_seconds_lower": (
                self.observed_waiting_seconds_lower
            ),
            "receiver_weighted_waiting_mass": (
                self.receiver_weighted_waiting_mass
            ),
            "global_active_mass": self.global_active_mass,
            "next_service_breakpoint_progress_fraction": (
                self.next_service_breakpoint_progress_fraction
            ),
            "estimated_actions_to_breakpoint": (
                self.estimated_actions_to_breakpoint
            ),
            "waiting_debt_root_seconds": self.waiting_debt_root_seconds,
            "transition_cost_upper_root_seconds": (
                self.transition_cost_upper_root_seconds
            ),
            "transition_upper_seconds": self.transition_upper_seconds,
            "service_feasible": self.service_feasible,
            "authorized": self.authorized,
            "status": self.status,
            "objective_unit": "WEIGHTED_ROOT_SECONDS",
            "native_component_state_used": False,
            "component_type_used": False,
            "future_trace_suffix_used": False,
            "side_effects": False,
        }


def certify_waiting_debt_batched_action(
    *,
    observed_waiting_seconds: float,
    accumulated_waiting_debt_root_seconds: float,
    receiver_weighted_waiting_mass: float,
    global_active_mass: float,
    next_service_breakpoint_progress_fraction: float | None,
    transition_upper_seconds: float,
    service_feasible: bool,
) -> WaitingDebtBatchingCertificate:
    """Compare accumulated flow-time debt with bounded resize setup cost.

    A projected byte move may make genuine progress toward a discrete service
    step without crossing it alone.  Strict breakpoint gating can then wait
    forever under a fragmented donor, whereas eagerly taking every available
    unit repeatedly pays resize setup.  This certificate is the deterministic
    ski-rental boundary between those extremes.  It uses only public weighted
    demand, normalized CMM progress, time, and the transition upper bound.
    """

    waiting = _nonnegative_finite(
        "observed waiting seconds", observed_waiting_seconds
    )
    waiting_debt = _nonnegative_finite(
        "accumulated waiting debt",
        accumulated_waiting_debt_root_seconds,
    )
    receiver = _nonnegative_finite(
        "receiver weighted waiting mass", receiver_weighted_waiting_mass
    )
    active = _nonnegative_finite("global active mass", global_active_mass)
    transition = _nonnegative_finite(
        "transition upper", transition_upper_seconds
    )
    if next_service_breakpoint_progress_fraction is None:
        progress = 0.0
        estimated_actions = 0
        status = "WAITING_DEBT_BATCH_PROGRESS_UNKNOWN"
    else:
        progress = _nonnegative_finite(
            "next service breakpoint progress",
            next_service_breakpoint_progress_fraction,
        )
        if progress <= 0.0 or progress >= 1.0:
            raise ExpectedCostActionGateError(
                "sub-breakpoint progress must lie strictly inside (0, 1)"
            )
        estimated_actions = int(math.ceil(1.0 / progress))
        status = "WAITING_DEBT_BATCH_WAITS"
    transition_cost = estimated_actions * transition * max(active, receiver)
    if not service_feasible:
        status = "WAITING_DEBT_BATCH_SERVICE_INFEASIBLE"
    elif (
        estimated_actions > 0
        and receiver > 0.0
        and waiting_debt >= transition_cost
    ):
        status = "WAITING_DEBT_BATCH_AUTHORIZED"
    return WaitingDebtBatchingCertificate(
        observed_waiting_seconds_lower=waiting,
        receiver_weighted_waiting_mass=receiver,
        global_active_mass=active,
        next_service_breakpoint_progress_fraction=progress,
        estimated_actions_to_breakpoint=estimated_actions,
        waiting_debt_root_seconds=waiting_debt,
        transition_cost_upper_root_seconds=transition_cost,
        transition_upper_seconds=transition,
        service_feasible=bool(service_feasible),
        status=status,
    )


@dataclass(frozen=True)
class ProjectedExpectedCostAction:
    """Amortization certificate for an action-time bounded target."""

    desired_improvement_seconds: float
    desired_movement_bytes: int
    projected_movement_bytes: int
    projected_improvement_seconds: float
    transition_upper_seconds: float
    material_service_breakpoint_required: bool
    material_service_breakpoint_crossed: bool | None
    service_feasible: bool
    expected_improvement_is_probe_credit: bool
    waiting_debt_batching_certificate: Mapping[str, Any] | None
    status: str

    @property
    def authorized(self) -> bool:
        return self.status in {
            "PROJECTED_ACTION_AUTHORIZED",
            "PROJECTED_PRESSURE_ACTION_AUTHORIZED_BY_SERVICE_BREAKPOINT",
            "PROJECTED_PRESSURE_ACTION_AUTHORIZED_BY_WAITING_DEBT",
        }

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.projected-expected-cost-action.v1",
            "desired_improvement_seconds": self.desired_improvement_seconds,
            "desired_movement_bytes": self.desired_movement_bytes,
            "projected_movement_bytes": self.projected_movement_bytes,
            "progress_fraction": (
                self.projected_movement_bytes / self.desired_movement_bytes
            ),
            "projected_improvement_seconds": (
                self.projected_improvement_seconds
            ),
            "transition_upper_seconds": self.transition_upper_seconds,
            "material_service_breakpoint_required": (
                self.material_service_breakpoint_required
            ),
            "material_service_breakpoint_crossed": (
                self.material_service_breakpoint_crossed
            ),
            "service_feasible": self.service_feasible,
            "expected_improvement_is_probe_credit": (
                self.expected_improvement_is_probe_credit
            ),
            "waiting_debt_batching_certificate": (
                self.waiting_debt_batching_certificate
            ),
            "authorized": self.authorized,
            "status": self.status,
            "native_component_state_used": False,
            "component_type_used": False,
            "side_effects": False,
        }


def certify_projected_expected_cost_action(
    *,
    desired_improvement_seconds: float,
    desired_movement_bytes: int,
    projected_movement_bytes: int,
    transition_upper_seconds: float,
    material_service_breakpoint_required: bool,
    material_service_breakpoint_crossed: bool | None,
    service_feasible: bool,
    expected_improvement_is_probe_credit: bool = False,
    waiting_debt_batching_certificate: WaitingDebtBatchingCertificate | None = None,
) -> ProjectedExpectedCostAction:
    """Authorize an action-time target from the evidence that selected its arm.

    The desired candidate is the only point whose expected root-flow cost was
    evaluated.  If action binding realizes fraction ``f`` of its byte move,
    the controller credits at most ``f`` of that point improvement.  This is a
    local first-order estimate, not a fabricated quote for the unquoted point.

    A warming materialized-pressure response is different: its declared
    ``improvement`` is a bounded probe credit, not a measured cost delta, so
    scaling it and comparing it to the same switching bound would make every
    strict partial projection mathematically impossible.  Both exact and
    partial pressure targets are useful only when the receiving CMM certifies
    a material public service breakpoint.  That opaque progress certificate
    becomes the authorization basis; the outer episode trust region and dwell
    still bound when and how far the action may move.
    """

    improvement = _nonnegative_finite(
        "desired improvement", desired_improvement_seconds
    )
    transition = _nonnegative_finite(
        "transition upper", transition_upper_seconds
    )
    if (
        isinstance(desired_movement_bytes, bool)
        or isinstance(projected_movement_bytes, bool)
        or int(desired_movement_bytes) <= 0
        or int(projected_movement_bytes) <= 0
        or int(projected_movement_bytes) > int(desired_movement_bytes)
        or (
            int(projected_movement_bytes) == int(desired_movement_bytes)
            and not expected_improvement_is_probe_credit
        )
    ):
        raise ExpectedCostActionGateError(
            "projected movement must be a strict partial move unless the "
            "desired improvement is probe credit"
        )
    fraction = float(projected_movement_bytes) / float(desired_movement_bytes)
    projected = improvement * fraction
    if not service_feasible:
        status = "PROJECTED_ACTION_SERVICE_INFEASIBLE"
    elif expected_improvement_is_probe_credit:
        if material_service_breakpoint_crossed is True:
            status = (
                "PROJECTED_PRESSURE_ACTION_AUTHORIZED_BY_SERVICE_BREAKPOINT"
            )
        elif (
            waiting_debt_batching_certificate is not None
            and waiting_debt_batching_certificate.authorized
        ):
            status = "PROJECTED_PRESSURE_ACTION_AUTHORIZED_BY_WAITING_DEBT"
        else:
            status = (
                "PROJECTED_PRESSURE_ACTION_WAITS_FOR_SERVICE_BREAKPOINT"
            )
    elif material_service_breakpoint_required and (
        material_service_breakpoint_crossed is not True
    ):
        status = "PROJECTED_ACTION_WAITS_FOR_SERVICE_BREAKPOINT"
    elif projected <= transition:
        status = "PROJECTED_ACTION_WAITS_FOR_AMORTIZATION"
    else:
        status = "PROJECTED_ACTION_AUTHORIZED"
    return ProjectedExpectedCostAction(
        desired_improvement_seconds=improvement,
        desired_movement_bytes=int(desired_movement_bytes),
        projected_movement_bytes=int(projected_movement_bytes),
        projected_improvement_seconds=projected,
        transition_upper_seconds=transition,
        material_service_breakpoint_required=bool(
            material_service_breakpoint_required
        ),
        material_service_breakpoint_crossed=(
            material_service_breakpoint_crossed
        ),
        service_feasible=bool(service_feasible),
        expected_improvement_is_probe_credit=bool(
            expected_improvement_is_probe_credit
        ),
        waiting_debt_batching_certificate=(
            None
            if waiting_debt_batching_certificate is None
            else waiting_debt_batching_certificate.to_mapping()
        ),
        status=status,
    )


@dataclass(frozen=True)
class PersistentExpectedCostAction:
    tick: int
    incumbent_candidate_id: str
    preferred_candidate_id: str
    authorized_candidate_id: str
    stable_cut_count: int
    required_stable_cuts: int
    expected_improvement_seconds: float
    required_improvement_seconds: float
    status: str

    @property
    def action_candidate_id(self) -> str | None:
        if self.status != "PERSISTENT_SWITCH_AUTHORIZED":
            return None
        return self.authorized_candidate_id

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.persistent-expected-cost-action.v1",
            "tick": self.tick,
            "incumbent_candidate_id": self.incumbent_candidate_id,
            "preferred_candidate_id": self.preferred_candidate_id,
            "authorized_candidate_id": self.authorized_candidate_id,
            "stable_cut_count": self.stable_cut_count,
            "required_stable_cuts": self.required_stable_cuts,
            "expected_improvement_seconds": self.expected_improvement_seconds,
            "required_improvement_seconds": self.required_improvement_seconds,
            "status": self.status,
            "action_candidate_id": self.action_candidate_id,
            "evidence": "PAIRED_SPATIAL_DOMINANCE_PLUS_TEMPORAL_PERSISTENCE",
            "native_component_state_exposed": False,
            "side_effects": False,
        }


class PersistentExpectedCostActionGate:
    """Require the same paired-cost authorization at consecutive cuts.

    ``observe`` is fail-closed: a missing tick, an uncertain allocation, an
    incumbent hold, or a target change resets the persistence certificate.
    ``mark_action_committed`` latches the gate after the experiment's one
    allowed first move.
    """

    def __init__(self, *, required_stable_cuts: int = 2) -> None:
        if (
            not isinstance(required_stable_cuts, int)
            or isinstance(required_stable_cuts, bool)
            or required_stable_cuts <= 0
        ):
            raise ExpectedCostActionGateError(
                "required_stable_cuts must be a positive integer"
            )
        self.required_stable_cuts = required_stable_cuts
        self._previous_tick: int | None = None
        self._stable_target: str | None = None
        self._stable_cut_count = 0
        self._action_committed = False

    def mark_action_committed(self) -> None:
        self._action_committed = True

    def observe(
        self,
        *,
        tick: int,
        allocation: Mapping[str, Any],
    ) -> PersistentExpectedCostAction:
        if not isinstance(tick, int) or isinstance(tick, bool) or tick <= 0:
            raise ExpectedCostActionGateError("tick must be a positive integer")
        if self._previous_tick is not None and tick <= self._previous_tick:
            raise ExpectedCostActionGateError("ticks must increase")

        incumbent = str(allocation.get("current_candidate_id") or "")
        preferred = str(allocation.get("preferred_candidate_id") or "")
        authorized = str(allocation.get("authorized_candidate_id") or "")
        if not incumbent or not preferred or not authorized:
            raise ExpectedCostActionGateError(
                "allocation candidate identities must be nonempty"
            )
        improvement = _nonnegative_finite(
            "expected improvement",
            allocation.get("expected_improvement_seconds"),
        )
        required = _nonnegative_finite(
            "required improvement",
            allocation.get("required_improvement_seconds"),
        )

        fresh = self._previous_tick is None or tick == self._previous_tick + 1
        spatially_authorized = bool(
            authorized == preferred
            and preferred != incumbent
            and improvement > required
            and allocation.get("status") == "EXPECTED_COST_SWITCH_AUTHORIZED"
        )
        if (
            spatially_authorized
            and fresh
            and preferred == self._stable_target
        ):
            self._stable_cut_count += 1
        elif spatially_authorized:
            self._stable_target = preferred
            self._stable_cut_count = 1
        else:
            self._stable_target = None
            self._stable_cut_count = 0
        self._previous_tick = tick

        if self._action_committed:
            status = "FIRST_MOVE_ALREADY_COMMITTED"
        elif not spatially_authorized:
            status = "SPATIAL_EVIDENCE_INSUFFICIENT"
        elif self._stable_cut_count < self.required_stable_cuts:
            status = "WAITING_FOR_TEMPORAL_PERSISTENCE"
        else:
            status = "PERSISTENT_SWITCH_AUTHORIZED"
        return PersistentExpectedCostAction(
            tick=tick,
            incumbent_candidate_id=incumbent,
            preferred_candidate_id=preferred,
            authorized_candidate_id=authorized,
            stable_cut_count=self._stable_cut_count,
            required_stable_cuts=self.required_stable_cuts,
            expected_improvement_seconds=improvement,
            required_improvement_seconds=required,
            status=status,
        )
