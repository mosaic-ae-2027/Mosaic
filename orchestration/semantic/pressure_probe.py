"""Component-opaque liveness probe for a temporarily unavailable cost surface.

The ordinary Full allocator is deliberately fail-closed when a component
cannot provide a finite recovery quote.  Under a live agent workload that can
turn into a liveness failure: a component that just became the busy stage may
need bytes, while the old donor's newly observed recovery effect is still
unprofiled.  This module does not invent a component cost.  It projects the
public materialized-progress pressure onto the physically advertised lattice.
When residency blocks every aligned move, the default is a component-opaque
hold.  A larger bounded move is permitted only when the public PL/CMM cut
explicitly advertises an arrival-safe minimum budget for the protected
components.  A snapshot-level eviction preview alone is not sufficient
authorization: it does not certify that future arrivals can be admitted at the
smaller budget.

The probe is therefore a bounded *semantic liveness* action, not an OS
optimization decision.  The controller uses it only when the public CMM
candidate preview says the target is physically available and the normal Full
quote is unavailable.  Fresh CMM stamps and the journal transaction remain the
final safety authority.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


class MaterializedPressureProbeError(ValueError):
    pass


_EPS = 1e-12


@dataclass(frozen=True)
class PublicBacklogSignal:
    """Component-neutral evidence that one public service queue is dominant.

    The GMM consumes only the common CMM service contract: the number of
    requests that are already waiting at each component.  It neither inspects
    request/token sizes nor assigns a component-specific meaning to the
    counters.  The signal is deliberately ordinal.  It authorizes a PL
    pressure response only after a visible queue difference is materialized;
    it is not a fitted throughput model.
    """

    pending_by_component: Mapping[str, float]
    normalized_pending_by_component: Mapping[str, float]
    maximum_pending: float
    minimum_pending: float
    pending_imbalance: float
    maximum_normalized_pending: float
    minimum_normalized_pending: float
    normalized_pending_imbalance: float
    receiver_component_ids: tuple[str, ...]
    donor_component_ids: tuple[str, ...]
    threshold: float
    active: bool

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.public-backlog-signal.v2",
            "pending_by_component": dict(sorted(self.pending_by_component.items())),
            "normalized_pending_by_component": dict(
                sorted(self.normalized_pending_by_component.items())
            ),
            "maximum_pending": self.maximum_pending,
            "minimum_pending": self.minimum_pending,
            "pending_imbalance": self.pending_imbalance,
            "maximum_normalized_pending": self.maximum_normalized_pending,
            "minimum_normalized_pending": self.minimum_normalized_pending,
            "normalized_pending_imbalance": self.normalized_pending_imbalance,
            "receiver_component_ids": list(self.receiver_component_ids),
            "donor_component_ids": list(self.donor_component_ids),
            "threshold": self.threshold,
            "threshold_unit": "EQUAL_SHARE_NORMALIZED_PENDING_REQUESTS",
            "active": self.active,
            "component_native_state_used": False,
            "component_type_used": False,
            "future_trace_suffix_used": False,
        }


def public_backlog_signal(
    serving_info: Mapping[str, Any] | None,
    *,
    component_ids: Sequence[str],
    minimum_pending_imbalance: float,
    current_budget_bytes: Mapping[str, Any] | None = None,
) -> PublicBacklogSignal:
    """Close a budget-normalized backlog signal over the public domain.

    Raw queue length is not comparable after GMM has made the component
    shares asymmetric: 40 waiting requests behind 14 GiB represent much more
    service pressure than 40 behind 35 GiB.  Normalize each public pending
    count to the equal-share budget before selecting receiver/donor direction.
    This is the MaxWeight ``q / share`` pressure already used by downstream
    admission, expressed in request-equivalent units so the existing ordinal
    threshold remains meaningful.  No component-native capacity or request
    size enters the signal.
    """

    try:
        threshold = float(minimum_pending_imbalance)
    except (TypeError, ValueError) as exc:
        raise MaterializedPressureProbeError(
            "minimum pending imbalance must be numeric"
        ) from exc
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise MaterializedPressureProbeError(
            "minimum pending imbalance must be finite and positive"
        )
    domain = tuple(sorted({str(component) for component in component_ids}))
    if len(domain) < 2:
        raise MaterializedPressureProbeError(
            "backlog signal requires at least two components"
        )
    if not isinstance(serving_info, Mapping):
        raise MaterializedPressureProbeError("serving info is unavailable")
    pending: dict[str, float] = {}
    for component in domain:
        row = serving_info.get(component)
        if not isinstance(row, Mapping):
            raise MaterializedPressureProbeError(
                "serving info omits the component domain"
            )
        value = _mass(row.get("pending_count", 0.0))
        pending[component] = value
    if current_budget_bytes is None:
        normalized = dict(pending)
    else:
        if set(str(item) for item in current_budget_bytes) != set(domain):
            raise MaterializedPressureProbeError(
                "backlog budget domain differs from component domain"
            )
        budgets = {
            component: int(current_budget_bytes[component])
            for component in domain
        }
        if any(value <= 0 for value in budgets.values()):
            raise MaterializedPressureProbeError(
                "backlog budgets must be positive"
            )
        equal_share = sum(budgets.values()) / float(len(domain))
        normalized = {
            component: pending[component] * equal_share / budgets[component]
            for component in domain
        }
    high = max(pending.values())
    low = min(pending.values())
    imbalance = high - low
    normalized_high = max(normalized.values())
    normalized_low = min(normalized.values())
    normalized_imbalance = normalized_high - normalized_low
    # A difference alone is insufficient when every queue is nearly empty.
    # Requiring the high queue itself to reach the same threshold makes the
    # trigger scale-free across component types and suppresses single-request
    # arrival noise.
    active = (
        normalized_high >= threshold
        and normalized_imbalance >= threshold
    )
    return PublicBacklogSignal(
        pending_by_component=pending,
        normalized_pending_by_component=normalized,
        maximum_pending=high,
        minimum_pending=low,
        pending_imbalance=imbalance,
        maximum_normalized_pending=normalized_high,
        minimum_normalized_pending=normalized_low,
        normalized_pending_imbalance=normalized_imbalance,
        receiver_component_ids=tuple(
            component
            for component in domain
            if normalized[component] == normalized_high
        ),
        donor_component_ids=tuple(
            component
            for component in domain
            if normalized[component] == normalized_low
        ),
        threshold=threshold,
        active=active,
    )


def _mass(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise MaterializedPressureProbeError("pressure mass must be numeric") from exc
    if not math.isfinite(result) or result < 0.0:
        raise MaterializedPressureProbeError("pressure mass must be finite and nonnegative")
    return result


def _vectors(
    candidate_budgets: Mapping[str, Mapping[str, Any]],
    *,
    current_candidate_id: str,
    available_candidate_ids: Sequence[str],
) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    if current_candidate_id not in candidate_budgets:
        raise MaterializedPressureProbeError("candidate domain omits incumbent")
    current = {
        str(component): int(value)
        for component, value in candidate_budgets[current_candidate_id].items()
    }
    if not current or any(value <= 0 for value in current.values()):
        raise MaterializedPressureProbeError("incumbent budget vector is invalid")
    vectors: dict[str, dict[str, int]] = {}
    allowed = set(str(item) for item in available_candidate_ids)
    allowed.add(current_candidate_id)
    for candidate in sorted(allowed):
        raw = candidate_budgets.get(candidate)
        if not isinstance(raw, Mapping):
            continue
        vector = {str(component): int(value) for component, value in raw.items()}
        if set(vector) != set(current) or any(value <= 0 for value in vector.values()):
            continue
        vectors[candidate] = vector
    return current, vectors


def budget_transport_bytes(
    current_budget_bytes: Mapping[str, Any],
    target_budget_bytes: Mapping[str, Any],
) -> int:
    """Return component-opaque bytes transported by one budget update.

    A byte transferred from one component to another appears twice in the
    L1 distance between budget vectors: once at the donor and once at the
    receiver.  Charging that distance against an episode trust region makes a
    fixed-pool transfer of ``X`` bytes consume ``2X`` bytes of credit.  The
    physical control action moves only ``X`` bytes.

    Summing positive and negative deltas separately and taking their maximum
    counts a donor-to-receiver transfer once while still charging bytes added
    from, or returned to, the pool reserve.  The definition depends only on
    public byte budgets; it does not expose component type or private memory
    semantics to the GMM.
    """

    if (
        not isinstance(current_budget_bytes, Mapping)
        or not isinstance(target_budget_bytes, Mapping)
        or not current_budget_bytes
        or set(current_budget_bytes) != set(target_budget_bytes)
    ):
        raise MaterializedPressureProbeError(
            "budget transport domains must be equal and nonempty"
        )
    increases = 0
    decreases = 0
    for component in current_budget_bytes:
        current = current_budget_bytes[component]
        target = target_budget_bytes[component]
        if (
            not isinstance(current, int)
            or isinstance(current, bool)
            or not isinstance(target, int)
            or isinstance(target, bool)
            or current <= 0
            or target <= 0
        ):
            raise MaterializedPressureProbeError(
                "budget transport values must be positive integer bytes"
            )
        delta = target - current
        increases += max(0, delta)
        decreases += max(0, -delta)
    return max(increases, decreases)


def materialized_pressure(
    frontier: Mapping[str, Any],
) -> Mapping[str, float]:
    """Return the public materialized remaining-route pressure per component."""

    raw_progress = frontier.get("progress_mass")
    if not isinstance(raw_progress, Mapping):
        raise MaterializedPressureProbeError("frontier lacks progress_mass")
    progress = {str(component): _mass(value) for component, value in raw_progress.items()}
    raw_edges = frontier.get(
        "must_return_root_mass_by_edge",
        frontier.get("exact_return_root_mass_by_edge", []),
    )
    if not isinstance(raw_edges, list):
        raise MaterializedPressureProbeError("frontier return edges are malformed")
    outgoing = {component: 0.0 for component in progress}
    for edge in raw_edges:
        if not isinstance(edge, Mapping):
            raise MaterializedPressureProbeError("frontier return edge is malformed")
        source = str(edge.get("source_component_id") or "")
        # A return edge can be visible while its source has no currently
        # runnable continuation (the source is between calls).  Keep that
        # source as a sparse zero-progress component; the budget-domain check
        # in ``choose_materialized_pressure_probe`` still rejects genuinely
        # unknown component identities.
        outgoing.setdefault(source, 0.0)
        outgoing[source] += _mass(edge.get("root_mass"))
    # The same lower-bound subtraction used by MATERIALIZED_REMAINING_ROUTE;
    # unlike ROUTE_EDGE_ONLY it retains current runnable pressure on the
    # downstream component when an upstream return obligation is latent.
    return {
        component: max(0.0, mass - outgoing.get(component, 0.0) / 2.0)
        for component, mass in progress.items()
    }


def residency_protected_components(
    frontier: Mapping[str, Any],
) -> tuple[str, ...]:
    """Return components whose public return state must not be shrunk by a probe.

    A probe is used only while the normal Full recovery-cost surface is
    unavailable.  In that situation a byte move that shrinks a component
    carrying suspended continuations would silently assume that evicting and
    later restoring those continuations is free.  The global allocator does
    not inspect the component's private cache representation; it only uses
    the PL frontier's component-neutral ``residency_mass`` and the target of a
    public MUST_RETURN edge.  Residency is therefore a hard admission signal
    for this fallback: the probe holds unless the same public cut contains an
    explicit ``residency_bounded_override`` authorization emitted by the
    PL/CMM boundary.  The CMM transaction remains the final physical
    feasibility authority after that authorization.
    """

    protected: set[str] = set()
    raw_residency = frontier.get("residency_mass", {})
    if raw_residency is not None:
        if not isinstance(raw_residency, Mapping):
            raise MaterializedPressureProbeError(
                "frontier residency_mass is malformed"
            )
        for component, value in raw_residency.items():
            if _mass(value) > _EPS:
                protected.add(str(component))
    raw_edges = frontier.get(
        "must_return_root_mass_by_edge",
        frontier.get("exact_return_root_mass_by_edge", []),
    )
    if not isinstance(raw_edges, list):
        raise MaterializedPressureProbeError("frontier return edges are malformed")
    for edge in raw_edges:
        if not isinstance(edge, Mapping):
            raise MaterializedPressureProbeError("frontier return edge is malformed")
        target = str(edge.get("target_component_id") or "")
        if not target:
            raise MaterializedPressureProbeError("frontier return edge target is invalid")
        if _mass(edge.get("root_mass")) > _EPS:
            protected.add(target)
    return tuple(sorted(protected))


@dataclass(frozen=True)
class MaterializedPressureProbe:
    current_candidate_id: str
    target_candidate_id: str | None
    movement_bytes: int
    alignment: float
    pressure: Mapping[str, float]
    direction_vector: tuple[tuple[str, int], ...]
    status: str
    protected_component_ids: tuple[str, ...] = ()
    blocked_candidate_ids: tuple[str, ...] = ()
    residency_override: bool = False
    reserve_trust_region_bytes: int = 0
    public_queue_load: Mapping[str, float] = field(default_factory=dict)
    queue_direction_guard: bool = False
    queue_balance_guard: bool = False
    queue_balance_blocked_candidate_ids: tuple[str, ...] = ()
    # ``alignment`` is the ranking credit used by the fallback selector.  A
    # queue-forward candidate may receive epsilon credit when the current PL
    # cut is silent.  Preserve the raw centered PL dot product separately so
    # the controller can distinguish silence from genuine semantic support or
    # opposition when maintaining an already-established episode.
    semantic_alignment: float | None = None

    @property
    def direction(self) -> tuple[tuple[str, int], ...] | None:
        if self.target_candidate_id is None:
            return None
        return self.direction_vector

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.materialized-pressure-probe.v1",
            "current_candidate_id": self.current_candidate_id,
            "target_candidate_id": self.target_candidate_id,
            "movement_bytes": self.movement_bytes,
            "alignment_root_bytes": self.alignment,
            "semantic_alignment_root_bytes": (
                self.alignment
                if self.semantic_alignment is None
                else self.semantic_alignment
            ),
            "direction": [
                {"component_id": component, "sign": sign}
                for component, sign in self.direction_vector
            ],
            "pressure": dict(sorted(self.pressure.items())),
            "status": self.status,
            "residency_protected_component_ids": list(self.protected_component_ids),
            "residency_blocked_candidate_ids": list(self.blocked_candidate_ids),
            "residency_bounded_override": self.residency_override,
            "reserve_trust_region_bytes": self.reserve_trust_region_bytes,
            "reserve_trust_region_used": self.status
            == "SEMANTIC_RESERVE_BOUNDED_PROBE",
            "public_queue_load": dict(sorted(self.public_queue_load.items())),
            "os_queue_direction_guard": self.queue_direction_guard,
            "os_queue_no_crossover_guard": self.queue_balance_guard,
            "os_queue_crossover_blocked_candidate_ids": list(
                self.queue_balance_blocked_candidate_ids
            ),
            "residency_floor_bounded": self.status
            == "SEMANTIC_RESIDENCY_FLOOR_BOUNDED_PROBE",
            "component_native_state_used": False,
            "component_type_used": False,
            "page_count_used": False,
            "future_trace_suffix_used": False,
            "branch_probability_used": False,
            "side_effects": False,
        }


def choose_materialized_pressure_probe(
    *,
    frontier: Mapping[str, Any],
    candidate_budgets: Mapping[str, Mapping[str, Any]],
    current_candidate_id: str,
    available_candidate_ids: Sequence[str],
    minimum_target_budget_bytes: Mapping[str, Any] | None = None,
    current_reserve_bytes: int = 0,
    maximum_protected_shrink_fraction: float = 0.0,
    maximum_movement_bytes: int | None = None,
    batch_floor_safe_move: bool = False,
    serving_info: Mapping[str, Any] | None = None,
    queue_direction_threshold: float = 2.0,
) -> MaterializedPressureProbe:
    """Choose a public-pressure-aligned candidate from the CMM domain."""

    if not isinstance(batch_floor_safe_move, bool):
        raise MaterializedPressureProbeError(
            "floor-safe batching authorization must be boolean"
        )

    current, vectors = _vectors(
        candidate_budgets,
        current_candidate_id=current_candidate_id,
        available_candidate_ids=available_candidate_ids,
    )
    # A concurrent agent cut may contain runnable continuations for only one
    # component (e.g. the parent model while the child model is between
    # calls).  ``progress_mass`` is therefore a sparse public observation,
    # whereas the budget vector necessarily covers every admitted component.
    # Missing components have zero *materialized* pressure; an unknown
    # component remains a schema error because it cannot be mapped safely to
    # the advertised budget vector.
    observed_pressure = materialized_pressure(frontier)
    protected_components = residency_protected_components(frontier)
    unknown = set(observed_pressure) - set(current)
    if unknown:
        raise MaterializedPressureProbeError(
            "pressure contains components outside the budget domain: "
            + ",".join(sorted(unknown))
        )
    pressure = {
        component: float(observed_pressure.get(component, 0.0))
        for component in current
    }
    # Allocation direction is a relative question.  Candidate lattices may
    # also move bytes out of the pool reserve, so raw ``pressure dot delta``
    # incorrectly treats common-mode component growth as evidence favoring a
    # receiver even when every component has identical PL pressure.  Center
    # the pressure vector before projection: OS/CMM may value total elastic
    # capacity, while PL contributes only the cross-component direction.
    mean_pressure = sum(pressure.values()) / len(pressure)
    relative_pressure = {
        component: pressure[component] - mean_pressure
        for component in current
    }
    # The fallback probe is used exactly while the measured recovery surface
    # is warming.  PL pressure can then legitimately lag a phase transition:
    # the next agent stage may already have a public serving backlog while
    # its materialized frontier is still sparse.  Use OS queue state only as
    # a directional safety guard, never as a component-specific cost model.
    raw_queue_load: dict[str, float] = {}
    if serving_info is not None:
        if not isinstance(serving_info, Mapping):
            raise MaterializedPressureProbeError("serving info is malformed")
        for component in current:
            raw = serving_info.get(component)
            if not isinstance(raw, Mapping):
                continue
            try:
                pending = max(0.0, float(raw.get("pending_count", 0.0)))
                inflight = max(
                    0.0,
                    float(
                        raw.get(
                            "in_flight_count",
                            raw.get("running_count", 0.0),
                        )
                    ),
                )
            except (TypeError, ValueError) as exc:
                raise MaterializedPressureProbeError(
                    "serving queue counters must be numeric"
                ) from exc
            load = pending + inflight
            if not math.isfinite(load):
                raise MaterializedPressureProbeError(
                    "serving queue counters must be finite"
                )
            raw_queue_load[component] = load
    # Absolute queue counts are not comparable once the allocator has already
    # changed the budget split.  A component with 60 requests behind 12 GiB is
    # more congested than one with 80 requests behind 32 GiB, even though the
    # latter has the larger raw queue.  Normalize by the incumbent byte share,
    # and multiply by the fixed component pool so the threshold remains in a
    # request-like, scale-independent unit.  This is the MaxWeight pressure of
    # the public service queue per allocated resource share; it uses neither
    # component type nor private CMM state.
    component_pool_bytes = sum(current.values())
    queue_load = {
        component: load * component_pool_bytes / float(current[component])
        for component, load in raw_queue_load.items()
    }
    try:
        queue_threshold = float(queue_direction_threshold)
    except (TypeError, ValueError) as exc:
        raise MaterializedPressureProbeError(
            "queue direction threshold must be numeric"
        ) from exc
    if not math.isfinite(queue_threshold) or queue_threshold < 0.0:
        raise MaterializedPressureProbeError(
            "queue direction threshold must be finite and nonnegative"
        )
    queue_guard = False
    queue_high: str | None = None
    queue_low: str | None = None
    if len(queue_load) >= 2:
        queue_high = max(queue_load, key=queue_load.get)
        queue_low = min(queue_load, key=queue_load.get)
        queue_guard = (
            queue_load[queue_high] - queue_load[queue_low] >= queue_threshold
        )
    if int(current_reserve_bytes) < 0:
        raise MaterializedPressureProbeError(
            "current reserve trust region must be nonnegative"
        )
    reserve_trust_region_bytes = int(current_reserve_bytes)
    if maximum_movement_bytes is not None and (
        not isinstance(maximum_movement_bytes, int)
        or isinstance(maximum_movement_bytes, bool)
        or maximum_movement_bytes <= 0
    ):
        raise MaterializedPressureProbeError(
            "maximum movement bytes must be positive when set"
        )
    try:
        protected_shrink_fraction = float(maximum_protected_shrink_fraction)
    except (TypeError, ValueError) as exc:
        raise MaterializedPressureProbeError(
            "protected shrink fraction must be numeric"
        ) from exc
    if not math.isfinite(protected_shrink_fraction) or not (
        0.0 <= protected_shrink_fraction <= 1.0
    ):
        raise MaterializedPressureProbeError(
            "protected shrink fraction must be between zero and one"
        )
    floors = minimum_target_budget_bytes or {}
    if not isinstance(floors, Mapping):
        raise MaterializedPressureProbeError(
            "minimum target budget floor is malformed"
        )
    normalized_floors = {
        str(component): int(value)
        for component, value in floors.items()
    }
    if any(
        component not in current or value <= 0
        for component, value in normalized_floors.items()
    ):
        raise MaterializedPressureProbeError(
            "minimum target budget floor is invalid"
        )

    options = []
    safe_options = []
    reserve_bounded_options = []
    fraction_bounded_options = []
    blocked_candidates = []
    queue_blocked_candidates = []
    queue_balance_blocked_candidates = []
    for candidate, target in vectors.items():
        if candidate == current_candidate_id:
            continue
        deltas = {component: target[component] - current[component] for component in current}
        queue_reverse = bool(
            queue_guard
            and queue_high is not None
            and queue_low is not None
            and deltas.get(queue_high, 0) < 0
            and deltas.get(queue_low, 0) > 0
        )
        if queue_reverse:
            # Never drain the most backlogged public component into the least
            # backlogged one during cost-surface warm-up.  This is a veto,
            # not an extra objective, so a fresh quote can later override it.
            queue_blocked_candidates.append(candidate)
            continue
        queue_forward = bool(
            queue_guard
            and queue_high is not None
            and queue_low is not None
            and deltas.get(queue_high, 0) > 0
            and deltas.get(queue_low, 0) < 0
        )
        # MaxWeight gives a direction at the incumbent, not permission to
        # jump past its pressure-balance surface.  Re-evaluate the same
        # component-neutral q/share pressure at the candidate byte vector.
        # When both sides remain active, reject a target that would make the
        # current receiver less congested than the donor by more than the
        # ordinal guard threshold.  If the donor is idle its projected load
        # remains zero, so a large one-sided response is still permitted.
        target_queue_load = {
            component: raw_queue_load[component]
            * component_pool_bytes
            / float(target[component])
            for component in raw_queue_load
        }
        queue_pressure_crossover = bool(
            queue_forward
            and queue_high is not None
            and queue_low is not None
            and target_queue_load.get(queue_high, 0.0) + queue_threshold
            < target_queue_load.get(queue_low, 0.0)
        )
        if queue_pressure_crossover:
            queue_blocked_candidates.append(candidate)
            queue_balance_blocked_candidates.append(candidate)
            continue
        protected_shrink = any(
            component in protected_components and delta < 0
            for component, delta in deltas.items()
        )
        protected_shrink_bytes = sum(
            -delta
            for component, delta in deltas.items()
            if component in protected_components and delta < 0
        )
        above_public_floor = bool(normalized_floors) and all(
            component not in protected_components
            or component in normalized_floors
            and target[component] >= normalized_floors[component]
            for component in current
        )
        reserve_bounded = bool(
            protected_shrink
            and above_public_floor
            and reserve_trust_region_bytes > 0
            and protected_shrink_bytes <= reserve_trust_region_bytes
        )
        fraction_bounded = bool(
            protected_shrink
            and above_public_floor
            and protected_shrink_fraction > 0.0
            and all(
                delta >= 0
                or component not in protected_components
                or -delta
                <= int(current[component] * protected_shrink_fraction)
                for component, delta in deltas.items()
            )
        )
        if protected_shrink and not reserve_bounded and not fraction_bounded:
            blocked_candidates.append(candidate)
        movement = budget_transport_bytes(current, target)
        semantic_alignment = sum(
            relative_pressure[component] * deltas[component]
            for component in current
        )
        if movement <= 0 or (
            semantic_alignment <= _EPS and not queue_forward
        ):
            continue
        # If the public queue is severely imbalanced and PL pressure has not
        # caught up with the phase transition, permit a forward liveness move
        # with a minimal positive ranking credit.  The queue remains a
        # directional guard; it does not become a component-specific cost.
        alignment = semantic_alignment
        if queue_forward and semantic_alignment <= _EPS:
            alignment = _EPS
        direction = tuple(
            sorted(
                (component, (delta > 0) - (delta < 0))
                for component, delta in deltas.items()
                if delta
            )
        )
        row = (
            movement,
            -alignment,
            candidate,
            alignment,
            direction,
            protected_shrink,
            protected_shrink_bytes,
            semantic_alignment,
        )
        options.append(row)
        if not protected_shrink:
            safe_options.append(row)
        elif reserve_bounded:
            reserve_bounded_options.append(row)
        elif fraction_bounded:
            fraction_bounded_options.append(row)
    # The episode-level trust region is part of candidate selection, not just
    # a post-selection veto.  Otherwise the largest fractional candidate can
    # exceed the cumulative cap while smaller physically advertised neighbors
    # are available, causing a permanent HOLD instead of a bounded probe.
    if maximum_movement_bytes is not None:
        options = [row for row in options if row[0] <= maximum_movement_bytes]
        safe_options = [
            row for row in safe_options if row[0] <= maximum_movement_bytes
        ]
        reserve_bounded_options = [
            row
            for row in reserve_bounded_options
            if row[0] <= maximum_movement_bytes
        ]
        fraction_bounded_options = [
            row
            for row in fraction_bounded_options
            if row[0] <= maximum_movement_bytes
        ]
    if not options:
        return MaterializedPressureProbe(
            current_candidate_id=current_candidate_id,
            target_candidate_id=None,
            movement_bytes=0,
            alignment=0.0,
            pressure=pressure,
            direction_vector=(),
            status="SEMANTIC_PROBE_HOLD",
            protected_component_ids=protected_components,
            blocked_candidate_ids=tuple(
                sorted(set(blocked_candidates) | set(queue_blocked_candidates))
            ),
            public_queue_load=queue_load,
            queue_direction_guard=queue_guard,
            queue_balance_guard=bool(queue_balance_blocked_candidates),
            queue_balance_blocked_candidate_ids=tuple(
                sorted(queue_balance_blocked_candidates)
            ),
        )
    # A non-zero global reserve defines a component-neutral trust-region
    # radius.  If a CMM-advertised target remains above the public admission
    # floor, allow at most that many bytes of protected-residency shrink.  This
    # prevents PL return-residency from becoming an absolute veto while the
    # pressured component is visibly starving.  Choose the farthest aligned
    # point inside the trust region so that a geometric candidate lattice does
    # not consume the whole workload phase in minimum-page probes.
    # When a scale-free fractional trust region is also active, evaluate the
    # union of both trust regions so a small residual pool reserve (e.g. one
    # allocation unit of rounding slack) does not shadow a valid fractional
    # receding-horizon step and clamp the episode search radius.
    if reserve_bounded_options or fraction_bounded_options:
        bounded_options = reserve_bounded_options + fraction_bounded_options
        selected = max(
            bounded_options,
            key=lambda row: (row[0], row[3], row[2]),
        )
        if selected in reserve_bounded_options:
            reserve_override = True
        else:
            fraction_override = True
    # Otherwise prefer the farthest aligned move that leaves public return
    # residency untouched.  This branch has no semantic recovery debt to
    # protect: every shrinking component has advertised zero public
    # residency at this cut.  Walking the geometric lattice one edge at a
    # time would repeatedly pay the transaction setup/synchronization cost
    # without adding safety.  The caller has already intersected this set
    # with the remaining episode-level movement trust region, and every
    # committed move is followed by a fresh PL/CMM observation.  Therefore
    # use the largest safe, pressure-aligned step inside that trust region.
    # A CMM snapshot may say that a shrink is currently evictable while saying
    # nothing about admission of the next request.  Do not turn that
    # snapshot-level fact into an allocator-side override.  A future CMM/PL
    # implementation can explicitly authorize the bounded path by publishing
    # an arrival-safe minimum budget for each protected component.  The floor
    # is an opaque public capability, not a model/page-specific policy input.
    elif safe_options:
        selected = max(
            safe_options,
            key=lambda row: (row[0], row[3], row[2]),
        )
    else:
        if (
            not normalized_floors
            or any(
                component not in normalized_floors
                for component in protected_components
            )
        ):
            floor_options = []
        else:
            floor_options = [
                row
                for row in options
                if all(
                    component not in protected_components
                    or vectors[row[2]][component]
                    >= normalized_floors[component]
                    for component in current
                )
            ]
        if floor_options:
            # A public floor alone authorizes a direction, not an endpoint
            # jump.  The first action therefore remains the smallest aligned
            # move.  Once the controller has separately certified a committed
            # same-direction PL episode, an aligned public backlog, and an
            # idle donor queue, walking this lattice one edge at a time only
            # repays transaction setup/recovery cost.  In that narrower case
            # batch to the farthest CMM-advertised point inside both the
            # opaque floor and the episode byte trust region.  This flag is a
            # public control certificate; no component type, page count, or
            # request-size semantics enter candidate selection.
            if batch_floor_safe_move:
                selected = max(
                    floor_options,
                    key=lambda row: (row[0], row[3], row[2]),
                )
                floor_batch_override = True
            else:
                selected = min(
                    floor_options,
                    key=lambda row: (row[0], -row[3], row[2]),
                )
            floor_override = True
        else:
            return MaterializedPressureProbe(
                current_candidate_id=current_candidate_id,
                target_candidate_id=None,
                movement_bytes=0,
                alignment=0.0,
                pressure=pressure,
                direction_vector=(),
                status="SEMANTIC_PROBE_HOLD_RESIDENCY_AUTHORIZATION_REQUIRED",
                protected_component_ids=protected_components,
                blocked_candidate_ids=tuple(
                    sorted(set(blocked_candidates) | set(queue_blocked_candidates))
                ),
                public_queue_load=queue_load,
                queue_direction_guard=queue_guard,
                queue_balance_guard=bool(queue_balance_blocked_candidates),
                queue_balance_blocked_candidate_ids=tuple(
                    sorted(queue_balance_blocked_candidates)
                ),
            )
    (
        movement,
        _negative_alignment,
        candidate,
        alignment,
        _direction,
        override,
        _protected_shrink_bytes,
        raw_semantic_alignment,
    ) = selected
    remaining_blocked = tuple(
        sorted(
            (set(blocked_candidates) | set(queue_blocked_candidates))
            - {candidate}
        )
    )
    return MaterializedPressureProbe(
        current_candidate_id=current_candidate_id,
        target_candidate_id=candidate,
        movement_bytes=int(movement),
        alignment=float(alignment),
        pressure=pressure,
        direction_vector=next(
            item[4] for item in options if item[2] == candidate
        ),
        status=(
            "SEMANTIC_RESERVE_BOUNDED_PROBE"
            if (override and 'reserve_override' in locals() and reserve_override)
            else
            "SEMANTIC_FRACTIONAL_TRUST_REGION_PROBE"
            if (override and 'fraction_override' in locals() and fraction_override)
            else
            "SEMANTIC_ESTABLISHED_EPISODE_BATCHED_FLOOR_PROBE"
            if (
                override
                and 'floor_batch_override' in locals()
                and floor_batch_override
            )
            else
            "SEMANTIC_RESIDENCY_FLOOR_BOUNDED_PROBE"
            if (override and 'floor_override' in locals() and floor_override)
            else "SEMANTIC_RESIDENCY_BOUNDED_PROBE"
            if override
            else "SEMANTIC_MATERIALIZED_PRESSURE_PROBE"
        ),
        protected_component_ids=protected_components,
        blocked_candidate_ids=remaining_blocked,
        residency_override=bool(override),
        reserve_trust_region_bytes=reserve_trust_region_bytes,
        public_queue_load=queue_load,
        queue_direction_guard=queue_guard,
        queue_balance_guard=bool(queue_balance_blocked_candidates),
        queue_balance_blocked_candidate_ids=tuple(
            sorted(queue_balance_blocked_candidates)
        ),
        semantic_alignment=float(raw_semantic_alignment),
    )


class MaterializedPressureProbeGate:
    """Require persistent pressure before a bounded liveness probe.

    A probe is a liveness fallback used while the normal component-opaque
    recovery-cost surface is warming.  It is not a measured optimization
    result, so repeatedly applying probe credit along the geometric lattice
    would turn a one-step safety escape hatch into an unbounded allocator.
    Keep at most ``max_actions_per_direction`` probe actions for one stable
    public direction.  A direction reversal starts a new episode; the caller
    still has to pass the normal semantic, freshness, and CMM transaction
    gates for every action.
    """

    def __init__(
        self,
        *,
        required_stable_cuts: int = 2,
        max_actions_per_direction: int = 1,
        max_movement_bytes_per_direction: int | None = None,
        rearm_after_idle_cuts: int | None = None,
        persistent_pressure_extension_after_cuts: int | None = None,
        persistent_pressure_extension_bytes: int | None = None,
        max_persistent_pressure_extensions_per_direction: int = 0,
    ) -> None:
        if not isinstance(required_stable_cuts, int) or required_stable_cuts <= 0:
            raise MaterializedPressureProbeError("required_stable_cuts must be positive")
        if (
            not isinstance(max_actions_per_direction, int)
            or max_actions_per_direction <= 0
        ):
            raise MaterializedPressureProbeError(
                "max_actions_per_direction must be positive"
            )
        if max_movement_bytes_per_direction is not None and (
            not isinstance(max_movement_bytes_per_direction, int)
            or max_movement_bytes_per_direction <= 0
        ):
            raise MaterializedPressureProbeError(
                "max_movement_bytes_per_direction must be positive when set"
            )
        if rearm_after_idle_cuts is not None and (
            not isinstance(rearm_after_idle_cuts, int)
            or isinstance(rearm_after_idle_cuts, bool)
            or rearm_after_idle_cuts <= 0
        ):
            raise MaterializedPressureProbeError(
                "rearm_after_idle_cuts must be positive when set"
            )
        if persistent_pressure_extension_after_cuts is not None and (
            not isinstance(persistent_pressure_extension_after_cuts, int)
            or isinstance(persistent_pressure_extension_after_cuts, bool)
            or persistent_pressure_extension_after_cuts <= 0
        ):
            raise MaterializedPressureProbeError(
                "persistent pressure extension cuts must be positive when set"
            )
        if persistent_pressure_extension_bytes is not None and (
            not isinstance(persistent_pressure_extension_bytes, int)
            or isinstance(persistent_pressure_extension_bytes, bool)
            or persistent_pressure_extension_bytes <= 0
        ):
            raise MaterializedPressureProbeError(
                "persistent pressure extension bytes must be positive when set"
            )
        if (
            not isinstance(max_persistent_pressure_extensions_per_direction, int)
            or isinstance(max_persistent_pressure_extensions_per_direction, bool)
            or max_persistent_pressure_extensions_per_direction < 0
        ):
            raise MaterializedPressureProbeError(
                "maximum persistent pressure extensions must be nonnegative"
            )
        extension_enabled = max_persistent_pressure_extensions_per_direction > 0
        if extension_enabled and (
            max_movement_bytes_per_direction is None
            or persistent_pressure_extension_after_cuts is None
            or persistent_pressure_extension_bytes is None
        ):
            raise MaterializedPressureProbeError(
                "persistent pressure extension requires a base cap, cuts, and bytes"
            )
        if not extension_enabled and (
            persistent_pressure_extension_after_cuts is not None
            or persistent_pressure_extension_bytes is not None
        ):
            raise MaterializedPressureProbeError(
                "persistent pressure extension parameters require a positive extension count"
            )
        self.required_stable_cuts = required_stable_cuts
        self.max_actions_per_direction = max_actions_per_direction
        self.max_movement_bytes_per_direction = max_movement_bytes_per_direction
        self.rearm_after_idle_cuts = rearm_after_idle_cuts
        self.persistent_pressure_extension_after_cuts = (
            persistent_pressure_extension_after_cuts
        )
        self.persistent_pressure_extension_bytes = persistent_pressure_extension_bytes
        self.max_persistent_pressure_extensions_per_direction = (
            max_persistent_pressure_extensions_per_direction
        )
        self._previous_tick: int | None = None
        self._direction: tuple[tuple[str, int], ...] | None = None
        self._count = 0
        self._action_count = 0
        self._movement_bytes = 0
        self._movement_limit_bytes = max_movement_bytes_per_direction
        self._last_action_movement_bytes: int | None = None
        self._next_action_search_radius_bytes: int | None = None
        self._search_radius_expansion_count = 0
        self._last_action_tick: int | None = None
        self._rearm_count = 0
        self._consecutive_pressure_idle_cuts = 0
        self._consecutive_saturated_pressure_cuts = 0
        self._persistent_pressure_extension_count = 0
        # Stable public cuts accumulated since the receiving CMM last
        # certified a material service step.  This is deliberately separate
        # from action count: a sub-breakpoint byte move makes physical
        # progress but does not discharge the waiting work that justified it.
        self._material_service_progress_cut_count = 0
        self._waiting_debt_root_seconds = 0.0
        self._observed_waiting_seconds = 0.0
        self._waiting_debt_previous_mass: float | None = None
        self._waiting_debt_previous_tick: int | None = None

    def _reset_directional_credit(self) -> None:
        self._action_count = 0
        self._movement_bytes = 0
        self._movement_limit_bytes = self.max_movement_bytes_per_direction
        self._last_action_movement_bytes = None
        self._next_action_search_radius_bytes = None
        self._search_radius_expansion_count = 0
        self._last_action_tick = None
        self._consecutive_saturated_pressure_cuts = 0
        self._persistent_pressure_extension_count = 0
        self._material_service_progress_cut_count = self._count
        self._clear_waiting_debt()

    def _clear_waiting_debt(self) -> None:
        self._waiting_debt_root_seconds = 0.0
        self._observed_waiting_seconds = 0.0
        self._waiting_debt_previous_mass = None
        self._waiting_debt_previous_tick = None

    def reset(self) -> None:
        """End the current probe episode.

        The controller calls this when the normal quote surface becomes
        available or when a phase/cut is rejected.  After a successful probe
        action it calls :meth:`mark_action` instead, preserving the direction
        budget and preventing repeated same-direction ladder walks.
        """
        self._direction = None
        self._count = 0
        self._reset_directional_credit()
        self._consecutive_pressure_idle_cuts = 0

    def observe(
        self,
        *,
        tick: int,
        direction: tuple[tuple[str, int], ...] | None,
        pressure_idle: bool = False,
        saturated_pressure: bool = False,
    ) -> int:
        if not isinstance(tick, int) or tick <= 0:
            raise MaterializedPressureProbeError("tick must be positive")
        if direction is not None and pressure_idle:
            raise MaterializedPressureProbeError(
                "an aligned pressure direction cannot also be pressure-idle"
            )
        if saturated_pressure and direction is None:
            raise MaterializedPressureProbeError(
                "saturated pressure requires an aligned public direction"
            )
        if saturated_pressure and pressure_idle:
            raise MaterializedPressureProbeError(
                "saturated pressure cannot also be pressure-idle"
            )
        # A sidecar tick is one closed public cut.  Multiple controller
        # branches may inspect that cut, but a later HOLD projection must not
        # overwrite the pressure observation already recorded for the same
        # tick.  Stale/duplicate observations are therefore idempotent.
        if self._previous_tick is not None and tick <= self._previous_tick:
            return self._count
        # A cumulative cap protects one materialized-pressure episode, but a
        # genuinely later episode must receive a fresh trust region even if
        # the earlier episode consumed only part of its credit.  Re-arm only
        # after a sustained sequence of cuts certifying that the public
        # backlog itself is inactive.  Missing candidates or temporary PL
        # opposition are not idle evidence and therefore cannot recreate
        # repeated-probe overshoot.
        if direction is None and pressure_idle:
            self._consecutive_pressure_idle_cuts += 1
        else:
            # Missing quotes, unavailable candidates, or temporary PL
            # opposition are observation gaps, not evidence that pressure
            # disappeared.  They break the consecutive-idle certificate.
            self._consecutive_pressure_idle_cuts = 0
        if (
            self.rearm_after_idle_cuts is not None
            and self._last_action_tick is not None
            and self._consecutive_pressure_idle_cuts
            >= self.rearm_after_idle_cuts
        ):
            self._direction = None
            self._count = 0
            self._reset_directional_credit()
            self._rearm_count += 1
            self._consecutive_pressure_idle_cuts = 0
        # ``tick`` counts every sidecar poll, including epoch-drift and stale
        # rows that the controller cannot use.  Persistence is over successive
        # *usable public cuts*, not over those rejected polls; requiring exact
        # tick adjacency would therefore manufacture a permanent hold under a
        # concurrent workload.  Outer authorization still checks semantic
        # identity, evidence freshness, and a fresh CMM stamp for the action.
        consecutive = self._previous_tick is None or tick > self._previous_tick
        if direction is not None and consecutive and direction == self._direction:
            self._count += 1
        elif direction is not None:
            self._direction = direction
            self._count = 1
            # A changed public direction is a new semantic episode.  It may
            # receive one fresh bounded probe, subject to the same gates.
            self._reset_directional_credit()
        else:
            # A public cut may temporarily contain no aligned candidate
            # (CMM preview is incomplete, residency blocks the move, or the
            # sidecar is between semantic epochs).  This is not evidence of a
            # direction reversal.  Preserve the episode credit so a later
            # smaller lattice step cannot restart an already-consumed
            # cumulative cap.  The explicit idle rearm above separates a
            # genuinely later pressure episode.
            pass
        if saturated_pressure:
            self._consecutive_saturated_pressure_cuts += 1
            extension_cuts = self.persistent_pressure_extension_after_cuts
            extension_bytes = self.persistent_pressure_extension_bytes
            if (
                extension_cuts is not None
                and extension_bytes is not None
                and self._movement_limit_bytes is not None
                and self.persistent_pressure_near_saturation
                and self._consecutive_saturated_pressure_cuts >= extension_cuts
                and self._persistent_pressure_extension_count
                < self.max_persistent_pressure_extensions_per_direction
            ):
                # This is not a refund.  It is a separately audited second
                # tranche authorized by sustained, same-direction public
                # pressure only after the base PL option reserve has actually
                # been consumed.  Merely advertising a target larger than the
                # base trust region cannot enlarge the first action.  The
                # controller only supplies this flag when the donor has no
                # public pending work, and every byte target remains subject
                # to the opaque CMM feasibility/floor quote.
                self._movement_limit_bytes += extension_bytes
                self._persistent_pressure_extension_count += 1
                self._consecutive_saturated_pressure_cuts = 0
        else:
            self._consecutive_saturated_pressure_cuts = 0
        self._previous_tick = tick
        return self._count

    def mark_action(self, *, direction: tuple[tuple[str, int], ...], movement_bytes: int) -> None:
        """Consume one bounded probe credit after a converged action."""

        if direction != self._direction:
            raise MaterializedPressureProbeError(
                "probe action direction does not match the observed episode"
            )
        if not isinstance(movement_bytes, int) or movement_bytes <= 0:
            raise MaterializedPressureProbeError("probe movement must be positive")
        self._action_count += 1
        self._movement_bytes += movement_bytes
        self._last_action_movement_bytes = movement_bytes
        self._next_action_search_radius_bytes = movement_bytes
        self._search_radius_expansion_count = 0
        self._last_action_tick = self._previous_tick
        self._consecutive_saturated_pressure_cuts = 0

    def mark_independently_authorized_action(
        self,
        *,
        direction: tuple[tuple[str, int], ...],
        movement_bytes: int,
    ) -> bool:
        """Charge a committed PL-only move, rebinding a reversed episode.

        A closed quote can first be observed by the materialized-pressure
        fallback and later authorize a different move through an independent
        PL policy path.  ``observe`` is deliberately idempotent within one
        tick, so calling ``observe`` again cannot replace the first direction.
        Once that separately authorized transaction has converged, however,
        its bytes must be charged to the actual direction rather than raising
        a controller-fatal consistency exception.  A reversal starts a fresh
        directional trust region and immediately consumes the committed move.

        Returns ``True`` when the episode direction was rebound.
        """

        if (
            not direction
            or not any(sign != 0 for _, sign in direction)
            or any(sign not in (-1, 0, 1) for _, sign in direction)
        ):
            raise MaterializedPressureProbeError(
                "episode movement requires at least one signed byte change"
            )
        if (
            not isinstance(movement_bytes, int)
            or isinstance(movement_bytes, bool)
            or movement_bytes <= 0
        ):
            raise MaterializedPressureProbeError(
                "episode movement must be positive integer bytes"
            )
        rebound = direction != self._direction
        if rebound:
            self._direction = direction
            # This path owns an independent PL authorization certificate, not
            # a fallback-probe persistence observation.  Preserve that
            # distinction while starting a fresh byte/action ledger.
            self._count = 0
            self._reset_directional_credit()
        self.mark_action(direction=direction, movement_bytes=movement_bytes)
        return rebound

    def mark_material_service_progress(self) -> None:
        """Discharge accumulated waiting debt after an opaque service step."""

        self._material_service_progress_cut_count = self._count
        self._clear_waiting_debt()

    def accrue_waiting_debt(
        self,
        *,
        tick: int,
        receiver_weighted_waiting_mass: float,
        control_interval_seconds: float,
    ) -> float:
        """Integrate a conservative sampled lower bound on weighted waiting.

        The current queue mass must not be multiplied by the whole episode
        age: it may have appeared only at this cut.  Across two verified cuts,
        charge one nominal control interval at the smaller endpoint mass.
        Missing/coalesced cuts contribute no area.  This keeps the certificate
        causal and prevents a newly arrived burst from inheriting old debt.
        """

        if not isinstance(tick, int) or isinstance(tick, bool) or tick <= 0:
            raise MaterializedPressureProbeError("waiting-debt tick is invalid")
        if self._previous_tick != tick or self._direction is None:
            raise MaterializedPressureProbeError(
                "waiting debt requires the current aligned pressure cut"
            )
        try:
            mass = float(receiver_weighted_waiting_mass)
            interval = float(control_interval_seconds)
        except (TypeError, ValueError) as exc:
            raise MaterializedPressureProbeError(
                "waiting-debt observations must be numeric"
            ) from exc
        if (
            not math.isfinite(mass)
            or mass < 0.0
            or not math.isfinite(interval)
            or interval <= 0.0
        ):
            raise MaterializedPressureProbeError(
                "waiting-debt observations are outside their valid domain"
            )
        previous_tick = self._waiting_debt_previous_tick
        if previous_tick is not None and tick < previous_tick:
            raise MaterializedPressureProbeError(
                "waiting-debt ticks must not move backwards"
            )
        if previous_tick == tick:
            return self._waiting_debt_root_seconds
        previous_mass = self._waiting_debt_previous_mass
        if previous_tick is not None and previous_mass is not None:
            self._waiting_debt_root_seconds += (
                min(previous_mass, mass) * interval
            )
            self._observed_waiting_seconds += interval
        self._waiting_debt_previous_tick = tick
        self._waiting_debt_previous_mass = mass
        return self._waiting_debt_root_seconds

    @property
    def stable_cuts_since_material_service_progress(self) -> int:
        return max(0, self._count - self._material_service_progress_cut_count)

    @property
    def waiting_debt_root_seconds(self) -> float:
        return self._waiting_debt_root_seconds

    @property
    def observed_waiting_seconds(self) -> float:
        return self._observed_waiting_seconds

    @property
    def authorized(self) -> bool:
        if self._count < self.required_stable_cuts:
            return False
        if self._action_count >= self.max_actions_per_direction:
            return False
        cap = self._movement_limit_bytes
        return cap is None or self._movement_bytes < cap

    def admits_movement(self, movement_bytes: int) -> bool:
        """Return whether the next bounded move fits the remaining credit.

        The geometric lattice is not uniform: a late q64/q128 edge can be
        larger than the residual credit even though the episode itself has
        not reached its cap.  Checking only ``authorized`` before the move
        would therefore permit one final overshoot.  Keep the cap a true
        cumulative bound while leaving candidate selection and physical
        feasibility in the component-opaque CMM path.
        """

        if (
            not isinstance(movement_bytes, int)
            or isinstance(movement_bytes, bool)
            or movement_bytes <= 0
        ):
            raise MaterializedPressureProbeError(
                "probe movement must be positive integer bytes"
            )
        if not self.authorized:
            return False
        limit = self.next_action_movement_limit_bytes
        return limit is None or movement_bytes <= limit

    def admits_directional_movement(
        self,
        *,
        direction: tuple[tuple[str, int], ...],
        movement_bytes: int,
    ) -> bool:
        """Preview a PL-authorized move against the shared episode budget.

        This deliberately does not require the fallback probe's persistence
        counter: another PL-only policy path may already have its own public
        authorization certificate.  It only prevents that path from escaping
        the cumulative byte trust region.  A true direction reversal starts a
        fresh episode; the caller records it only after the action commits.
        """

        if (
            not direction
            or not any(sign != 0 for _, sign in direction)
            or any(sign not in (-1, 0, 1) for _, sign in direction)
        ):
            raise MaterializedPressureProbeError(
                "episode movement requires at least one signed byte change"
            )
        if (
            not isinstance(movement_bytes, int)
            or isinstance(movement_bytes, bool)
            or movement_bytes <= 0
        ):
            raise MaterializedPressureProbeError(
                "episode movement must be positive integer bytes"
            )
        if direction == self._direction:
            limit = self.next_action_movement_limit_bytes
        else:
            # A genuine PL-authorized reversal starts a fresh episode.  It may
            # use the base trust region, but not an extension earned by the
            # old direction.  ``mark_independently_authorized_action`` resets
            # the ledger after the transaction commits.
            limit = self.max_movement_bytes_per_direction
        return limit is None or movement_bytes <= limit

    @property
    def remaining_movement_bytes(self) -> int | None:
        """Unused cumulative episode credit, or ``None`` when unbounded."""

        cap = self._movement_limit_bytes
        if cap is None:
            return None
        return max(0, cap - self._movement_bytes)

    @property
    def next_action_movement_limit_bytes(self) -> int | None:
        """Current search radius for the next same-direction action.

        The cumulative episode cap prevents unbounded movement, but alone it
        still lets a small primary probe be followed by a much larger jump to
        an endpoint.  Start feedback at the preceding realized movement.  A
        receiving CMM may then prove that the current radius contains demand
        but no material service breakpoint; only that explicit miss lets
        :meth:`expand_after_service_breakpoint_miss` double the radius.  The
        first breakpoint-crossing point stops the search.  A direction
        reversal is handled as a fresh episode by
        :meth:`admits_directional_movement`.
        """

        remaining = self.remaining_movement_bytes
        radius = self._next_action_search_radius_bytes
        if radius is None:
            return remaining
        if remaining is None:
            return radius
        return min(remaining, radius)

    def expand_after_service_breakpoint_miss(
        self,
        *,
        direction: tuple[tuple[str, int], ...],
    ) -> bool:
        """Double the feedback search radius after an opaque CMM miss.

        This changes only the candidate-search radius; it consumes neither
        movement nor action credit.  The caller may invoke it only after a
        CMM has observed waiting demand and certified that the current
        projected target crosses no service breakpoint.  The cumulative
        episode cap remains authoritative.
        """

        if direction != self._direction:
            raise MaterializedPressureProbeError(
                "service-breakpoint miss direction differs from the episode"
            )
        radius = self._next_action_search_radius_bytes
        if radius is None or radius <= 0:
            return False
        remaining = self.remaining_movement_bytes
        expanded = radius * 2
        if remaining is not None:
            expanded = min(expanded, remaining)
        if expanded <= radius:
            return False
        self._next_action_search_radius_bytes = expanded
        self._search_radius_expansion_count += 1
        return True

    @property
    def direction(self) -> tuple[tuple[str, int], ...] | None:
        """The PL-established direction retained by the current episode."""

        return self._direction

    @property
    def committed_movement_bytes(self) -> int:
        return self._movement_bytes

    @property
    def persistent_pressure_near_saturation(self) -> bool:
        """Whether the base episode tranche is effectively exhausted.

        Candidate lattices are discrete and may intermittently expose a tiny
        step that fits the last few bytes of trust-region credit.  Using that
        step size to reset persistence makes the second tranche depend on a
        component's private allocation granularity.  Treat the base tranche
        as saturated after 31/32 of its byte credit has committed; actual
        targets remain entirely CMM-advertised and floor checked.
        """

        base = self.max_movement_bytes_per_direction
        if base is None or self._persistent_pressure_extension_count > 0:
            return False
        return self.remaining_movement_bytes <= max(1, int(base) // 32)

    @property
    def rearm_count(self) -> int:
        return self._rearm_count

    def to_mapping(self) -> dict[str, Any]:
        """Return component-neutral online audit state for this episode."""

        return {
            "schema_version": "ame.materialized-pressure-episode.v1",
            "direction": (
                None
                if self._direction is None
                else [
                    {"component_id": component, "sign": sign}
                    for component, sign in self._direction
                ]
            ),
            "stable_cut_count": self._count,
            "stable_cuts_since_material_service_progress": (
                self.stable_cuts_since_material_service_progress
            ),
            "waiting_debt_root_seconds": self.waiting_debt_root_seconds,
            "observed_waiting_seconds": self.observed_waiting_seconds,
            "committed_action_count": self._action_count,
            "committed_movement_bytes": self._movement_bytes,
            "maximum_movement_bytes": self.max_movement_bytes_per_direction,
            "current_movement_limit_bytes": self._movement_limit_bytes,
            "remaining_movement_bytes": self.remaining_movement_bytes,
            "last_action_movement_bytes": self._last_action_movement_bytes,
            "next_action_search_radius_bytes": (
                self._next_action_search_radius_bytes
            ),
            "search_radius_expansion_count": (
                self._search_radius_expansion_count
            ),
            "next_action_movement_limit_bytes": (
                self.next_action_movement_limit_bytes
            ),
            "last_action_tick": self._last_action_tick,
            "rearm_count": self._rearm_count,
            "consecutive_pressure_idle_cuts": (
                self._consecutive_pressure_idle_cuts
            ),
            "consecutive_saturated_pressure_cuts": (
                self._consecutive_saturated_pressure_cuts
            ),
            "persistent_pressure_extension_after_cuts": (
                self.persistent_pressure_extension_after_cuts
            ),
            "persistent_pressure_extension_bytes": (
                self.persistent_pressure_extension_bytes
            ),
            "persistent_pressure_extension_count": (
                self._persistent_pressure_extension_count
            ),
            "maximum_persistent_pressure_extensions": (
                self.max_persistent_pressure_extensions_per_direction
            ),
        }


def build_probe_shadow(
    expected_cost_shadow: Mapping[str, Any],
    *,
    probe: MaterializedPressureProbe,
) -> Mapping[str, Any]:
    """Create an explicit synthetic two-point shadow for controller reuse.

    The upper-bound/zero-second pair is a *probe credit*, never a measured OS
    improvement.  It exists only to drive the already-tested temporal,
    semantic, and physical transaction gates.  The upper bound is copied from
    the public sidecar, so an unprofiled resize is not silently represented as
    a one-second operation.  The original unavailable public quote surface is
    retained under ``semantic_probe_source_shadow``.
    """

    if probe.target_candidate_id is None:
        raise MaterializedPressureProbeError("cannot build a hold probe shadow")
    source = dict(expected_cost_shadow)
    quotes = (source.get("component_quotes") or {}).get("OURS_FULL")
    if not isinstance(quotes, Mapping):
        raise MaterializedPressureProbeError("Full public component quotes are absent")
    current = probe.current_candidate_id
    target = probe.target_candidate_id
    for candidate in (current, target):
        if not isinstance(quotes.get(candidate), Mapping):
            raise MaterializedPressureProbeError("probe candidate quote is absent")
    movement = probe.movement_bytes
    try:
        transition_credit = float(
            source.get("transition_upper_seconds")
            or source.get("transition_hysteresis_seconds")
            or 1.0
        )
    except (TypeError, ValueError) as exc:
        raise MaterializedPressureProbeError(
            "probe transition credit is malformed"
        ) from exc
    if not math.isfinite(transition_credit) or transition_credit <= 0.0:
        raise MaterializedPressureProbeError(
            "probe transition credit must be finite and positive"
        )
    scores = [
        {
            "candidate_id": current,
            "expected_total_seconds": transition_credit,
            "uncertainty_seconds": 0.0,
            "comparison_uncertainty_seconds": 0.0,
            "movement_bytes": 0,
            "admitted": True,
        },
        {
            "candidate_id": target,
            "expected_total_seconds": 0.0,
            "uncertainty_seconds": 0.0,
            "comparison_uncertainty_seconds": 0.0,
            "movement_bytes": movement,
            "admitted": True,
        },
    ]
    allocation = {
        "schema_version": "ame.expected-cost-allocation.v1",
        "objective": "SEMANTIC_MATERIALIZED_PRESSURE_LIVENESS_PROBE",
        "uncertainty_role": "PROBE_CREDIT_NOT_MEASURED_OS_COST",
        "preferred_candidate_id": target,
        "authorized_candidate_id": target,
        "current_candidate_id": current,
        "expected_improvement_seconds": transition_credit,
        "required_improvement_seconds": 0.0,
        "confidence_multiplier": 0.0,
        "status": "EXPECTED_COST_SWITCH_AUTHORIZED",
        "scores": scores,
        "native_component_state_exposed": False,
        "actuation": None,
        "side_effects": False,
    }
    source["schema_version"] = "ame.component-opaque-expected-cost-shadow.v1"
    source["status"] = "EXPECTED_COST_SHADOW_READY_WITH_SEMANTIC_PROBE"
    source["available"] = True
    # OS and Full are independently transformed downstream.  In particular,
    # semantic admission is allowed to filter only the Full score surface.
    # A shallow copy aliases ``scores`` between the two arms, so mutating a
    # Full score's admission bit also silently corrupts the OS surface.  That
    # can leave OS authorizing a candidate that its own aliased score now
    # declares inadmissible and wedge the online controller on the same cut.
    source["ours_os"] = copy.deepcopy(allocation)
    source["ours_full"] = copy.deepcopy(allocation)
    # Downstream admission stages require the score and quote domains to be
    # identical.  This synthetic controller cut is intentionally two-point;
    # retaining the source's full quote lattice while replacing its scores
    # with only {incumbent, target} creates an incoherent public surface and
    # can terminate the online controller.  Keep the complete source below
    # for audit, while closing every policy-visible candidate mapping to the
    # same two-point domain.
    quote_arms = source.get("component_quotes") or {}
    source["component_quotes"] = {
        str(arm): {
            candidate: arm_quotes[candidate]
            for candidate in (current, target)
            if isinstance(arm_quotes, Mapping) and candidate in arm_quotes
        }
        for arm, arm_quotes in quote_arms.items()
        if isinstance(arm_quotes, Mapping)
    }
    pool_accounting = source.get("candidate_pool_accounting")
    if isinstance(pool_accounting, Mapping):
        source["candidate_pool_accounting"] = {
            candidate: pool_accounting[candidate]
            for candidate in (current, target)
            if candidate in pool_accounting
        }
    source["semantic_probe_source_shadow"] = expected_cost_shadow
    source["semantic_probe"] = probe.to_mapping()
    source["probe_transition_credit_seconds"] = transition_credit
    return source


def public_candidate_budget_vectors(
    expected_cost_shadow: Mapping[str, Any],
) -> Mapping[str, Mapping[str, int]]:
    """Extract only public byte targets, including candidates lacking costs."""

    quotes = (expected_cost_shadow.get("component_quotes") or {}).get("OURS_FULL")
    if not isinstance(quotes, Mapping) or not quotes:
        raise MaterializedPressureProbeError("Full public component quotes are absent")
    result: dict[str, dict[str, int]] = {}
    for candidate, component_quotes in quotes.items():
        if not isinstance(component_quotes, Mapping) or not component_quotes:
            continue
        vector: dict[str, int] = {}
        for component, quote in component_quotes.items():
            if not isinstance(quote, Mapping):
                raise MaterializedPressureProbeError("public component quote is malformed")
            source = int(quote.get("source_budget_bytes") or 0)
            target = int(quote.get("target_budget_bytes") or 0)
            if source <= 0 or target <= 0:
                raise MaterializedPressureProbeError("public candidate bytes are invalid")
            vector[str(component)] = target
        result[str(candidate)] = vector
    return result
