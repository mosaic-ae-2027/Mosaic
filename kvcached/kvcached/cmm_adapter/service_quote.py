"""KVCached-local service-cost projection behind the opaque quote boundary.

The adapter does not fit an offline KV-budget-to-throughput response curve.
It anchors current service to a causal completion-rate estimate.  Shrink is
priced conservatively from scheduler-safe reservation headroom, while growth
is credited only when native admission reports an observed capacity shortfall
and only until that shortfall is relieved.  An AMS successor with an explicit
reservation extent is projected separately.  Tokens, request bounds, and page
geometry never appear in the public quote.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from cmm.quote import PrivateInterval
from cmm.root_flow import bounded_linear_root_flow_seconds
from cmm.service_quote import ComponentExpectedServiceQuote


class KVCachedExpectedServiceCostError(ValueError):
    pass


def _positive_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise KVCachedExpectedServiceCostError(f"{name} must be positive")
    return int(value)


def _nonnegative_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise KVCachedExpectedServiceCostError(
            f"{name} must be nonnegative"
        )
    return int(value)


def _finite(name: str, value: Any, *, nonnegative: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise KVCachedExpectedServiceCostError(
            f"{name} must be numeric"
        ) from exc
    if not math.isfinite(result) or (nonnegative and result < 0.0):
        raise KVCachedExpectedServiceCostError(
            f"{name} must be finite"
            + (" and nonnegative" if nonnegative else "")
        )
    return result


@dataclass(frozen=True)
class KVCachedExpectedServiceCertificate:
    """Private audit retained by the KVCached adapter, never by the GMM."""

    quote: ComponentExpectedServiceQuote
    current_reservation_waves: float | None
    target_reservation_waves: float | None
    live_reservation_work_tokens: int
    locked_tokens: int
    current_capacity_tokens: int
    target_capacity_tokens: int
    current_service_effective_target_budget_bytes: int
    additional_admissible_root_count: int = 0
    admission_wait_credit_seconds: float = 0.0
    post_stage_successor_current_waves: float | None = None
    post_stage_successor_target_waves: float | None = None
    post_stage_successor_reservation_tokens: float | None = None


def _request_reservation_work(
    rows: Sequence[Any], *, include_prompt: bool
) -> list[int]:
    result = []
    for raw in rows:
        if not isinstance(raw, Mapping):
            raise KVCachedExpectedServiceCostError(
                "KVCached request row is malformed"
            )
        prompt = _nonnegative_int(
            "request input tokens", raw.get("input_tokens")
        )
        growth = _nonnegative_int(
            "request generation bound",
            raw.get("requested_generation_bound_tokens"),
        )
        result.append(growth + (prompt if include_prompt else 0))
    return result


def lower_kvcached_expected_service_cost(
    *,
    component_instance_id: str,
    component_state_stamp: Mapping[str, Any],
    source_budget_bytes: int,
    target_budget_bytes: int,
    outstanding_work: PrivateInterval,
    expected_current_service_rate: float | None,
    current_service_rate_uncertainty: float | None,
    service_horizon_seconds: float,
    semantic_epoch: int,
    cut_monotonic_ns: int,
    latest_observation_finished_monotonic_ns: int,
    serialized_successor_work: PrivateInterval = PrivateInterval(0.0, 0.0),
    post_stage_successor_reservation_tokens: PrivateInterval | None = None,
) -> KVCachedExpectedServiceCertificate:
    """Project a target's expected root-flow time from one causal physical cut.

    ``outstanding_work`` is current, concurrently visible work.
    ``serialized_successor_work`` is already-materialized work that must run
    after the current frontier before the same roots can complete.  Both are
    converted independently to bounded root-flow area over the same finite
    control horizon, so sequential roots are additive rather than mistaken
    for concurrent admission demand.
    """

    component = str(component_instance_id)
    if not component:
        raise KVCachedExpectedServiceCostError("component id is empty")
    source = _positive_int("source budget", source_budget_bytes)
    target = _positive_int("target budget", target_budget_bytes)
    horizon = _finite(
        "service horizon", service_horizon_seconds, nonnegative=True
    )
    if horizon <= 0.0:
        raise KVCachedExpectedServiceCostError(
            "service horizon must be positive"
        )
    if not isinstance(component_state_stamp, Mapping):
        raise KVCachedExpectedServiceCostError("component state is absent")
    physical = component_state_stamp.get("physical_state")
    if not isinstance(physical, Mapping):
        raise KVCachedExpectedServiceCostError(
            "component state has no physical payload"
        )
    if str(physical.get("component_instance_id") or "") != component:
        raise KVCachedExpectedServiceCostError("component state identity differs")
    physical_epoch = str(
        physical.get("physical_state_digest")
        or component_state_stamp.get("physical_state_digest")
        or ""
    )
    if not physical_epoch:
        raise KVCachedExpectedServiceCostError("physical epoch is absent")
    progress = physical.get("service_progress") or {}
    observed_minimum_service_budget = _nonnegative_int(
        "minimum service budget",
        progress.get("minimum_service_budget_bytes", 0),
    )
    # A fully blocked component makes this opaque byte floor an overriding
    # GMM invariant.  CAPACITY_CONSTRAINED is intentionally not a simultaneous
    # hard floor: several busy components can each report a transient demand
    # above the fixed global pool while their current running work can still
    # retire.  That partial pressure is represented by the ordinary live-work
    # service curve and public queue imbalance; only zero-progress service
    # failure lexicographically overrides every other objective.
    progress_status = str(progress.get("status") or "")
    minimum_service_budget = (
        observed_minimum_service_budget
        if progress_status == "PROGRESS_BLOCKED"
        else 0
    )
    service_feasible = target >= minimum_service_budget
    geometry = physical.get("geometry")
    memory = physical.get("memory")
    if not isinstance(geometry, Mapping) or not isinstance(memory, Mapping):
        raise KVCachedExpectedServiceCostError(
            "component state lacks memory geometry"
        )
    page_group_bytes = _positive_int(
        "page-group bytes", geometry.get("page_group_bytes")
    )
    tokens_per_group = _positive_int(
        "tokens per page group", geometry.get("tokens_per_page_group")
    )
    if source % page_group_bytes or target % page_group_bytes:
        raise KVCachedExpectedServiceCostError(
            "budget is not aligned to component page geometry"
        )
    current_capacity = source // page_group_bytes * tokens_per_group
    target_capacity = target // page_group_bytes * tokens_per_group
    work_mean = (
        float(outstanding_work.lower) + float(outstanding_work.upper)
    ) / 2.0
    successor_work_mean = (
        float(serialized_successor_work.lower)
        + float(serialized_successor_work.upper)
    ) / 2.0
    # Current OS pressure is reactive evidence.  Growth never scales the
    # entire visible backlog from a synthetic KV-capacity/throughput curve.
    # Instead, the native admission CMM compiles a private byte frontier: how
    # many additional anonymous roots its unchanged resume policy can admit at
    # each target.  The quote below converts only their expected waiting debt
    # into root-seconds.  Candidate shrink remains conservatively priced from
    # current reservation geometry.  PL successor geometry is independent and
    # may value future capacity without leaking native units to GMM.
    relief = progress.get("admission_relief_frontier") or {}
    relief_points = (
        tuple(relief.get("points") or ())
        if isinstance(relief, Mapping)
        else ()
    )
    additional_admissible_roots = 0
    relief_effective_budget = source
    if target > source:
        for row in relief_points:
            if not isinstance(row, Mapping):
                continue
            breakpoint = _nonnegative_int(
                "admission relief target budget",
                row.get("target_budget_bytes", 0),
            )
            roots = _nonnegative_int(
                "admission relief root count",
                row.get("additional_admissible_root_count", 0),
            )
            if breakpoint <= target and breakpoint >= source:
                if roots > additional_admissible_roots:
                    additional_admissible_roots = roots
                    relief_effective_budget = breakpoint
        # Compatibility/liveness fallback for a worker that publishes the
        # pre-frontier service-progress schema.  It credits one anonymous root
        # only after the exact observed floor is reached; no partial monotone
        # growth curve is reconstructed.
        if (
            not relief_points
            and progress_status in {"CAPACITY_CONSTRAINED", "PROGRESS_BLOCKED"}
            and observed_minimum_service_budget > source
            and target >= observed_minimum_service_budget
        ):
            additional_admissible_roots = 1
            relief_effective_budget = observed_minimum_service_budget
    additional_admissible_roots = min(
        additional_admissible_roots,
        max(0, int(math.floor(work_mean))),
    )
    if target <= source:
        current_service_target_budget = target
    else:
        current_service_target_budget = relief_effective_budget
    current_service_target_capacity = (
        current_service_target_budget
        // page_group_bytes
        * tokens_per_group
    )
    locked = _nonnegative_int(
        "locked tokens", memory.get("locked_token_blocks")
    )
    running = tuple(physical.get("running_requests") or ())
    pending = tuple(physical.get("pending_requests") or ())
    increments = _request_reservation_work(
        running, include_prompt=False
    ) + _request_reservation_work(pending, include_prompt=True)
    live_work = max(sum(increments), len(increments))

    def waves(capacity: int) -> float:
        if live_work == 0:
            return 0.0
        headroom = max(1, capacity - locked)
        return max(1.0, float(live_work) / float(headroom))

    current_waves = waves(current_capacity)
    target_waves = waves(current_service_target_capacity)
    successor_current_waves = None
    successor_target_waves = None
    successor_reservation_mean = None
    if post_stage_successor_reservation_tokens is not None:
        successor_reservation_mean = (
            float(post_stage_successor_reservation_tokens.lower)
            + float(post_stage_successor_reservation_tokens.upper)
        ) / 2.0

        def post_stage_waves(capacity: int) -> float:
            # The successor starts after current visible service, so current
            # request locks are guaranteed to have retired.  Its already
            # materialized footprint, rather than the stale current request
            # geometry, determines relative capacity pressure.
            if successor_work_mean == 0.0:
                return 0.0
            if successor_reservation_mean == 0.0:
                return 1.0
            return max(1.0, successor_reservation_mean / float(capacity))

        successor_current_waves = post_stage_waves(current_capacity)
        successor_target_waves = post_stage_waves(target_capacity)
    if work_mean == 0.0 and successor_work_mean == 0.0:
        quote = ComponentExpectedServiceQuote(
            component_instance_id=component,
            source_budget_bytes=source,
            target_budget_bytes=target,
            mean_seconds=0.0,
            uncertainty_seconds=0.0,
            comparison_uncertainty_seconds=0.0,
            status="EXPECTED_SERVICE_COST_AVAILABLE",
            semantic_epoch=semantic_epoch,
            physical_epoch=physical_epoch,
            cut_monotonic_ns=cut_monotonic_ns,
            latest_observation_finished_monotonic_ns=(
                latest_observation_finished_monotonic_ns
            ),
            current_frontier_horizon_censored=False,
            service_feasible=service_feasible,
            minimum_service_budget_bytes=minimum_service_budget,
        )
    elif (
        expected_current_service_rate is None
        or current_service_rate_uncertainty is None
    ):
        quote = ComponentExpectedServiceQuote(
            component_instance_id=component,
            source_budget_bytes=source,
            target_budget_bytes=target,
            mean_seconds=None,
            uncertainty_seconds=None,
            comparison_uncertainty_seconds=None,
            status="EXPECTED_SERVICE_COST_UNAVAILABLE",
            semantic_epoch=semantic_epoch,
            physical_epoch=physical_epoch,
            cut_monotonic_ns=cut_monotonic_ns,
            latest_observation_finished_monotonic_ns=(
                latest_observation_finished_monotonic_ns
            ),
            current_frontier_horizon_censored=None,
            service_feasible=service_feasible,
            minimum_service_budget_bytes=minimum_service_budget,
        )
    else:
        rate = _finite(
            "expected current service rate",
            expected_current_service_rate,
            nonnegative=True,
        )
        rate_uncertainty = _finite(
            "current service-rate uncertainty",
            current_service_rate_uncertainty,
            nonnegative=True,
        )
        if rate <= 0.0:
            raise KVCachedExpectedServiceCostError(
                "expected current service rate must be positive"
            )
        # Empty native reservation rows are common between Agent calls, even
        # while serving counters or AMS retain materialized root work. With
        # no reservation geometry, both wave counts are zero; 0/epsilon would
        # incorrectly erase that work's service cost for every shrink target.
        # Preserve the measured baseline until native geometry supports a
        # target-dependent projection. Explicit successor extents below still
        # retain their own independent capacity sensitivity.
        scale = (
            target_waves / current_waves
            if target < source and current_waves > 0.0
            else 1.0
        )
        successor_scale = (
            scale
            if post_stage_successor_reservation_tokens is None
            else successor_target_waves / max(successor_current_waves, 1e-12)
        )
        base_clear_seconds = work_mean / rate
        successor_clear_seconds = successor_work_mean / rate
        target_clear_seconds = base_clear_seconds * scale
        target_successor_clear_seconds = (
            successor_clear_seconds * successor_scale
        )
        # The paper objective is the area under unfinished root mass, not the
        # wall time at which the final request clears.  The old clear-time
        # value underpriced a large execution backlog relative to AMS future
        # recovery, which is already aggregated in root-seconds.  A bounded
        # linear-drain integral preserves a marginal capacity signal even
        # when the queue extends beyond the control horizon.
        visible_mean = bounded_linear_root_flow_seconds(
            work=work_mean,
            clear_seconds=target_clear_seconds,
            horizon_seconds=horizon,
        )
        successor_mean = bounded_linear_root_flow_seconds(
            work=successor_work_mean,
            clear_seconds=target_successor_clear_seconds,
            horizon_seconds=horizon,
        )

        def admission_wait_credit(candidate_rate: float) -> float:
            return sum(
                min(horizon, float(rank) / candidate_rate)
                for rank in range(1, additional_admissible_roots + 1)
            )

        wait_credit = admission_wait_credit(rate)
        mean = max(0.0, visible_mean + successor_mean - wait_credit)

        def total_cost(candidate_rate: float, *, candidate: bool) -> float:
            current_scale = scale if candidate else 1.0
            future_scale = successor_scale if candidate else 1.0
            cost = bounded_linear_root_flow_seconds(
                work=work_mean,
                clear_seconds=work_mean / candidate_rate * current_scale,
                horizon_seconds=horizon,
            ) + bounded_linear_root_flow_seconds(
                work=successor_work_mean,
                clear_seconds=(
                    successor_work_mean / candidate_rate * future_scale
                ),
                horizon_seconds=horizon,
            )
            if candidate:
                cost -= admission_wait_credit(candidate_rate)
            return max(0.0, cost)

        rate_lower = max(1e-12, rate - rate_uncertainty)
        rate_upper = rate + rate_uncertainty
        candidate_costs = (
            total_cost(rate_lower, candidate=True),
            mean,
            total_cost(rate_upper, candidate=True),
        )
        uncertainty = max(abs(value - mean) for value in candidate_costs)
        point_delta = mean - total_cost(rate, candidate=False)
        comparison_uncertainty = max(
            abs(
                (
                    total_cost(candidate_rate, candidate=True)
                    - total_cost(candidate_rate, candidate=False)
                )
                - point_delta
            )
            for candidate_rate in (rate_lower, rate_upper)
        )
        quote = ComponentExpectedServiceQuote(
            component_instance_id=component,
            source_budget_bytes=source,
            target_budget_bytes=target,
            mean_seconds=mean,
            uncertainty_seconds=uncertainty,
            comparison_uncertainty_seconds=comparison_uncertainty,
            status="EXPECTED_SERVICE_COST_AVAILABLE",
            semantic_epoch=semantic_epoch,
            physical_epoch=physical_epoch,
            cut_monotonic_ns=cut_monotonic_ns,
            latest_observation_finished_monotonic_ns=(
                latest_observation_finished_monotonic_ns
            ),
            current_frontier_horizon_censored=(
                target_clear_seconds >= horizon
            ),
            service_feasible=service_feasible,
            minimum_service_budget_bytes=minimum_service_budget,
        )
    return KVCachedExpectedServiceCertificate(
        quote=quote,
        current_reservation_waves=current_waves,
        target_reservation_waves=target_waves,
        live_reservation_work_tokens=live_work,
        locked_tokens=locked,
        current_capacity_tokens=current_capacity,
        target_capacity_tokens=target_capacity,
        current_service_effective_target_budget_bytes=(
            current_service_target_budget
        ),
        additional_admissible_root_count=additional_admissible_roots,
        admission_wait_credit_seconds=(
            0.0
            if (
                expected_current_service_rate is None
                or current_service_rate_uncertainty is None
                or expected_current_service_rate <= 0.0
            )
            else sum(
                min(
                    horizon,
                    float(rank) / float(expected_current_service_rate),
                )
                for rank in range(1, additional_admissible_roots + 1)
            )
        ),
        post_stage_successor_current_waves=successor_current_waves,
        post_stage_successor_target_waves=successor_target_waves,
        post_stage_successor_reservation_tokens=successor_reservation_mean,
    )
