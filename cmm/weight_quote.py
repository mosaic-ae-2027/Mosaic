"""CMM-private lowering for shared-weight memory states.

Shared weights do not have program-owned RUNNING/SUSPENDED/DEAD state.  Their
local state is an ACTIVE/IDLE weight set, dense or sparse, and a target budget
changes service rate or introduces a future readiness barrier.  This adapter
keeps that distinction private and emits the same service/recovery/transition
quote consumed for execution-state CMMs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from cmm.quote import PrivateInterval, PrivateTargetBudgetPreview
from cmm.root_flow import bounded_linear_root_flow_seconds
from cmm.service_quote import ComponentExpectedServiceQuote
from gmm.online.contracts import FEASIBLE, INFEASIBLE, UNKNOWN


class SharedWeightQuoteError(ValueError):
    pass


def _nonnegative_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise SharedWeightQuoteError(f"{name} must be a nonnegative integer")
    return int(value)


def _finite(name: str, value: Any, *, positive: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise SharedWeightQuoteError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or result < 0.0 or (positive and result == 0.0):
        raise SharedWeightQuoteError(
            f"{name} must be finite and {'positive' if positive else 'nonnegative'}"
        )
    return result


def _multiply(left: PrivateInterval, right: PrivateInterval) -> PrivateInterval:
    return PrivateInterval(
        float(left.lower) * float(right.lower),
        float(left.upper) * float(right.upper),
    )


@dataclass(frozen=True)
class SharedWeightTargetEstimate:
    """One CMM-local target estimate for dense or sparse shared weights.

    ``successor_root_mass`` weights a shared readiness barrier once per agent
    root. ``successor_service_work`` may be larger because one root can lower
    to multiple local invocations; its absolute target service time is
    multiplied by that private physical-work ratio.  Neither term changes
    OS-only work.  Absolute rather than incumbent-relative service time keeps
    the Full objective stationary after a budget transition, so runtime
    observations can justify either further shrink or restore.
    """

    component_instance_id: str
    source_budget_bytes: int
    target_budget_bytes: int
    current_service_work: PrivateInterval
    target_service_rate: PrivateInterval
    expected_target_service_rate: float | None
    target_service_rate_uncertainty: float | None
    service_horizon_seconds: float
    successor_root_mass: PrivateInterval
    successor_service_work: PrivateInterval
    successor_readiness_delay_seconds: PrivateInterval
    successor_service_gap_seconds: PrivateInterval
    transition_seconds: PrivateInterval
    feasibility: str
    minimum_service_budget_bytes: int
    exact_effect_set: bool
    confidence: float
    semantic_epoch: int
    physical_epoch: str
    cut_monotonic_ns: int
    latest_observation_finished_monotonic_ns: int
    shared_execution_stall_fraction: PrivateInterval = PrivateInterval(0.0, 0.0)
    semantic_recovery_expected_seconds: float | None = None
    semantic_recovery_uncertainty_seconds: float | None = None

    def __post_init__(self) -> None:
        if not self.component_instance_id:
            raise SharedWeightQuoteError("component id must be nonempty")
        _nonnegative_int("source budget", self.source_budget_bytes)
        _nonnegative_int("target budget", self.target_budget_bytes)
        _nonnegative_int(
            "minimum service budget", self.minimum_service_budget_bytes
        )
        _finite("service horizon", self.service_horizon_seconds, positive=True)
        if self.target_service_rate.lower <= 0.0:
            raise SharedWeightQuoteError("target service-rate lower bound must be positive")
        if self.feasibility not in {FEASIBLE, INFEASIBLE, UNKNOWN}:
            raise SharedWeightQuoteError("unsupported feasibility")
        confidence = _finite("confidence", self.confidence)
        if confidence > 1.0:
            raise SharedWeightQuoteError("confidence must lie in [0, 1]")
        if self.expected_target_service_rate is not None:
            expected = _finite(
                "expected target service rate",
                self.expected_target_service_rate,
                positive=True,
            )
            if not self.target_service_rate.lower <= expected <= self.target_service_rate.upper:
                raise SharedWeightQuoteError(
                    "expected service rate must lie in its runtime envelope"
                )
            if self.target_service_rate_uncertainty is None:
                raise SharedWeightQuoteError(
                    "expected rate and rate uncertainty must be paired"
                )
            _finite(
                "target service-rate uncertainty",
                self.target_service_rate_uncertainty,
            )
        elif self.target_service_rate_uncertainty is not None:
            raise SharedWeightQuoteError(
                "expected rate and rate uncertainty must be paired"
            )


@dataclass(frozen=True)
class SharedWeightQuoteCertificate:
    """Public quote inputs plus CMM-private audit evidence."""

    preview: PrivateTargetBudgetPreview
    service_quote: ComponentExpectedServiceQuote
    active_call_count: int
    active_root_count: int

    @property
    def quote(self) -> ComponentExpectedServiceQuote:
        """Compatibility alias used by the existing online controller."""

        return self.service_quote


def lower_shared_weight_target(
    estimate: SharedWeightTargetEstimate,
    *,
    active_call_count: int,
    active_root_count: int,
) -> SharedWeightQuoteCertificate:
    """Lower shared-weight state to the existing opaque quote contract."""

    calls = _nonnegative_int("active call count", active_call_count)
    roots = _nonnegative_int("active root count", active_root_count)
    if roots > calls:
        raise SharedWeightQuoteError("active root count cannot exceed active calls")
    readiness_debt = _multiply(
        estimate.successor_root_mass,
        estimate.successor_readiness_delay_seconds,
    )
    service_gap_debt = _multiply(
        estimate.successor_service_work,
        estimate.successor_service_gap_seconds,
    )
    semantic_successor_debt = PrivateInterval(
        float(readiness_debt.lower) + float(service_gap_debt.lower),
        float(readiness_debt.upper) + float(service_gap_debt.upper),
    )
    preview = PrivateTargetBudgetPreview(
        component_instance_id=estimate.component_instance_id,
        source_budget_bytes=estimate.source_budget_bytes,
        target_budget_bytes=estimate.target_budget_bytes,
        service_work=estimate.current_service_work,
        service_rate=estimate.target_service_rate,
        service_horizon_seconds=estimate.service_horizon_seconds,
        recovery_effects=(),
        transition_seconds=estimate.transition_seconds,
        feasibility=estimate.feasibility,
        exact_effect_set=estimate.exact_effect_set,
        confidence=estimate.confidence,
        semantic_epoch=estimate.semantic_epoch,
        physical_epoch=estimate.physical_epoch,
        cut_monotonic_ns=estimate.cut_monotonic_ns,
        latest_observation_finished_monotonic_ns=(
            estimate.latest_observation_finished_monotonic_ns
        ),
        semantic_recovery_debt=semantic_successor_debt,
        shared_execution_stall_fraction=(
            estimate.shared_execution_stall_fraction
        ),
        semantic_recovery_expected_seconds=(
            estimate.semantic_recovery_expected_seconds
        ),
        semantic_recovery_uncertainty_seconds=(
            estimate.semantic_recovery_uncertainty_seconds
        ),
    )

    work_mean = (
        float(estimate.current_service_work.lower)
        + float(estimate.current_service_work.upper)
    ) / 2.0
    if work_mean == 0.0:
        mean = uncertainty = comparison_uncertainty = 0.0
        status = "EXPECTED_SERVICE_COST_AVAILABLE"
        censored = False
    elif estimate.expected_target_service_rate is None:
        mean = uncertainty = comparison_uncertainty = None
        status = "EXPECTED_SERVICE_COST_UNAVAILABLE"
        censored = None
    else:
        horizon = float(estimate.service_horizon_seconds)
        expected_rate = float(estimate.expected_target_service_rate)
        clear_seconds = work_mean / expected_rate
        mean = bounded_linear_root_flow_seconds(
            work=work_mean,
            clear_seconds=clear_seconds,
            horizon_seconds=horizon,
        )
        lower_work = float(estimate.current_service_work.lower)
        upper_work = float(estimate.current_service_work.upper)
        interval_lower = bounded_linear_root_flow_seconds(
            work=lower_work,
            clear_seconds=(
                lower_work / float(estimate.target_service_rate.upper)
            ),
            horizon_seconds=horizon,
        )
        interval_upper = bounded_linear_root_flow_seconds(
            work=upper_work,
            clear_seconds=(
                upper_work / float(estimate.target_service_rate.lower)
            ),
            horizon_seconds=horizon,
        )
        uncertainty = max(mean - interval_lower, interval_upper - mean)
        rate_uncertainty = float(estimate.target_service_rate_uncertainty or 0.0)
        # Keep the hard, finite-sample service envelope available for audit
        # and horizon censoring, but do not reinterpret its physical extrema
        # as a probabilistic action-confidence radius.  The allocator compares
        # point predictions, so its gate uses only the CMM's one-step rate
        # prediction scale propagated to seconds (delta method).  Mixing the
        # empirical-Bernstein safety envelope into this field made one sparse
        # batch expand a sub-second comparison gate to the full service
        # horizon, even when a calibrated point response was available.
        slow_rate = max(1e-12, expected_rate - rate_uncertainty)
        fast_rate = expected_rate + rate_uncertainty
        comparison_uncertainty = max(
            abs(
                bounded_linear_root_flow_seconds(
                    work=work_mean,
                    clear_seconds=work_mean / candidate_rate,
                    horizon_seconds=horizon,
                )
                - mean
            )
            for candidate_rate in (slow_rate, fast_rate)
        )
        censored = bool(
            upper_work / float(estimate.target_service_rate.lower) >= horizon
        )
        status = "EXPECTED_SERVICE_COST_AVAILABLE"

    service_quote = ComponentExpectedServiceQuote(
        component_instance_id=estimate.component_instance_id,
        source_budget_bytes=estimate.source_budget_bytes,
        target_budget_bytes=estimate.target_budget_bytes,
        mean_seconds=mean,
        uncertainty_seconds=uncertainty,
        comparison_uncertainty_seconds=comparison_uncertainty,
        status=status,
        semantic_epoch=estimate.semantic_epoch,
        physical_epoch=estimate.physical_epoch,
        cut_monotonic_ns=estimate.cut_monotonic_ns,
        latest_observation_finished_monotonic_ns=(
            estimate.latest_observation_finished_monotonic_ns
        ),
        current_frontier_horizon_censored=censored,
        service_feasible=(
            estimate.feasibility == FEASIBLE
            and estimate.target_budget_bytes
            >= estimate.minimum_service_budget_bytes
        ),
        minimum_service_budget_bytes=estimate.minimum_service_budget_bytes,
    )
    return SharedWeightQuoteCertificate(
        preview=preview,
        service_quote=service_quote,
        active_call_count=calls,
        active_root_count=roots,
    )
