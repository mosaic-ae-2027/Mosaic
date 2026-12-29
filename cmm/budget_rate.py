"""Monotone online service-rate curve over a component's budget lattice.

The method does not pre-profile a KV-budget/latency response curve.  It learns
only budget points actually observed at runtime.  For an unobserved target it
uses the weak free-disposal property: a component can leave additional memory
unused, so its best attainable service rate is non-decreasing in its budget.
The resulting interval is intentionally broad when neighboring support is
missing; no prefix-cache hit rate or component type is exposed to the GMM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from cmm.service_rate import CausalServiceRateEstimate
from cmm.quote import PrivateInterval


class CausalBudgetRateCurveError(ValueError):
    pass


@dataclass(frozen=True)
class ObservedBudgetRate:
    budget_bytes: int
    estimate: CausalServiceRateEstimate

    def __post_init__(self) -> None:
        if (
            not isinstance(self.budget_bytes, int)
            or isinstance(self.budget_bytes, bool)
            or self.budget_bytes < 0
        ):
            raise CausalBudgetRateCurveError("budget must be nonnegative")


@dataclass(frozen=True)
class TargetBudgetRateEnvelope:
    target_budget_bytes: int
    rate: PrivateInterval
    status: str
    lower_support_budget_bytes: int | None
    upper_support_budget_bytes: int | None
    support_count: int
    confidence: float
    cut_monotonic_ns: int
    free_disposal_assumption: bool = True

    def __post_init__(self) -> None:
        if not self.free_disposal_assumption:
            raise CausalBudgetRateCurveError(
                "monotone interpolation requires free disposal"
            )


def interpolate_causal_budget_rate(
    support: Sequence[ObservedBudgetRate],
    *,
    target_budget_bytes: int,
    cut_monotonic_ns: int,
    physical_rate_lower: float,
    physical_rate_upper: float,
) -> TargetBudgetRateEnvelope:
    """Return the tightest monotone interval implied by causal support."""

    if (
        not isinstance(target_budget_bytes, int)
        or isinstance(target_budget_bytes, bool)
        or target_budget_bytes < 0
    ):
        raise CausalBudgetRateCurveError("target budget must be nonnegative")
    if (
        not isinstance(cut_monotonic_ns, int)
        or isinstance(cut_monotonic_ns, bool)
        or cut_monotonic_ns <= 0
    ):
        raise CausalBudgetRateCurveError("cut must be positive")
    if not 0.0 < physical_rate_lower <= physical_rate_upper:
        raise CausalBudgetRateCurveError("physical rate bounds are invalid")

    by_budget = {}
    for item in support:
        if item.budget_bytes in by_budget:
            raise CausalBudgetRateCurveError("budget support is duplicated")
        if item.estimate.cut_monotonic_ns > cut_monotonic_ns:
            raise CausalBudgetRateCurveError(
                "rate support was computed after the target cut"
            )
        by_budget[item.budget_bytes] = item

    lower_rows = [
        item for item in support if item.budget_bytes <= target_budget_bytes
    ]
    upper_rows = [
        item for item in support if item.budget_bytes >= target_budget_bytes
    ]
    lower_row = max(lower_rows, key=lambda item: item.budget_bytes, default=None)
    upper_row = min(upper_rows, key=lambda item: item.budget_bytes, default=None)
    lower = (
        physical_rate_lower
        if lower_row is None
        else max(physical_rate_lower, float(lower_row.estimate.rate.lower))
    )
    upper = (
        physical_rate_upper
        if upper_row is None
        else min(physical_rate_upper, float(upper_row.estimate.rate.upper))
    )
    supporting = tuple(
        {item.budget_bytes: item for item in (lower_row, upper_row) if item is not None}.values()
    )
    if lower > upper:
        # No isotonic repair is performed silently. Conflicting runtime
        # evidence revokes its own authority and reverts to physical bounds.
        return TargetBudgetRateEnvelope(
            target_budget_bytes=target_budget_bytes,
            rate=PrivateInterval(physical_rate_lower, physical_rate_upper),
            status="MONOTONIC_SUPPORT_CONFLICT_PHYSICAL_BOUNDS",
            lower_support_budget_bytes=(
                None if lower_row is None else lower_row.budget_bytes
            ),
            upper_support_budget_bytes=(
                None if upper_row is None else upper_row.budget_bytes
            ),
            support_count=len(supporting),
            confidence=0.0,
            cut_monotonic_ns=cut_monotonic_ns,
        )
    if lower_row is not None and upper_row is not None:
        status = (
            "DIRECT_RUNTIME_SUPPORT"
            if lower_row.budget_bytes == upper_row.budget_bytes
            else "MONOTONE_BRACKETED_RUNTIME_SUPPORT"
        )
    elif supporting:
        status = "ONE_SIDED_MONOTONE_RUNTIME_SUPPORT"
    else:
        status = "NO_RUNTIME_SUPPORT_PHYSICAL_BOUNDS"
    confidence = (
        min(float(item.estimate.confidence) for item in supporting)
        if supporting
        else 0.0
    )
    return TargetBudgetRateEnvelope(
        target_budget_bytes=target_budget_bytes,
        rate=PrivateInterval(lower, upper),
        status=status,
        lower_support_budget_bytes=(
            None if lower_row is None else lower_row.budget_bytes
        ),
        upper_support_budget_bytes=(
            None if upper_row is None else upper_row.budget_bytes
        ),
        support_count=len(supporting),
        confidence=confidence,
        cut_monotonic_ns=cut_monotonic_ns,
    )
