"""Causal online service-rate envelopes for component-local budget quotes.

The estimator consumes disjoint, completed component-local windows.  A window
is either effective wall-clock service under continuous backlog or one
unambiguously observed completed batch under sparse load.  It reports
completed root-equivalent work divided by exposure, so cache behavior,
batching, and other private runtime effects are reflected in the observed
rate without becoming GMM inputs.

For a finite preregistered number of decision cuts, the implementation uses a
bounded empirical-Bernstein interval with a union-budgeted error probability.
It is an OS estimator, not the paper's PL novelty.  When support is too small,
it returns the component-declared physical rate bounds instead of extrapolating
from an offline workload profile.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from cmm.quote import PrivateInterval


class CausalServiceRateError(ValueError):
    pass


def _finite(name: str, value: Any, *, nonnegative: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise CausalServiceRateError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or (nonnegative and result < 0.0):
        qualifier = " and nonnegative" if nonnegative else ""
        raise CausalServiceRateError(f"{name} must be finite{qualifier}")
    return result


def _positive_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise CausalServiceRateError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class CompletedWorkWindow:
    """One disjoint component-local rate observation."""

    started_at_monotonic_ns: int
    finished_at_monotonic_ns: int
    completed_work_units: float

    def __post_init__(self) -> None:
        start = _positive_int(
            "started_at_monotonic_ns", self.started_at_monotonic_ns
        )
        finish = _positive_int(
            "finished_at_monotonic_ns", self.finished_at_monotonic_ns
        )
        if finish <= start:
            raise CausalServiceRateError("work window must have positive exposure")
        _finite(
            "completed_work_units",
            self.completed_work_units,
            nonnegative=True,
        )

    @property
    def exposure_seconds(self) -> float:
        return (self.finished_at_monotonic_ns - self.started_at_monotonic_ns) / 1e9

    @property
    def rate(self) -> float:
        return float(self.completed_work_units) / self.exposure_seconds


@dataclass(frozen=True)
class CausalServiceRateEstimate:
    rate: PrivateInterval
    status: str
    sample_count: int
    latest_observation_finished_monotonic_ns: int
    confidence: float
    cut_monotonic_ns: int
    expected_rate: float | None = None
    prediction_uncertainty_rate: float | None = None
    uses_future_observation: bool = False

    def __post_init__(self) -> None:
        if self.uses_future_observation:
            raise CausalServiceRateError(
                "a causal rate estimate cannot use future observations"
            )
        optional = (self.expected_rate, self.prediction_uncertainty_rate)
        if any(item is not None for item in optional):
            if any(item is None for item in optional):
                raise CausalServiceRateError(
                    "expected rate and prediction uncertainty are paired"
                )
            expected = _finite(
                "expected service rate", self.expected_rate, nonnegative=True
            )
            _finite(
                "service-rate prediction uncertainty",
                self.prediction_uncertainty_rate,
                nonnegative=True,
            )
            if expected <= 0.0:
                raise CausalServiceRateError(
                    "expected service rate must be positive"
                )


def estimate_causal_service_rate(
    observations: Sequence[CompletedWorkWindow],
    *,
    cut_monotonic_ns: int,
    physical_rate_lower: float,
    physical_rate_upper: float,
    minimum_samples: int = 4,
    family_error_probability: float = 0.05,
    maximum_decision_cuts: int = 512,
    maximum_recent_samples: int = 32,
) -> CausalServiceRateEstimate:
    """Estimate a rate using only disjoint windows completed before ``cut``."""

    cut = _positive_int("cut_monotonic_ns", cut_monotonic_ns)
    rate_lower = _finite(
        "physical_rate_lower", physical_rate_lower, nonnegative=True
    )
    rate_upper = _finite(
        "physical_rate_upper", physical_rate_upper, nonnegative=True
    )
    if rate_lower <= 0.0 or rate_lower > rate_upper:
        raise CausalServiceRateError("physical rate bounds are invalid")
    _positive_int("minimum_samples", minimum_samples)
    _positive_int("maximum_decision_cuts", maximum_decision_cuts)
    _positive_int("maximum_recent_samples", maximum_recent_samples)
    family_delta = _finite(
        "family_error_probability",
        family_error_probability,
        nonnegative=True,
    )
    if not 0.0 < family_delta < 1.0:
        raise CausalServiceRateError(
            "family error probability must lie in (0, 1)"
        )

    eligible = sorted(
        (
            item
            for item in observations
            if item.finished_at_monotonic_ns <= cut
        ),
        key=lambda item: (
            item.started_at_monotonic_ns,
            item.finished_at_monotonic_ns,
        ),
    )
    for left, right in zip(eligible, eligible[1:]):
        if right.started_at_monotonic_ns < left.finished_at_monotonic_ns:
            raise CausalServiceRateError(
                "service-rate windows must be non-overlapping"
            )
    eligible = eligible[-maximum_recent_samples:]
    latest = max(
        (item.finished_at_monotonic_ns for item in eligible), default=0
    )
    if len(eligible) < minimum_samples:
        return CausalServiceRateEstimate(
            rate=PrivateInterval(rate_lower, rate_upper),
            status="COLD_START_PHYSICAL_BOUNDS",
            sample_count=len(eligible),
            latest_observation_finished_monotonic_ns=latest,
            confidence=0.0,
            cut_monotonic_ns=cut,
        )

    rates = [min(rate_upper, max(rate_lower, item.rate)) for item in eligible]
    count = len(rates)
    mean = sum(rates) / count
    variance = (
        sum((item - mean) ** 2 for item in rates) / (count - 1)
        if count > 1
        else 0.0
    )
    per_cut_delta = family_delta / maximum_decision_cuts
    logarithm = math.log(3.0 / per_cut_delta)
    radius = math.sqrt(2.0 * variance * logarithm / count) + (
        3.0 * rate_upper * logarithm / count
    )
    lower = max(rate_lower, mean - radius)
    upper = min(rate_upper, mean + radius)
    return CausalServiceRateEstimate(
        rate=PrivateInterval(lower, upper),
        status="BOUNDED_EMPIRICAL_BERNSTEIN",
        sample_count=count,
        latest_observation_finished_monotonic_ns=latest,
        confidence=1.0 - family_delta,
        cut_monotonic_ns=cut,
        expected_rate=mean,
        # This is a one-step prediction scale, not the confidence radius for
        # the mean.  Runtime variability must remain visible to the action
        # confidence gate even after many observations.
        prediction_uncertainty_rate=math.sqrt(variance),
    )
