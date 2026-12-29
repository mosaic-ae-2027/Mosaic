import pytest

from cmm.service_rate import (
    CausalServiceRateError,
    CompletedWorkWindow,
    estimate_causal_service_rate,
)


def _window(index: int, rate: float) -> CompletedWorkWindow:
    start = (index + 1) * 1_000_000_000
    return CompletedWorkWindow(
        started_at_monotonic_ns=start,
        finished_at_monotonic_ns=start + 1_000_000_000,
        completed_work_units=rate,
    )


def test_cold_start_uses_physical_bounds() -> None:
    estimate = estimate_causal_service_rate(
        [_window(0, 5.0), _window(1, 5.0)],
        cut_monotonic_ns=4_000_000_000,
        physical_rate_lower=1.0,
        physical_rate_upper=10.0,
        minimum_samples=4,
    )

    assert estimate.status == "COLD_START_PHYSICAL_BOUNDS"
    assert estimate.rate.lower == 1.0
    assert estimate.rate.upper == 10.0
    assert estimate.sample_count == 2


def test_future_observation_does_not_change_earlier_estimate() -> None:
    past = [_window(index, 5.0) for index in range(8)]
    future = _window(100, 10.0)
    kwargs = {
        "cut_monotonic_ns": 10_000_000_000,
        "physical_rate_lower": 1.0,
        "physical_rate_upper": 10.0,
        "minimum_samples": 4,
        "maximum_decision_cuts": 8,
    }

    without_future = estimate_causal_service_rate(past, **kwargs)
    with_future = estimate_causal_service_rate([*past, future], **kwargs)

    assert with_future == without_future
    assert with_future.uses_future_observation is False


def test_sustained_online_support_narrows_rate_envelope() -> None:
    observations = [_window(index, 5.0) for index in range(512)]
    estimate = estimate_causal_service_rate(
        observations,
        cut_monotonic_ns=514_000_000_000,
        physical_rate_lower=1.0,
        physical_rate_upper=10.0,
        minimum_samples=4,
        maximum_decision_cuts=64,
        maximum_recent_samples=512,
    )

    assert estimate.status == "BOUNDED_EMPIRICAL_BERNSTEIN"
    assert 3.0 < estimate.rate.lower < 5.0
    assert 5.0 < estimate.rate.upper < 7.0
    assert estimate.latest_observation_finished_monotonic_ns < estimate.cut_monotonic_ns


def test_overlapping_eligible_windows_are_rejected() -> None:
    left = CompletedWorkWindow(1_000_000_000, 3_000_000_000, 5.0)
    right = CompletedWorkWindow(2_000_000_000, 4_000_000_000, 5.0)

    with pytest.raises(CausalServiceRateError, match="non-overlapping"):
        estimate_causal_service_rate(
            [left, right],
            cut_monotonic_ns=5_000_000_000,
            physical_rate_lower=1.0,
            physical_rate_upper=10.0,
            minimum_samples=2,
        )
