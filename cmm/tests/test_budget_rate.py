from cmm.budget_rate import (
    ObservedBudgetRate,
    interpolate_causal_budget_rate,
)
from cmm.service_rate import CausalServiceRateEstimate
from cmm.quote import PrivateInterval


CUT = 10_000


def _support(budget: int, lower: float, upper: float):
    return ObservedBudgetRate(
        budget_bytes=budget,
        estimate=CausalServiceRateEstimate(
            rate=PrivateInterval(lower, upper),
            status="TEST_SUPPORT",
            sample_count=20,
            latest_observation_finished_monotonic_ns=CUT - 1,
            confidence=0.9,
            cut_monotonic_ns=CUT,
        ),
    )


def _interpolate(support, target):
    return interpolate_causal_budget_rate(
        support,
        target_budget_bytes=target,
        cut_monotonic_ns=CUT,
        physical_rate_lower=1.0,
        physical_rate_upper=10.0,
    )


def test_direct_budget_support_is_preserved() -> None:
    result = _interpolate([_support(40, 2.0, 3.0)], 40)

    assert result.status == "DIRECT_RUNTIME_SUPPORT"
    assert result.rate == PrivateInterval(2.0, 3.0)


def test_unseen_budget_uses_monotone_neighbor_bracket() -> None:
    result = _interpolate(
        [_support(40, 2.0, 3.0), _support(60, 4.0, 5.0)],
        50,
    )

    assert result.status == "MONOTONE_BRACKETED_RUNTIME_SUPPORT"
    assert result.rate == PrivateInterval(2.0, 5.0)
    assert result.lower_support_budget_bytes == 40
    assert result.upper_support_budget_bytes == 60


def test_one_sided_support_retains_physical_unknown_side() -> None:
    above = _interpolate([_support(40, 2.0, 3.0)], 60)
    below = _interpolate([_support(60, 4.0, 5.0)], 40)

    assert above.rate == PrivateInterval(2.0, 10.0)
    assert below.rate == PrivateInterval(1.0, 5.0)


def test_conflicting_monotone_support_falls_back_instead_of_repairing() -> None:
    result = _interpolate(
        [_support(40, 8.0, 9.0), _support(60, 2.0, 3.0)],
        50,
    )

    assert result.status == "MONOTONIC_SUPPORT_CONFLICT_PHYSICAL_BOUNDS"
    assert result.rate == PrivateInterval(1.0, 10.0)
    assert result.confidence == 0.0


def test_no_support_does_not_invent_a_curve() -> None:
    result = _interpolate([], 50)

    assert result.status == "NO_RUNTIME_SUPPORT_PHYSICAL_BOUNDS"
    assert result.rate == PrivateInterval(1.0, 10.0)
