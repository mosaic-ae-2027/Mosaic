import pytest

from cmm.root_flow import bounded_linear_root_flow_seconds


def test_queue_that_clears_inside_horizon_uses_triangular_area() -> None:
    assert bounded_linear_root_flow_seconds(
        work=4.0,
        clear_seconds=2.0,
        horizon_seconds=10.0,
    ) == pytest.approx(4.0)


def test_queue_beyond_horizon_retains_capacity_marginal_value() -> None:
    slow = bounded_linear_root_flow_seconds(
        work=40.0,
        clear_seconds=20.0,
        horizon_seconds=10.0,
    )
    fast = bounded_linear_root_flow_seconds(
        work=40.0,
        clear_seconds=16.0,
        horizon_seconds=10.0,
    )

    assert slow == pytest.approx(300.0)
    assert fast == pytest.approx(275.0)
    assert fast < slow


def test_zero_work_has_zero_debt() -> None:
    assert bounded_linear_root_flow_seconds(
        work=0.0,
        clear_seconds=0.0,
        horizon_seconds=10.0,
    ) == 0.0
