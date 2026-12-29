import pytest

from gmm.types import ServingInfo

from cmm.quote import PrivateInterval
from kvcached.cmm_adapter.serving import (
    BudgetedServingSnapshot,
    ServingInfoQuoteInputError,
    anonymous_service_work,
    budgeted_completed_work_windows,
    completed_work_window,
)


def _snapshot(
    timestamp_us: int,
    completions: int,
    *,
    arrivals: int | None = None,
    pending: int = 0,
    component: str = "parent",
) -> ServingInfo:
    return ServingInfo(
        serving_enabled=1,
        arrival_count=completions if arrivals is None else arrivals,
        completion_count=completions,
        pending_count=pending,
        last_update_ts_us=timestamp_us,
        component_name=component,
    )


def test_serving_counter_diff_produces_monotonic_work_window() -> None:
    window = completed_work_window(
        _snapshot(1_000_000, 4),
        _snapshot(2_000_000, 7),
    )

    assert window.started_at_monotonic_ns == 1_000_000_000
    assert window.finished_at_monotonic_ns == 2_000_000_000
    assert window.completed_work_units == 3.0
    assert window.rate == 3.0


def test_anonymous_work_covers_pending_and_inflight_uncertainty() -> None:
    serving = _snapshot(
        1_000_000,
        completions=5,
        arrivals=12,
        pending=3,
    )

    assert anonymous_service_work(serving) == PrivateInterval(3.0, 7.0)


def test_budget_change_window_is_not_attributed_to_either_arm() -> None:
    snapshots = (
        BudgetedServingSnapshot(40, _snapshot(1_000_000, 1)),
        BudgetedServingSnapshot(40, _snapshot(2_000_000, 3)),
        BudgetedServingSnapshot(60, _snapshot(3_000_000, 5)),
        BudgetedServingSnapshot(60, _snapshot(4_000_000, 8)),
    )

    windows = budgeted_completed_work_windows(snapshots)

    assert [item.budget_bytes for item in windows] == [40, 60]
    assert [item.window.completed_work_units for item in windows] == [2.0, 3.0]


def test_counter_regression_is_rejected() -> None:
    with pytest.raises(ServingInfoQuoteInputError, match="regressed"):
        completed_work_window(
            _snapshot(1_000_000, 4),
            _snapshot(2_000_000, 3),
        )
