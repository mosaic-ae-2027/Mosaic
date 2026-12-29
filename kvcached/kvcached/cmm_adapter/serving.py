"""Adapt generic GMM ServingInfo snapshots to KVCached-local quote inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

from gmm.types import ServingInfo

from cmm.service_rate import CompletedWorkWindow
from cmm.quote import PrivateInterval


class ServingInfoQuoteInputError(ValueError):
    pass


@dataclass(frozen=True)
class BudgetedServingSnapshot:
    budget_bytes: int
    serving: ServingInfo

    def __post_init__(self) -> None:
        if (
            not isinstance(self.budget_bytes, int)
            or isinstance(self.budget_bytes, bool)
            or self.budget_bytes <= 0
        ):
            raise ServingInfoQuoteInputError("budget must be positive")
        if not self.serving.is_active:
            raise ServingInfoQuoteInputError("ServingInfo snapshot is inactive")


@dataclass(frozen=True)
class BudgetedCompletedWorkWindow:
    budget_bytes: int
    window: CompletedWorkWindow


def anonymous_service_work(serving: ServingInfo) -> PrivateInterval:
    """Return OS-only outstanding request-equivalent work.

    ``pending_count`` is always available.  When arrival accounting is active,
    ``in_flight_count`` additionally includes running work.  The interval
    exposes that instrumentation uncertainty without consulting AME state.
    """

    if not serving.is_active:
        raise ServingInfoQuoteInputError("ServingInfo snapshot is inactive")
    pending = max(0, int(serving.pending_count))
    in_flight = max(0, int(serving.in_flight_count))
    return PrivateInterval(float(pending), float(max(pending, in_flight)))


def completed_work_window(
    previous: ServingInfo, current: ServingInfo
) -> CompletedWorkWindow:
    """Diff two same-component monotonic snapshots into one rate window."""

    if not previous.is_active or not current.is_active:
        raise ServingInfoQuoteInputError("ServingInfo snapshot is inactive")
    if (
        previous.component_name
        and current.component_name
        and previous.component_name != current.component_name
    ):
        raise ServingInfoQuoteInputError("ServingInfo components differ")
    if current.last_update_ts_us <= previous.last_update_ts_us:
        raise ServingInfoQuoteInputError("ServingInfo timestamps did not advance")
    completed = int(current.completion_count) - int(previous.completion_count)
    if completed < 0:
        raise ServingInfoQuoteInputError("completion counter regressed")
    return CompletedWorkWindow(
        started_at_monotonic_ns=int(previous.last_update_ts_us) * 1_000,
        finished_at_monotonic_ns=int(current.last_update_ts_us) * 1_000,
        completed_work_units=float(completed),
    )


def budgeted_completed_work_windows(
    snapshots: Sequence[BudgetedServingSnapshot],
) -> Tuple[BudgetedCompletedWorkWindow, ...]:
    """Build disjoint windows and omit intervals spanning a budget change."""

    ordered = tuple(
        sorted(snapshots, key=lambda item: item.serving.last_update_ts_us)
    )
    components = {
        item.serving.component_name
        for item in ordered
        if item.serving.component_name
    }
    if len(components) > 1:
        raise ServingInfoQuoteInputError("snapshot stream mixes components")
    output = []
    for previous, current in zip(ordered, ordered[1:]):
        if previous.budget_bytes != current.budget_bytes:
            continue
        output.append(
            BudgetedCompletedWorkWindow(
                budget_bytes=current.budget_bytes,
                window=completed_work_window(previous.serving, current.serving),
            )
        )
    return tuple(output)
