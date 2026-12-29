"""Component-neutral causal profiles for byte-budget transitions.

The GMM never consumes native migration units.  Each CMM binds its published
``BudgetDomain`` to this profiler, observes strong-terminal wall time, and
quotes only a one-sided interval in seconds.  The same mechanism therefore
applies to execution state, dense weights, and sparse weight partitions.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from cmm.quote import PrivateInterval
from gmm.types import BudgetDomain


class CausalBudgetTransitionProfilerError(ValueError):
    pass


@dataclass(frozen=True)
class BudgetTransitionObservation:
    source_budget_bytes: int
    target_budget_bytes: int
    elapsed_seconds: float
    finished_monotonic_ns: int
    shared_execution_stall_fraction: float | None = None

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in (self.source_budget_bytes, self.target_budget_bytes)
        ):
            raise CausalBudgetTransitionProfilerError(
                "transition budgets must be nonnegative integers"
            )
        if not math.isfinite(float(self.elapsed_seconds)) or self.elapsed_seconds < 0:
            raise CausalBudgetTransitionProfilerError(
                "transition duration must be finite and nonnegative"
            )
        if self.finished_monotonic_ns <= 0:
            raise CausalBudgetTransitionProfilerError(
                "transition finish time must be positive"
            )
        if self.shared_execution_stall_fraction is not None and not (
            math.isfinite(float(self.shared_execution_stall_fraction))
            and 0.0 <= float(self.shared_execution_stall_fraction) <= 1.0
        ):
            raise CausalBudgetTransitionProfilerError(
                "shared execution stall fraction must lie in [0, 1]"
            )


class CausalBudgetTransitionProfiler:
    """Learn conservative transition seconds over a CMM-published lattice."""

    def __init__(
        self,
        *,
        budget_domain: BudgetDomain,
        cold_setup_upper_seconds: float,
        cold_unit_upper_seconds: float,
        minimum_observations: int = 2,
        maximum_recent_observations: int = 32,
    ) -> None:
        for name, value in (
            ("cold setup upper", cold_setup_upper_seconds),
            ("cold unit upper", cold_unit_upper_seconds),
        ):
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise CausalBudgetTransitionProfilerError(
                    f"{name} must be finite and nonnegative"
                )
        if minimum_observations <= 0 or maximum_recent_observations <= 0:
            raise CausalBudgetTransitionProfilerError(
                "transition observation limits must be positive"
            )
        self._domain = budget_domain
        self._setup_upper = float(cold_setup_upper_seconds)
        self._unit_upper = float(cold_unit_upper_seconds)
        self._minimum_observations = int(minimum_observations)
        self._maximum_recent = int(maximum_recent_observations)
        self._normalized_seconds: dict[str, list[tuple[int, float]]] = defaultdict(list)
        self._stall_fractions: dict[str, list[tuple[int, float]]] = defaultdict(list)
        self._observations: list[BudgetTransitionObservation] = []

    def _movement_units(self, source: int, target: int) -> int:
        if not self._domain.contains(source) or not self._domain.contains(target):
            raise CausalBudgetTransitionProfilerError(
                "transition is outside the published budget domain"
            )
        if source == target:
            return 0
        points = tuple(self._domain.discrete_points_bytes)
        if points:
            by_point = {point: index for index, point in enumerate(points)}
            return abs(by_point[target] - by_point[source])
        movement = abs(target - source)
        quantum = int(self._domain.quantum_bytes)
        if movement % quantum:
            raise CausalBudgetTransitionProfilerError(
                "transition is not aligned to the published budget quantum"
            )
        return movement // quantum

    @staticmethod
    def _direction(source: int, target: int) -> str:
        return "grow" if target > source else "shrink"

    def observe(self, observation: BudgetTransitionObservation) -> None:
        units = self._movement_units(
            observation.source_budget_bytes,
            observation.target_budget_bytes,
        )
        if units == 0:
            return
        direction = self._direction(
            observation.source_budget_bytes,
            observation.target_budget_bytes,
        )
        rows = self._normalized_seconds[direction]
        if rows and observation.finished_monotonic_ns <= rows[-1][0]:
            raise CausalBudgetTransitionProfilerError(
                "transition observations must be causally ordered"
            )
        rows.append(
            (
                int(observation.finished_monotonic_ns),
                float(observation.elapsed_seconds) / units,
            )
        )
        del rows[: max(0, len(rows) - self._maximum_recent)]
        if observation.shared_execution_stall_fraction is not None:
            stalls = self._stall_fractions[direction]
            stalls.append(
                (
                    int(observation.finished_monotonic_ns),
                    float(observation.shared_execution_stall_fraction),
                )
            )
            del stalls[: max(0, len(stalls) - self._maximum_recent)]
        self._observations.append(observation)
        del self._observations[
            : max(0, len(self._observations) - 2 * self._maximum_recent)
        ]

    @property
    def observations(self) -> tuple[BudgetTransitionObservation, ...]:
        return tuple(self._observations)

    def interval(self, source: int, target: int) -> PrivateInterval:
        """Return a one-sided transition envelope in wall-clock seconds.

        Before the configured support count is reached, the deployment
        envelope remains a floor.  A first expensive terminal can nevertheless
        raise an optimistic cold bound immediately.  Once enough terminals
        exist, their maximum or mean-plus-three-standard-deviations estimate
        replaces the cold prior in either direction.
        """

        units = self._movement_units(source, target)
        if units == 0:
            return PrivateInterval(0.0, 0.0)
        rows = self._normalized_seconds[self._direction(source, target)]
        cold_upper = self._setup_upper + units * self._unit_upper
        if not rows:
            upper = cold_upper
        else:
            values = [value for _, value in rows]
            mean = sum(values) / len(values)
            deviation = (
                math.sqrt(
                    sum((value - mean) ** 2 for value in values)
                    / (len(values) - 1)
                )
                if len(values) > 1
                else 0.0
            )
            empirical_upper = units * max(max(values), mean + 3.0 * deviation)
            upper = (
                max(cold_upper, empirical_upper)
                if len(rows) < self._minimum_observations
                else empirical_upper
            )
        return PrivateInterval(0.0, max(0.0, upper))

    def shared_stall_fraction_interval(
        self, source: int, target: int
    ) -> PrivateInterval:
        """Return supported shared-path interference without native details.

        A transition terminal is immediately useful for learning action wall
        time, but one completion deficit is not enough to establish a stable
        *fraction* that may subsequently be multiplied by hundreds of live
        roots.  In particular, phase changes in an agent workload can look
        exactly like resize interference in a single before/after window.
        Publish the additional shared-path term only after the same causal
        support threshold used by the transition envelope is reached.  The
        ordinary wall-time interval remains charged before then, so an
        unsupported stall fraction is not interpreted as a free action.
        """

        units = self._movement_units(source, target)
        if units == 0:
            return PrivateInterval(0.0, 0.0)
        rows = self._stall_fractions[self._direction(source, target)]
        if len(rows) < self._minimum_observations:
            return PrivateInterval(0.0, 0.0)
        return PrivateInterval(
            0.0,
            max(value for _, value in rows),
        )
