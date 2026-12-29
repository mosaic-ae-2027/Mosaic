"""Runtime-only quote provider for dense or sparse shared-weight CMMs.

This module deliberately knows neither embedding models nor IVF indexes.  A
local adapter supplies byte-domain targets and target-specific readiness/
transition estimates.  Service-rate support is learned causally from generic
completed-work counters at budgets the component has actually experienced.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from cmm.budget_rate import ObservedBudgetRate, interpolate_causal_budget_rate
from cmm.provider import ComponentQuoteCut
from cmm.quote import PrivateInterval
from cmm.service_rate import CompletedWorkWindow, estimate_causal_service_rate
from cmm.weight_quote import (
    SharedWeightQuoteCertificate,
    SharedWeightTargetEstimate,
    lower_shared_weight_target,
)
from gmm.online.contracts import FEASIBLE
from gmm.types import BudgetDomain


class SharedWeightRuntimeModelError(ValueError):
    pass


@dataclass(frozen=True)
class SharedWeightServingObservation:
    """Component-neutral runtime cut produced by a weight CMM adapter."""

    budget_bytes: int
    arrival_count: int
    completion_count: int
    pending_count: int
    in_flight_count: int
    active_call_count: int
    active_root_count: int
    successor_root_mass: PrivateInterval
    semantic_epoch: int
    observed_at_monotonic_ns: int
    program_arrival_count: int = 0
    program_completion_count: int = 0
    # Cumulative local work belonging to completed program roots.  ``None``
    # preserves the legacy call-counter estimator for older AMS publishers.
    completed_program_work_count: int | None = None
    batch_count: int = 0
    last_batch_latency_us: int = 0
    successor_root_expected: float | None = None
    successor_root_uncertainty: float | None = None
    # A next-invocation frontier already represents local calls. Do not expand
    # it by the historical number of calls in an entire completed program.
    successor_is_next_call: bool = False

    def __post_init__(self) -> None:
        integers = {
            "budget": self.budget_bytes,
            "arrival": self.arrival_count,
            "completion": self.completion_count,
            "pending": self.pending_count,
            "in flight": self.in_flight_count,
            "active calls": self.active_call_count,
            "active roots": self.active_root_count,
            "semantic epoch": self.semantic_epoch,
            "program arrival": self.program_arrival_count,
            "program completion": self.program_completion_count,
            "batch": self.batch_count,
            "last batch latency": self.last_batch_latency_us,
        }
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in integers.values()
        ):
            raise SharedWeightRuntimeModelError(
                "serving observation counters must be nonnegative integers"
            )
        if self.completed_program_work_count is not None and (
            not isinstance(self.completed_program_work_count, int)
            or isinstance(self.completed_program_work_count, bool)
            or self.completed_program_work_count < 0
        ):
            raise SharedWeightRuntimeModelError(
                "completed program work must be a nonnegative integer"
            )
        if (
            self.completed_program_work_count is not None
            and self.completed_program_work_count < self.program_completion_count
        ):
            raise SharedWeightRuntimeModelError(
                "completed program work is smaller than completed hit roots"
            )
        if self.observed_at_monotonic_ns <= 0:
            raise SharedWeightRuntimeModelError("observation time must be positive")
        if self.active_root_count > self.active_call_count:
            raise SharedWeightRuntimeModelError("active roots exceed active calls")
        if (self.successor_root_expected is None) != (
            self.successor_root_uncertainty is None
        ):
            raise SharedWeightRuntimeModelError(
                "successor root expectation and uncertainty must be paired"
            )
        if self.successor_root_expected is not None:
            for name, value in (
                ("successor root expectation", self.successor_root_expected),
                ("successor root uncertainty", self.successor_root_uncertainty),
            ):
                if not math.isfinite(float(value)) or float(value) < 0.0:
                    raise SharedWeightRuntimeModelError(
                        f"{name} must be finite and nonnegative"
                    )

    @property
    def outstanding_work(self) -> int:
        counter_backlog = max(0, self.arrival_count - self.completion_count)
        return max(counter_backlog, self.pending_count, self.in_flight_count)


@dataclass(frozen=True)
class SharedWeightTargetProfile:
    """CMM-local target effects expressed only in objective seconds."""

    readiness_delay_seconds: PrivateInterval
    transition_seconds: PrivateInterval
    minimum_service_budget_bytes: int = 0
    feasibility: str = FEASIBLE
    exact_effect_set: bool = True
    shared_execution_stall_fraction: PrivateInterval = PrivateInterval(0.0, 0.0)
    expected_readiness_delay_seconds: float | None = None
    readiness_uncertainty_seconds: float | None = None

    def __post_init__(self) -> None:
        expected = self.expected_readiness_delay_seconds
        uncertainty = self.readiness_uncertainty_seconds
        if (expected is None) != (uncertainty is None):
            raise SharedWeightRuntimeModelError(
                "readiness expectation and uncertainty must be paired"
            )
        if expected is not None:
            if not math.isfinite(float(expected)) or float(expected) < 0.0:
                raise SharedWeightRuntimeModelError(
                    "readiness expectation must be finite and nonnegative"
                )
            if not math.isfinite(float(uncertainty)) or float(uncertainty) < 0.0:
                raise SharedWeightRuntimeModelError(
                    "readiness uncertainty must be finite and nonnegative"
                )
            if not (
                self.readiness_delay_seconds.lower
                <= float(expected)
                <= self.readiness_delay_seconds.upper
            ):
                raise SharedWeightRuntimeModelError(
                    "readiness expectation lies outside its safety interval"
                )


TargetProfileFn = Callable[
    [SharedWeightServingObservation, int], SharedWeightTargetProfile
]


class SharedWeightRuntimeModel:
    """Causal shared-weight CMM model implementing the common provider API."""

    def __init__(
        self,
        *,
        component_instance_id: str,
        budget_domain: BudgetDomain,
        target_profile: TargetProfileFn,
        physical_rate_lower: float,
        physical_rate_upper: float,
        service_horizon_seconds: float,
        minimum_rate_samples: int = 4,
        maximum_recent_samples: int = 32,
    ) -> None:
        if not component_instance_id:
            raise SharedWeightRuntimeModelError("component id must be nonempty")
        if not 0.0 < physical_rate_lower <= physical_rate_upper:
            raise SharedWeightRuntimeModelError("physical rate bounds are invalid")
        if service_horizon_seconds <= 0.0:
            raise SharedWeightRuntimeModelError("service horizon must be positive")
        self._component = component_instance_id
        self._domain = budget_domain
        self._target_profile = target_profile
        self._rate_lower = float(physical_rate_lower)
        self._rate_upper = float(physical_rate_upper)
        self._horizon = float(service_horizon_seconds)
        self._minimum_samples = int(minimum_rate_samples)
        self._maximum_recent_samples = int(maximum_recent_samples)
        self._windows: dict[int, list[CompletedWorkWindow]] = defaultdict(list)
        self._latest: SharedWeightServingObservation | None = None
        self._multiplicity_latest_pair: tuple[int, int] | None = None
        self._root_work_multiplicity: list[float] = []

    @property
    def component_instance_id(self) -> str:
        return self._component

    @property
    def service_horizon_seconds(self) -> float:
        return self._horizon

    def get_budget_domain(self) -> BudgetDomain:
        return self._domain

    @property
    def service_windows(self) -> Mapping[int, tuple[CompletedWorkWindow, ...]]:
        return {
            int(budget): tuple(windows)
            for budget, windows in self._windows.items()
        }

    def restore_service_windows(
        self, observations: Mapping[int, Sequence[CompletedWorkWindow]]
    ) -> None:
        """Restore bounded, domain-aligned CMM-private causal support."""

        if self._latest is not None:
            raise SharedWeightRuntimeModelError(
                "service support must be restored before live observation"
            )
        for budget, windows in observations.items():
            target = int(budget)
            if not self._domain.contains(target):
                raise SharedWeightRuntimeModelError(
                    "restored service support is outside the CMM domain"
                )
            ordered = sorted(
                tuple(windows), key=lambda row: row.started_at_monotonic_ns
            )
            for left, right in zip(ordered, ordered[1:]):
                if right.started_at_monotonic_ns < left.finished_at_monotonic_ns:
                    raise SharedWeightRuntimeModelError(
                        "restored service windows overlap"
                    )
            self._windows[target] = ordered[-self._maximum_recent_samples :]

    def observe(self, observation: SharedWeightServingObservation) -> None:
        """Commit one causal counter cut; budget changes split rate windows."""

        if not self._domain.contains(observation.budget_bytes):
            raise SharedWeightRuntimeModelError(
                "observation budget is outside the CMM domain"
            )
        previous = self._latest
        completed_work = (
            observation.completion_count
            if observation.completed_program_work_count is None
            else observation.completed_program_work_count
        )
        pair = (completed_work, observation.program_completion_count)
        # Estimate calls per hit root only from roots whose lifetime is
        # complete.  Calls accumulated by still-live roots are right-censored:
        # treating them as complete made long iterative agents appear to need
        # progressively more *future* work even as they approached exit.
        if (
            pair != self._multiplicity_latest_pair
            and observation.program_completion_count > 0
        ):
            self._root_work_multiplicity = [
                float(completed_work)
                / float(observation.program_completion_count)
            ]
        self._multiplicity_latest_pair = pair
        if previous is not None:
            if observation.observed_at_monotonic_ns <= previous.observed_at_monotonic_ns:
                raise SharedWeightRuntimeModelError("observations are not monotonic")
            if observation.completion_count < previous.completion_count:
                raise SharedWeightRuntimeModelError("completion counter regressed")
            if observation.arrival_count < previous.arrival_count:
                raise SharedWeightRuntimeModelError("arrival counter regressed")
            if observation.batch_count < previous.batch_count:
                raise SharedWeightRuntimeModelError("batch counter regressed")
            if observation.budget_bytes == previous.budget_bytes:
                completed = observation.completion_count - previous.completion_count
                # Nonempty endpoints alone do not certify continuous backlog:
                # old work may drain and new arrivals refill the queue between
                # cuts. If completions cannot drain the original backlog, the
                # interval is not arrival-limited. Otherwise use an identified
                # completed batch below, not the polling interval's wall time.
                if (
                    previous.outstanding_work > completed
                    and observation.outstanding_work > 0
                ):
                    self._windows[observation.budget_bytes].append(
                        CompletedWorkWindow(
                            started_at_monotonic_ns=previous.observed_at_monotonic_ns,
                            finished_at_monotonic_ns=observation.observed_at_monotonic_ns,
                            completed_work_units=float(completed),
                        )
                    )
                    self._windows[observation.budget_bytes] = self._windows[
                        observation.budget_bytes
                    ][-self._maximum_recent_samples :]
                else:
                    # Sparse agent stages often finish between controller
                    # cuts, so wall-clock throughput is arrival-limited and
                    # must not be treated as capacity.  MOCI nevertheless
                    # carries one component-neutral completed-batch latency.
                    # If exactly one batch completed in this interval, its
                    # work/latency ratio is a causal busy-service sample.
                    batches = observation.batch_count - previous.batch_count
                    duration_ns = int(observation.last_batch_latency_us) * 1_000
                    interval_ns = (
                        observation.observed_at_monotonic_ns
                        - previous.observed_at_monotonic_ns
                    )
                    if (
                        batches == 1
                        and completed > 0
                        and duration_ns > 0
                        and duration_ns <= interval_ns
                    ):
                        finished_ns = observation.observed_at_monotonic_ns
                        self._windows[observation.budget_bytes].append(
                            CompletedWorkWindow(
                                started_at_monotonic_ns=(
                                    finished_ns - duration_ns
                                ),
                                finished_at_monotonic_ns=finished_ns,
                                completed_work_units=float(completed),
                            )
                        )
                        self._windows[observation.budget_bytes] = self._windows[
                            observation.budget_bytes
                        ][-self._maximum_recent_samples :]
        self._latest = observation

    def _successor_work_mass(self, roots: PrivateInterval) -> PrivateInterval:
        """Translate AMS root mass into local work units without exporting it."""

        values = self._root_work_multiplicity
        if not values:
            multiplier = PrivateInterval(1.0, 1.0)
        else:
            mean = sum(values) / len(values)
            deviation = (
                math.sqrt(
                    sum((value - mean) ** 2 for value in values)
                    / (len(values) - 1)
                )
                if len(values) > 1
                else 0.0
            )
            multiplier = PrivateInterval(
                max(0.0, mean - 3.0 * deviation),
                max(max(values), mean + 3.0 * deviation),
            )
        return PrivateInterval(
            float(roots.lower) * float(multiplier.lower),
            float(roots.upper) * float(multiplier.upper),
        )

    def _successor_work_distribution(
        self,
        *,
        root_expected: float,
        root_uncertainty: float,
    ) -> tuple[float, float]:
        """Return private mean/std of local work induced by future roots.

        If each hit root lowers to an iid number ``M`` of local calls and the
        number of hit roots is ``R``, the random-sum identity gives
        ``Var(sum_{i=1}^R M_i) = E[R]Var(M) + Var(R)E[M]^2``.  This is used
        only for the expected-cost confidence path; conservative AMS support
        remains in ``_successor_work_mass``.
        """

        values = self._root_work_multiplicity
        if not values:
            multiplicity_mean = 1.0
            multiplicity_variance = 0.0
        else:
            multiplicity_mean = sum(values) / len(values)
            multiplicity_variance = (
                sum((value - multiplicity_mean) ** 2 for value in values)
                / (len(values) - 1)
                if len(values) > 1
                else 0.0
            )
        expected = float(root_expected) * multiplicity_mean
        variance = (
            float(root_expected) * multiplicity_variance
            + float(root_uncertainty) ** 2 * multiplicity_mean**2
        )
        return expected, math.sqrt(max(0.0, variance))

    def _demand_conditioned_windows(
        self,
        windows: Sequence[CompletedWorkWindow],
        *,
        work_hint: float | None,
    ) -> tuple[CompletedWorkWindow, ...]:
        """Select causal windows nearest to the private local work scale.

        Shared-weight components commonly batch work, so rates measured for a
        one-item batch and a saturated batch are different operating points,
        not interchangeable noise.  The work hint is derived inside this CMM
        from current counters or AMS successor mass; neither the hint nor the
        selected batch scale crosses the quote boundary.
        """

        rows = tuple(windows)
        if work_hint is None or float(work_hint) <= 0.0 or not rows:
            return rows
        positive = tuple(row for row in rows if row.completed_work_units > 0.0)
        if not positive:
            return rows
        target = min(
            max(1.0, float(work_hint)),
            max(float(row.completed_work_units) for row in positive),
        )
        by_distance: dict[float, list[CompletedWorkWindow]] = defaultdict(list)
        for row in positive:
            distance = abs(
                math.log2(float(row.completed_work_units) / target)
            )
            by_distance[round(distance, 12)].append(row)
        selected: list[CompletedWorkWindow] = []
        for distance in sorted(by_distance):
            selected.extend(by_distance[distance])
            if len(selected) >= self._minimum_samples:
                break
        return tuple(
            sorted(selected, key=lambda row: row.started_at_monotonic_ns)
        )

    def _rate_support(
        self,
        cut_monotonic_ns: int,
        *,
        work_hint: float | None = None,
    ) -> tuple[ObservedBudgetRate, ...]:
        effective_hint = work_hint
        if work_hint is not None and float(work_hint) > 0.0:
            positive_maxima = [
                max(
                    float(row.completed_work_units)
                    for row in windows
                    if row.completed_work_units > 0.0
                )
                for windows in self._windows.values()
                if any(row.completed_work_units > 0.0 for row in windows)
            ]
            if positive_maxima:
                effective_hint = min(
                    max(1.0, float(work_hint)),
                    min(positive_maxima),
                )
        result = []
        for budget, windows in sorted(self._windows.items()):
            conditioned = self._demand_conditioned_windows(
                windows,
                work_hint=effective_hint,
            )
            result.append(
                ObservedBudgetRate(
                    budget_bytes=budget,
                    estimate=estimate_causal_service_rate(
                        conditioned,
                        cut_monotonic_ns=cut_monotonic_ns,
                        physical_rate_lower=self._rate_lower,
                        physical_rate_upper=self._rate_upper,
                        minimum_samples=self._minimum_samples,
                        maximum_recent_samples=self._maximum_recent_samples,
                    ),
                )
            )
        return tuple(result)

    @staticmethod
    def _point_prediction(
        support: Sequence[ObservedBudgetRate], target: int
    ) -> tuple[float | None, float | None]:
        usable = sorted(
            (
                row
                for row in support
                if row.estimate.expected_rate is not None
                and row.estimate.prediction_uncertainty_rate is not None
            ),
            key=lambda row: row.budget_bytes,
        )
        exact = next((row for row in usable if row.budget_bytes == target), None)
        if exact is not None:
            return (
                float(exact.estimate.expected_rate),
                float(exact.estimate.prediction_uncertainty_rate),
            )
        lower = max(
            (row for row in usable if row.budget_bytes < target),
            key=lambda row: row.budget_bytes,
            default=None,
        )
        upper = min(
            (row for row in usable if row.budget_bytes > target),
            key=lambda row: row.budget_bytes,
            default=None,
        )
        if lower is None or upper is None:
            return None, None
        span = upper.budget_bytes - lower.budget_bytes
        fraction = (target - lower.budget_bytes) / span
        mean = float(lower.estimate.expected_rate) + fraction * (
            float(upper.estimate.expected_rate)
            - float(lower.estimate.expected_rate)
        )
        uncertainty = max(
            float(lower.estimate.prediction_uncertainty_rate),
            float(upper.estimate.prediction_uncertainty_rate),
            abs(
                float(upper.estimate.expected_rate)
                - float(lower.estimate.expected_rate)
            )
            / 2.0,
        )
        return mean, uncertainty

    def quote_targets(
        self,
        target_budget_bytes: Sequence[int],
        *,
        cut_monotonic_ns: int,
    ) -> ComponentQuoteCut:
        observation = self._latest
        if observation is None:
            raise SharedWeightRuntimeModelError("no serving observation is available")
        if cut_monotonic_ns < observation.observed_at_monotonic_ns:
            raise SharedWeightRuntimeModelError("quote cut predates its observation")
        targets = tuple(dict.fromkeys(int(value) for value in target_budget_bytes))
        if not targets:
            raise SharedWeightRuntimeModelError("target set is empty")
        if any(not self._domain.contains(value) for value in targets):
            raise SharedWeightRuntimeModelError("target is outside the CMM domain")
        successor_root_mass = observation.successor_root_mass
        successor_work_mass = (
            successor_root_mass if observation.successor_is_next_call
            else self._successor_work_mass(successor_root_mass)
        )
        successor_root_expected = (
            float(observation.successor_root_expected)
            if observation.successor_root_expected is not None
            else (
                float(successor_root_mass.lower)
                + float(successor_root_mass.upper)
            )
            / 2.0
        )
        successor_root_uncertainty = (
            float(observation.successor_root_uncertainty)
            if observation.successor_root_uncertainty is not None
            else (
                float(successor_root_mass.upper)
                - float(successor_root_mass.lower)
            )
            / 2.0
        )
        successor_work_mean, successor_work_uncertainty = (
            (successor_root_expected, successor_root_uncertainty)
            if observation.successor_is_next_call
            else self._successor_work_distribution(
                root_expected=successor_root_expected,
                root_uncertainty=successor_root_uncertainty,
            )
        )
        current_support = self._rate_support(
            cut_monotonic_ns,
            work_hint=float(observation.outstanding_work),
        )
        successor_support = self._rate_support(
            cut_monotonic_ns,
            work_hint=successor_work_mean,
        )
        physical_epoch = hashlib.sha256(
            json.dumps(
                {
                    "budget": observation.budget_bytes,
                    "arrival": observation.arrival_count,
                    "completion": observation.completion_count,
                    "pending": observation.pending_count,
                    "in_flight": observation.in_flight_count,
                    "batch": observation.batch_count,
                    "last_batch_latency_us": observation.last_batch_latency_us,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        # The Full arm prices the absolute service time of program successors
        # at each target.  An incremental slowdown relative to the current
        # residency is not a valid receding-horizon objective: after a shrink,
        # growing back would otherwise have zero semantic value and the CMM
        # could never use runtime feedback to repair an expensive residency.
        # The current residency remains only the neutral point prior for an
        # unobserved target; it is not the objective baseline.
        reference_target = int(observation.budget_bytes)
        current_target_envelopes = {
            target: interpolate_causal_budget_rate(
                current_support,
                target_budget_bytes=target,
                cut_monotonic_ns=cut_monotonic_ns,
                physical_rate_lower=self._rate_lower,
                physical_rate_upper=self._rate_upper,
            )
            for target in set(targets)
        }
        successor_target_envelopes = {
            target: interpolate_causal_budget_rate(
                successor_support,
                target_budget_bytes=target,
                cut_monotonic_ns=cut_monotonic_ns,
                physical_rate_lower=self._rate_lower,
                physical_rate_upper=self._rate_upper,
            )
            for target in set(targets)
        }
        reference_expected_rate, _ = self._point_prediction(
            successor_support, reference_target
        )
        certificates = {}
        for target in targets:
            envelope = current_target_envelopes[target]
            expected_rate, rate_uncertainty = self._point_prediction(
                current_support, target
            )
            if expected_rate is not None:
                expected_rate = min(
                    float(envelope.rate.upper),
                    max(float(envelope.rate.lower), expected_rate),
                )
                rate_uncertainty = min(
                    self._rate_upper - self._rate_lower,
                    float(rate_uncertainty),
                )
            profile = self._target_profile(observation, target)
            successor_envelope = successor_target_envelopes[target]
            successor_expected_rate, successor_rate_uncertainty = (
                self._point_prediction(successor_support, target)
            )
            if successor_expected_rate is not None:
                successor_expected_rate = min(
                    float(successor_envelope.rate.upper),
                    max(
                        float(successor_envelope.rate.lower),
                        successor_expected_rate,
                    ),
                )
                successor_rate_uncertainty = min(
                    self._rate_upper - self._rate_lower,
                    float(successor_rate_uncertainty),
                )
            # This is the component-private service time of one future local
            # work unit at the target, not a component type or native state.
            # Keeping the term absolute makes candidate costs comparable
            # across successive controller cuts and permits PL-guided restore.
            service_delay = PrivateInterval(
                1.0 / float(successor_envelope.rate.upper),
                1.0 / float(successor_envelope.rate.lower),
            )
            readiness_debt = PrivateInterval(
                float(successor_root_mass.lower)
                * float(profile.readiness_delay_seconds.lower),
                float(successor_root_mass.upper)
                * float(profile.readiness_delay_seconds.upper),
            )
            service_gap_debt = PrivateInterval(
                float(successor_work_mass.lower) * float(service_delay.lower),
                float(successor_work_mass.upper) * float(service_delay.upper),
            )
            semantic_safety = PrivateInterval(
                readiness_debt.lower + service_gap_debt.lower,
                readiness_debt.upper + service_gap_debt.upper,
            )
            expected_semantic = semantic_uncertainty = None
            expected_readiness = profile.expected_readiness_delay_seconds
            readiness_uncertainty = profile.readiness_uncertainty_seconds
            # An exact component-local readiness interval is already a point
            # statement and needs no separately configured prior.  Non-exact
            # intervals remain safety envelopes unless the CMM explicitly
            # supplies an expectation and prediction uncertainty.
            if (
                expected_readiness is None
                and profile.readiness_delay_seconds.lower
                == profile.readiness_delay_seconds.upper
            ):
                expected_readiness = float(
                    profile.readiness_delay_seconds.lower
                )
                readiness_uncertainty = 0.0
            if expected_readiness is not None:
                root_mean = successor_root_expected
                work_mean = successor_work_mean
                if successor_expected_rate is not None:
                    expected_service_delay = 1.0 / float(
                        successor_expected_rate
                    )
                    # Propagate the component-local one-step rate prediction
                    # scales into seconds.  The empirical-Bernstein interval
                    # remains the hard safety envelope; using its physical
                    # extrema as a probabilistic error bar would make every
                    # finite-sample action permanently undecidable.
                    target_seconds_scale = (
                        float(successor_rate_uncertainty or 0.0)
                        / max(float(successor_expected_rate) ** 2, 1e-12)
                    )
                    service_delay_uncertainty = target_seconds_scale
                else:
                    # No target sample means "same service time as the current
                    # residency", not "free".  This neutral causal prior is
                    # clamped to the target's hard envelope; its uncertainty
                    # retains the full distance to either physical endpoint so
                    # only a bounded online identification move is justified.
                    neutral_seconds = (
                        0.0
                        if reference_expected_rate is None
                        else 1.0 / float(reference_expected_rate)
                    )
                    expected_service_delay = min(
                        float(service_delay.upper),
                        max(float(service_delay.lower), neutral_seconds),
                    )
                    service_delay_uncertainty = max(
                        expected_service_delay - float(service_delay.lower),
                        float(service_delay.upper) - expected_service_delay,
                    )
                expected_semantic = (
                    root_mean * float(expected_readiness)
                    + work_mean * expected_service_delay
                )
                expected_semantic = min(
                    semantic_safety.upper,
                    max(semantic_safety.lower, expected_semantic),
                )
                # Prediction uncertainty and the hard safety envelope are
                # deliberately separate: only the former gates expected-cost
                # actions, while the latter remains available for auditing and
                # feasibility checks.
                # Random-sum variance decomposition.  Conditional on the
                # private future-call count, one-call readiness/service
                # variation accumulates as sqrt(N), while uncertainty in N
                # scales with the point delay itself:
                #   Var(sum_{i=1}^N D_i)
                #     = E[N] Var(D) + Var(N) E[D]^2.
                # The previous linear N*sigma rule implicitly assumed every
                # concurrent root had perfectly correlated noise and delayed
                # otherwise profitable actions until most roots had exited.
                # Count half-widths remain conservative confidence radii; the
                # hard semantic interval above is unchanged.
                semantic_uncertainty = min(
                    semantic_safety.upper,
                    math.hypot(
                        math.sqrt(max(0.0, root_mean))
                        * float(readiness_uncertainty or 0.0),
                        successor_root_uncertainty
                        * float(expected_readiness),
                        math.sqrt(max(0.0, work_mean))
                        * service_delay_uncertainty,
                        successor_work_uncertainty
                        * expected_service_delay,
                    ),
                )
            estimate = SharedWeightTargetEstimate(
                component_instance_id=self._component,
                source_budget_bytes=observation.budget_bytes,
                target_budget_bytes=target,
                current_service_work=PrivateInterval(
                    float(observation.outstanding_work),
                    float(observation.outstanding_work),
                ),
                target_service_rate=envelope.rate,
                expected_target_service_rate=expected_rate,
                target_service_rate_uncertainty=rate_uncertainty,
                service_horizon_seconds=self._horizon,
                successor_root_mass=successor_root_mass,
                successor_service_work=successor_work_mass,
                successor_readiness_delay_seconds=(
                    profile.readiness_delay_seconds
                ),
                successor_service_gap_seconds=service_delay,
                transition_seconds=profile.transition_seconds,
                feasibility=profile.feasibility,
                minimum_service_budget_bytes=profile.minimum_service_budget_bytes,
                exact_effect_set=profile.exact_effect_set,
                confidence=float(envelope.confidence),
                semantic_epoch=observation.semantic_epoch,
                physical_epoch=physical_epoch,
                cut_monotonic_ns=cut_monotonic_ns,
                latest_observation_finished_monotonic_ns=(
                    observation.observed_at_monotonic_ns
                ),
                shared_execution_stall_fraction=(
                    profile.shared_execution_stall_fraction
                ),
                semantic_recovery_expected_seconds=expected_semantic,
                semantic_recovery_uncertainty_seconds=semantic_uncertainty,
            )
            certificates[target] = lower_shared_weight_target(
                estimate,
                active_call_count=observation.active_call_count,
                active_root_count=observation.active_root_count,
            )
        return ComponentQuoteCut(
            component_instance_id=self._component,
            budget_domain=self._domain,
            source_budget_bytes=observation.budget_bytes,
            semantic_epoch=observation.semantic_epoch,
            physical_epoch=physical_epoch,
            cut_monotonic_ns=cut_monotonic_ns,
            certificates=certificates,
        )
