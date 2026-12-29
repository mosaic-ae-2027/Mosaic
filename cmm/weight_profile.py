"""Causal target profiles for dense or sparse shared-weight CMMs.

The profile is intentionally defined over a byte domain.  A whole-model CMM
publishes two discrete points; a partitioned index publishes a quantized
interval.  Both learn the same component-private transition envelope and
return only seconds and an opaque service floor to the global allocator.
"""

from __future__ import annotations

import math

from cmm.quote import PrivateInterval
from cmm.transition_profile import (
    BudgetTransitionObservation,
    CausalBudgetTransitionProfiler,
    CausalBudgetTransitionProfilerError,
)
from cmm.weight_provider import (
    SharedWeightServingObservation,
    SharedWeightTargetProfile,
)
from gmm.online.contracts import FEASIBLE, INFEASIBLE
from gmm.types import BudgetDomain


class SharedWeightTargetProfilerError(ValueError):
    pass


class CausalSharedWeightTargetProfiler:
    """Runtime-corrected transition profile over a CMM-published byte lattice.

    Direction and movement units remain private.  Before enough observations
    exist, the profile uses a deployment safety envelope.  Afterwards it uses
    a conservative upper prediction (largest observation or mean + three
    sample standard deviations) in seconds per local budget unit.

    ``minimum_service_budget_bytes`` is an opaque byte floor.  Its default is
    supplied by the runtime from the component's live ``BudgetDomain``.  A
    component may raise it above the domain minimum when it can converge at a
    smaller budget but cannot serve work there.
    """

    def __init__(
        self,
        *,
        budget_domain: BudgetDomain,
        cold_setup_upper_seconds: float,
        cold_unit_upper_seconds: float,
        minimum_service_budget_bytes: int = 0,
        readiness_delay_seconds: PrivateInterval = PrivateInterval(0.0, 0.0),
        shared_execution_stall_fraction: PrivateInterval = PrivateInterval(0.0, 0.0),
        expected_readiness_delay_seconds: float | None = None,
        readiness_uncertainty_seconds: float | None = None,
        minimum_transition_observations: int = 2,
        maximum_recent_observations: int = 32,
    ) -> None:
        floor = int(minimum_service_budget_bytes)
        if floor < 0 or not budget_domain.contains(floor):
            raise SharedWeightTargetProfilerError(
                "minimum service budget is outside the published domain"
            )
        self._domain = budget_domain
        self._floor = floor
        # This is the readiness penalty at the least-resident feasible point.
        # The maximum useful budget is the zero-debt reference.  Interpolation
        # is local to the CMM and is expressed only as an opaque seconds curve.
        self._readiness_at_minimum = readiness_delay_seconds
        if shared_execution_stall_fraction.upper > 1.0:
            raise SharedWeightTargetProfilerError(
                "shared execution stall fraction must lie in [0, 1]"
            )
        self._shared_execution_stall_fraction = (
            shared_execution_stall_fraction
        )
        if (expected_readiness_delay_seconds is None) != (
            readiness_uncertainty_seconds is None
        ):
            raise SharedWeightTargetProfilerError(
                "readiness expectation and uncertainty must be paired"
            )
        if expected_readiness_delay_seconds is not None:
            expected = float(expected_readiness_delay_seconds)
            uncertainty = float(readiness_uncertainty_seconds)
            if (
                not math.isfinite(expected)
                or not math.isfinite(uncertainty)
                or expected < 0.0
                or uncertainty < 0.0
                or not readiness_delay_seconds.lower <= expected <= readiness_delay_seconds.upper
            ):
                raise SharedWeightTargetProfilerError(
                    "readiness point profile is outside its safety envelope"
                )
        self._expected_readiness_at_minimum = expected_readiness_delay_seconds
        self._readiness_uncertainty_at_minimum = readiness_uncertainty_seconds
        try:
            self._transitions = CausalBudgetTransitionProfiler(
                budget_domain=budget_domain,
                cold_setup_upper_seconds=cold_setup_upper_seconds,
                cold_unit_upper_seconds=cold_unit_upper_seconds,
                minimum_observations=minimum_transition_observations,
                maximum_recent_observations=maximum_recent_observations,
            )
        except CausalBudgetTransitionProfilerError as exc:
            raise SharedWeightTargetProfilerError(str(exc)) from exc

    @property
    def minimum_service_budget_bytes(self) -> int:
        """Opaque service floor exported by this local weight CMM."""

        return int(self._floor)

    def observe_transition(self, observation: BudgetTransitionObservation) -> None:
        try:
            self._transitions.observe(observation)
        except CausalBudgetTransitionProfilerError as exc:
            raise SharedWeightTargetProfilerError(str(exc)) from exc

    @property
    def transition_observations(self) -> tuple[BudgetTransitionObservation, ...]:
        """Return the bounded causal support owned by this CMM profile."""

        return self._transitions.observations

    def transition_interval(self, source: int, target: int) -> PrivateInterval:
        """Return the causal one-sided switching envelope for a byte move.

        Before the configured support count is reached, the deployment
        envelope remains a floor.  This prevents one unusually cheap
        transition from making a later loaded transition look free.  A first
        expensive terminal can nevertheless raise an optimistic cold
        envelope immediately; once enough terminals exist, their conservative
        empirical upper replaces the cold prior in either direction.
        """

        try:
            return self._transitions.interval(source, target)
        except CausalBudgetTransitionProfilerError as exc:
            raise SharedWeightTargetProfilerError(str(exc)) from exc

    def _readiness_interval(self, target: int) -> PrivateInterval:
        lower = int(self._domain.minimum_bytes)
        upper = int(self._domain.maximum_bytes)
        if target == upper or upper == lower:
            return PrivateInterval(0.0, 0.0)
        missing_fraction = (upper - target) / (upper - lower)
        return PrivateInterval(
            float(self._readiness_at_minimum.lower) * missing_fraction,
            float(self._readiness_at_minimum.upper) * missing_fraction,
        )

    def __call__(
        self,
        observation: SharedWeightServingObservation,
        target_budget_bytes: int,
    ) -> SharedWeightTargetProfile:
        target = int(target_budget_bytes)
        transition = self.transition_interval(observation.budget_bytes, target)
        feasible = target >= self._floor
        return SharedWeightTargetProfile(
            readiness_delay_seconds=self._readiness_interval(target),
            transition_seconds=transition,
            minimum_service_budget_bytes=self._floor,
            feasibility=FEASIBLE if feasible else INFEASIBLE,
            exact_effect_set=True,
            shared_execution_stall_fraction=(
                self._shared_execution_stall_fraction
            ),
            expected_readiness_delay_seconds=(
                None
                if self._expected_readiness_at_minimum is None
                else float(self._expected_readiness_at_minimum)
                * (
                    0.0
                    if int(self._domain.maximum_bytes) == int(self._domain.minimum_bytes)
                    else (
                        int(self._domain.maximum_bytes) - target
                    )
                    / (
                        int(self._domain.maximum_bytes)
                        - int(self._domain.minimum_bytes)
                    )
                )
            ),
            readiness_uncertainty_seconds=(
                None
                if self._readiness_uncertainty_at_minimum is None
                else float(self._readiness_uncertainty_at_minimum)
                * (
                    0.0
                    if int(self._domain.maximum_bytes) == int(self._domain.minimum_bytes)
                    else (
                        int(self._domain.maximum_bytes) - target
                    )
                    / (
                        int(self._domain.maximum_bytes)
                        - int(self._domain.minimum_bytes)
                    )
                )
            ),
        )
