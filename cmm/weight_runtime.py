"""Runtime composition for component-private shared-weight quote providers.

The class in this module is intentionally transport- and component-neutral.
An integration supplies a MOCI connector plus two aggregate readers.  Dense
whole weights and sparse partitioned weights differ only in the byte domain
published by their CMM and in causally learned profile observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ams.call_demand import read_component_demand_summary_or_empty
from cmm.provider import ComponentQuoteCut
from cmm.quote import PrivateInterval
from cmm.weight_adapter import SharedWeightCMMAdapter
from cmm.weight_profile import (
    BudgetTransitionObservation,
    CausalSharedWeightTargetProfiler,
)
from cmm.service_rate import CompletedWorkWindow
from cmm.weight_profile_store import write_service_profile
from cmm.weight_provider import SharedWeightRuntimeModel, SharedWeightServingObservation
from gmm.connectors.base import ComponentConnector
from gmm.types import BudgetDomain


@dataclass(frozen=True)
class SharedWeightRuntimeConfig:
    """CMM-owned bounds used before enough causal observations exist.

    These values are deployment/profile inputs, not GMM policy knobs.  They
    are expressed in generic rates, seconds, and bytes and contain no model,
    index, page, cluster, or cache identity.
    """

    physical_rate_lower: float
    physical_rate_upper: float
    service_horizon_seconds: float
    cold_setup_upper_seconds: float
    cold_unit_upper_seconds: float
    # ``None`` binds the service floor to the CMM-published domain minimum.
    # An explicit larger value is reserved for a component that can converge
    # below the smallest budget at which it can actually serve work.
    minimum_service_budget_bytes: int | None = None
    readiness_delay_lower_seconds: float = 0.0
    readiness_delay_upper_seconds: float = 0.0
    minimum_rate_samples: int = 4
    maximum_recent_samples: int = 32
    minimum_transition_observations: int = 2
    maximum_recent_transitions: int = 32
    shared_execution_stall_fraction: float = 0.0
    expected_readiness_delay_seconds: float | None = None
    readiness_uncertainty_seconds: float | None = None
    route_prior_alpha: float = 1.0
    route_prior_beta: float = 1.0


class SharedWeightCMMRuntime:
    """Own the causal profile and common provider API for one weight CMM."""

    def __init__(
        self,
        *,
        connector: ComponentConnector,
        weight_demand_reader: Callable[[], Mapping[str, Any]],
        program_demand_reader: Callable[[], Mapping[str, Any]],
        config: SharedWeightRuntimeConfig,
        profile_state_directory: str | Path | None = None,
    ) -> None:
        domain = connector.get_budget_domain()
        minimum_service_budget = (
            int(domain.minimum_bytes)
            if config.minimum_service_budget_bytes is None
            else int(config.minimum_service_budget_bytes)
        )
        self._profiler = CausalSharedWeightTargetProfiler(
            budget_domain=domain,
            cold_setup_upper_seconds=config.cold_setup_upper_seconds,
            cold_unit_upper_seconds=config.cold_unit_upper_seconds,
            minimum_service_budget_bytes=minimum_service_budget,
            readiness_delay_seconds=PrivateInterval(
                config.readiness_delay_lower_seconds,
                config.readiness_delay_upper_seconds,
            ),
            shared_execution_stall_fraction=PrivateInterval(
                config.shared_execution_stall_fraction,
                config.shared_execution_stall_fraction,
            ),
            expected_readiness_delay_seconds=(
                config.expected_readiness_delay_seconds
            ),
            readiness_uncertainty_seconds=(
                config.readiness_uncertainty_seconds
            ),
            minimum_transition_observations=config.minimum_transition_observations,
            maximum_recent_observations=config.maximum_recent_transitions,
        )
        self._model = SharedWeightRuntimeModel(
            component_instance_id=connector.component_name,
            budget_domain=domain,
            target_profile=self._profiler,
            physical_rate_lower=config.physical_rate_lower,
            physical_rate_upper=config.physical_rate_upper,
            service_horizon_seconds=config.service_horizon_seconds,
            minimum_rate_samples=config.minimum_rate_samples,
            maximum_recent_samples=config.maximum_recent_samples,
        )
        self._adapter = SharedWeightCMMAdapter(
            connector=connector,
            runtime_model=self._model,
            weight_demand_reader=weight_demand_reader,
            program_demand_reader=program_demand_reader,
            route_prior_alpha=config.route_prior_alpha,
            route_prior_beta=config.route_prior_beta,
        )
        self._profile_state_directory = (
            None
            if profile_state_directory is None
            else Path(profile_state_directory)
        )
        self._persisted_service_window_count = 0

    @classmethod
    def with_program_journal(
        cls,
        *,
        connector: ComponentConnector,
        weight_demand_reader: Callable[[], Mapping[str, Any]],
        program_demand_path: str | Path,
        config: SharedWeightRuntimeConfig,
        profile_state_directory: str | Path | None = None,
    ) -> "SharedWeightCMMRuntime":
        component = connector.component_name
        path = Path(program_demand_path)
        return cls(
            connector=connector,
            weight_demand_reader=weight_demand_reader,
            program_demand_reader=lambda: read_component_demand_summary_or_empty(
                path, component
            ),
            config=config,
            profile_state_directory=profile_state_directory,
        )

    @property
    def component_instance_id(self) -> str:
        return self._adapter.component_instance_id

    def get_budget_domain(self) -> BudgetDomain:
        return self._adapter.get_budget_domain()

    def get_minimum_service_budget_bytes(self) -> int:
        """Return the CMM-local byte floor without exposing weight semantics."""

        return self._profiler.minimum_service_budget_bytes

    def sample(
        self, *, observed_at_monotonic_ns: int | None = None
    ) -> SharedWeightServingObservation:
        observation = self._adapter.sample(
            observed_at_monotonic_ns=observed_at_monotonic_ns
        )
        window_count = sum(
            len(rows) for rows in self._model.service_windows.values()
        )
        if (
            self._profile_state_directory is not None
            and window_count != self._persisted_service_window_count
        ):
            write_service_profile(
                self._profile_state_directory,
                component_instance_id=self.component_instance_id,
                budget_domain=self.get_budget_domain(),
                observations=self._model.service_windows,
            )
            self._persisted_service_window_count = window_count
        return observation

    def restore_service_windows(
        self, observations: Mapping[int, Sequence[CompletedWorkWindow]]
    ) -> None:
        self._model.restore_service_windows(observations)
        self._persisted_service_window_count = sum(
            len(rows) for rows in self._model.service_windows.values()
        )

    @property
    def service_windows(self) -> Mapping[int, tuple[CompletedWorkWindow, ...]]:
        return self._model.service_windows

    def observe_transition(self, observation: BudgetTransitionObservation) -> None:
        self._profiler.observe_transition(observation)

    def restore_transition_observations(
        self, observations: Sequence[BudgetTransitionObservation]
    ) -> None:
        """Restore an ordered, deployment-bound CMM-local profile."""

        for observation in observations:
            self._profiler.observe_transition(observation)

    @property
    def transition_observations(self) -> tuple[BudgetTransitionObservation, ...]:
        return self._profiler.transition_observations

    def quote_targets(
        self,
        target_budget_bytes: Sequence[int],
        *,
        cut_monotonic_ns: int,
    ) -> ComponentQuoteCut:
        return self._adapter.quote_targets(
            target_budget_bytes, cut_monotonic_ns=cut_monotonic_ns
        )
