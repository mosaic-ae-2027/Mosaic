"""Live KVCached quote provider for the component-opaque GMM path.

This adapter owns all execution-state interpretation.  It converts a
scheduler-safe KVCached state stamp and generic serving counters into the same
byte/seconds quote contract used by shared-weight CMMs.  The global candidate
compiler and allocator never receive tokens, pages, requests, or cache state.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ams import SemanticResidencyIntent
from cmm.provider import ClosedTargetQuoteCertificate, ComponentQuoteCut
from cmm.quote import PrivateInterval, PrivateTargetBudgetPreview
from cmm.service_rate import CompletedWorkWindow, estimate_causal_service_rate
from cmm.transition_profile import (
    BudgetTransitionObservation,
    CausalBudgetTransitionProfiler,
)
from cmm.weight_profile_store import (
    load_service_profile,
    load_transition_profile,
    write_service_profile,
    write_transition_profile,
)
from gmm.online.contracts import FEASIBLE, INFEASIBLE
from gmm.types import BudgetDomain, ServingInfo
from kvcached.cmm_adapter.service_quote import (
    lower_kvcached_expected_service_cost,
)
from kvcached.cmm_adapter.retention import (
    CMMSemanticRetentionLoweringError,
    estimate_latent_semantic_recovery_debt,
    lower_live_cmm_semantic_retention_plan,
)
from kvcached.integration.sglang.ame_cmm_state_stamp import (
    commit_cmm_state_request,
    wait_cmm_state_terminal,
)


class KVCachedExecutionProviderError(RuntimeError):
    pass


@dataclass(frozen=True)
class KVCachedExecutionRuntimeConfig:
    physical_rate_lower: float
    physical_rate_upper: float
    service_horizon_seconds: float
    transition_upper_seconds: float
    minimum_rate_samples: int = 4
    maximum_recent_samples: int = 32
    minimum_transition_observations: int = 2
    maximum_recent_transitions: int = 32
    capture_timeout_seconds: float = 30.0


@dataclass(frozen=True)
class KVCachedExecutionObservation:
    budget_bytes: int
    serving: ServingInfo
    semantic_epoch: int
    observed_at_monotonic_ns: int
    minimum_service_budget_bytes: int = 0


@dataclass(frozen=True)
class KVCachedExecutionSemanticContext:
    """CMM-private lifecycle input compiled from one AMS cut.

    Scope identities, token geometry, and recovery priors terminate at this
    adapter.  Only the resulting seconds quote crosses the provider boundary.
    ``serialized_successor_work`` and its optional reservation extent describe
    already-materialized work after the current frontier; they are not a
    prediction of an unobserved trace suffix.
    """

    semantic_epoch: int
    bindings: Sequence[Mapping[str, Any]] = ()
    intents: Sequence[SemanticResidencyIntent] = ()
    recovery_priors: Mapping[tuple[str, str, str], Any] = field(
        default_factory=dict
    )
    submitted_generation_bound_tokens: int = 0
    serialized_successor_work: PrivateInterval = PrivateInterval(0.0, 0.0)
    post_stage_successor_reservation_tokens: PrivateInterval | None = None

    def __post_init__(self) -> None:
        if self.semantic_epoch < 0:
            raise KVCachedExecutionProviderError(
                "execution semantic epoch must be nonnegative"
            )
        if self.submitted_generation_bound_tokens < 0:
            raise KVCachedExecutionProviderError(
                "execution generation bound must be nonnegative"
            )


StateStampReader = Callable[[Sequence[int]], Mapping[str, Any]]
SemanticEpochReader = Callable[[], int]
SemanticContextReader = Callable[[], KVCachedExecutionSemanticContext]


def _default_state_reader(
    ipc_name: str,
    component_instance_id: str,
    timeout_seconds: float,
) -> StateStampReader:
    def read(_targets: Sequence[int]) -> Mapping[str, Any]:
        # Policy cuts are advisory and deliberately omit target-specific radix
        # shrink scans.  The selected donor is revalidated by
        # KVCachedRuntimeAdapter immediately before an action.
        capture_id = f"execution-provider:{time.monotonic_ns()}"
        commit_cmm_state_request(
            ipc_name,
            capture_id=capture_id,
            component_instance_id=component_instance_id,
        )
        terminal = wait_cmm_state_terminal(
            ipc_name,
            capture_id=capture_id,
            component_instance_id=component_instance_id,
            timeout_s=float(timeout_seconds),
            poll_interval_s=0.001,
        )
        stamp = terminal.get("state_stamp")
        if terminal.get("status") != "OBSERVED" or not isinstance(stamp, Mapping):
            raise KVCachedExecutionProviderError(
                "scheduler-safe execution-state capture did not converge"
            )
        return stamp

    return read


class KVCachedExecutionCMMRuntime:
    """Publish execution-state quotes through ``ComponentQuoteProvider``.

    The implementation fits only causal completion windows observed at the
    current byte budget.  Target sensitivity is derived privately from the
    live CMM reservation envelope, so no offline model-specific
    KV-capacity/throughput curve is required.
    """

    def __init__(
        self,
        *,
        connector: Any,
        ipc_name: str,
        config: KVCachedExecutionRuntimeConfig,
        semantic_epoch_reader: SemanticEpochReader | None = None,
        semantic_context_reader: SemanticContextReader | None = None,
        state_stamp_reader: StateStampReader | None = None,
        profile_state_directory: str | Path | None = None,
    ) -> None:
        component = str(connector.component_name or "").strip()
        if not component or not str(ipc_name).strip():
            raise KVCachedExecutionProviderError(
                "component identity and IPC name must be nonempty"
            )
        if not (
            0.0 < float(config.physical_rate_lower)
            <= float(config.physical_rate_upper)
        ):
            raise KVCachedExecutionProviderError("physical rate bounds are invalid")
        if min(
            float(config.service_horizon_seconds),
            float(config.capture_timeout_seconds),
        ) <= 0.0 or float(config.transition_upper_seconds) < 0.0:
            raise KVCachedExecutionProviderError("runtime bounds are invalid")
        self._connector = connector
        self._component = component
        self._ipc_name = str(ipc_name)
        self._config = config
        self._semantic_epoch = semantic_epoch_reader or (lambda: 0)
        self._read_semantic_context = semantic_context_reader
        self._read_state = state_stamp_reader or _default_state_reader(
            self._ipc_name,
            self._component,
            config.capture_timeout_seconds,
        )
        self._latest: KVCachedExecutionObservation | None = None
        self._latest_state_stamp: Mapping[str, Any] | None = None
        self._latest_semantic_context: KVCachedExecutionSemanticContext | None = None
        self._windows_by_budget: dict[int, list[CompletedWorkWindow]] = {}
        domain = connector.get_budget_domain()
        self._transitions = CausalBudgetTransitionProfiler(
            budget_domain=domain,
            # The historical execution-CMM bound is an action-level setup
            # envelope.  Runtime terminals subsequently learn its scaling on
            # the component's own published byte lattice.
            cold_setup_upper_seconds=float(config.transition_upper_seconds),
            cold_unit_upper_seconds=0.0,
            minimum_observations=int(config.minimum_transition_observations),
            maximum_recent_observations=int(config.maximum_recent_transitions),
        )
        self._profile_state_directory = (
            None
            if profile_state_directory is None
            else Path(profile_state_directory)
        )
        self._persisted_service_window_count = 0
        if self._profile_state_directory is not None:
            restored = load_service_profile(
                self._profile_state_directory,
                component_instance_id=self._component,
                budget_domain=domain,
            )
            self._windows_by_budget = {
                int(budget): list(windows)
                for budget, windows in restored.items()
            }
            self._persisted_service_window_count = sum(
                len(windows) for windows in self._windows_by_budget.values()
            )
            for observation in load_transition_profile(
                self._profile_state_directory,
                component_instance_id=self._component,
                budget_domain=domain,
            ):
                self._transitions.observe(observation)

    @property
    def component_instance_id(self) -> str:
        return self._component

    def get_budget_domain(self) -> BudgetDomain:
        return self._connector.get_budget_domain()

    def get_minimum_service_budget_bytes(self) -> int:
        """Return the latest opaque byte floor for candidate refinement."""

        observation = self._latest
        return (
            0
            if observation is None
            else int(observation.minimum_service_budget_bytes)
        )

    @property
    def latest_state_stamp(self) -> Mapping[str, Any] | None:
        """Return the last CMM-private safe-point cut to its local compiler.

        This accessor is intentionally not part of ``ComponentQuoteProvider``:
        native state terminates in the KVCached adapter and is never passed to
        the component-opaque GMM allocator.
        """

        return self._latest_state_stamp

    @property
    def current_budget_bytes(self) -> int | None:
        """Return the budget paired with ``latest_state_stamp``."""

        return None if self._latest is None else int(self._latest.budget_bytes)

    def sample(
        self, *, observed_at_monotonic_ns: int | None = None
    ) -> KVCachedExecutionObservation:
        serving = self._connector.get_serving_info()
        if not serving.is_active:
            raise KVCachedExecutionProviderError(
                "execution CMM serving counters are not active"
            )
        observed = int(
            observed_at_monotonic_ns
            if observed_at_monotonic_ns is not None
            else time.monotonic_ns()
        )
        current_budget = int(self._connector.get_current_budget())
        stamp = self._read_state(())
        physical = stamp.get("physical_state")
        if not isinstance(physical, Mapping):
            raise KVCachedExecutionProviderError("execution physical state is absent")
        if str(physical.get("component_instance_id") or "") != self._component:
            raise KVCachedExecutionProviderError("execution state identity mismatch")
        budget = physical.get("budget") or {}
        if int(budget.get("actual_bytes", -1)) != current_budget:
            raise KVCachedExecutionProviderError(
                "execution serving and physical budgets differ"
            )
        semantic_context = (
            None
            if self._read_semantic_context is None
            else self._read_semantic_context()
        )
        progress = physical.get("service_progress") or {}
        previous = self._latest
        advertised_floor = max(
            0, int(progress.get("minimum_service_budget_bytes") or 0)
        )
        previous_floor = (
            0
            if previous is None
            else int(previous.minimum_service_budget_bytes)
        )
        if str(progress.get("status") or "") == "PROGRESS_BLOCKED":
            # A byte point that was observed unable to serve extant work is a
            # causal capability lower bound.  Retain it after a recovery move
            # restores progress; otherwise the next public cut immediately
            # forgets the observation and may select the same known-bad point.
            service_floor = max(advertised_floor, previous_floor)
        elif serving.in_flight_count > 0 or (
            semantic_context is not None
            and float(semantic_context.serialized_successor_work.upper) > 0.0
        ):
            service_floor = previous_floor
        else:
            # Local drain is a renewal boundary only after AMS also certifies
            # that no materialized root can reach this component again.  An
            # agent commonly leaves one engine idle between calls; clearing a
            # learned floor in that gap would forget a known-infeasible byte
            # point while the same global work cohort remains live.
            service_floor = 0
        semantic_epoch = (
            int(self._semantic_epoch())
            if semantic_context is None
            else int(semantic_context.semantic_epoch)
        )
        current = KVCachedExecutionObservation(
            budget_bytes=current_budget,
            serving=serving,
            semantic_epoch=semantic_epoch,
            observed_at_monotonic_ns=observed,
            minimum_service_budget_bytes=service_floor,
        )
        if (
            previous is not None
            and previous.budget_bytes == current.budget_bytes
            and current.serving.last_update_ts_us
            > previous.serving.last_update_ts_us
        ):
            completed = (
                int(current.serving.completion_count)
                - int(previous.serving.completion_count)
            )
            if completed < 0:
                raise KVCachedExecutionProviderError(
                    "execution completion counter regressed"
                )
            previous_work = self._outstanding_work(previous.serving).upper
            current_work = self._outstanding_work(current.serving).upper
            # Idle time is not a capacity observation.  Retain a zero-work
            # sample only when a backlog existed, where it is genuine stall
            # evidence rather than scheduler quiescence.
            if completed > 0 or previous_work > 0.0 or current_work > 0.0:
                windows = self._windows_by_budget.setdefault(current.budget_bytes, [])
                windows.append(
                    CompletedWorkWindow(
                        started_at_monotonic_ns=(
                            int(previous.serving.last_update_ts_us) * 1_000
                        ),
                        finished_at_monotonic_ns=(
                            int(current.serving.last_update_ts_us) * 1_000
                        ),
                        completed_work_units=float(completed),
                    )
                )
                del windows[: -int(self._config.maximum_recent_samples)]
        self._latest = current
        self._latest_state_stamp = stamp
        self._latest_semantic_context = semantic_context
        window_count = sum(
            len(windows) for windows in self._windows_by_budget.values()
        )
        if (
            self._profile_state_directory is not None
            and window_count != self._persisted_service_window_count
        ):
            write_service_profile(
                self._profile_state_directory,
                component_instance_id=self._component,
                budget_domain=self.get_budget_domain(),
                observations=self._windows_by_budget,
            )
            self._persisted_service_window_count = window_count
        return current

    def transition_progress_probe(self) -> Mapping[str, float | int | None]:
        """Capture private progress used to learn resize interference."""

        serving = self._connector.get_serving_info()
        budget = int(self._connector.get_current_budget())
        estimate = estimate_causal_service_rate(
            tuple(self._windows_by_budget.get(budget, ())),
            cut_monotonic_ns=time.monotonic_ns(),
            physical_rate_lower=float(self._config.physical_rate_lower),
            physical_rate_upper=float(self._config.physical_rate_upper),
            minimum_samples=int(self._config.minimum_rate_samples),
            maximum_recent_samples=int(self._config.maximum_recent_samples),
        )
        return {
            "completion_count": int(serving.completion_count),
            "outstanding_work": int(self._outstanding_work(serving).upper),
            "expected_rate": estimate.expected_rate,
        }

    def observe_transition(self, observation: BudgetTransitionObservation) -> None:
        """Update the CMM-private transition envelope from a strong terminal."""

        self._transitions.observe(observation)
        if self._profile_state_directory is not None:
            write_transition_profile(
                self._profile_state_directory,
                component_instance_id=self._component,
                budget_domain=self.get_budget_domain(),
                observations=self._transitions.observations,
            )

    @property
    def transition_observations(self) -> tuple[BudgetTransitionObservation, ...]:
        return self._transitions.observations

    @staticmethod
    def _outstanding_work(serving: ServingInfo) -> PrivateInterval:
        counter_backlog = max(
            0,
            int(serving.arrival_count) - int(serving.completion_count),
        )
        pending = max(0, int(serving.pending_count))
        in_flight = max(0, int(serving.in_flight_count))
        work = max(counter_backlog, pending, in_flight)
        return PrivateInterval(float(work), float(work))

    @staticmethod
    def _progress_preservation_debt(
        stamp: Mapping[str, Any],
        *,
        target_budget_bytes: int,
        service_rate: PrivateInterval,
        service_horizon_seconds: float,
    ) -> PrivateInterval:
        """Estimate CMM-private work returned to the local scheduler.

        A target below the component's mandatory live-state footprint may be
        reached by preserving progress and returning some in-flight work to
        the component scheduler.  The global allocator must pay for that
        disruption, but it must not learn the native mechanism or victim set.
        We therefore lower the unavoidable shortage to a root-seconds
        interval here, behind the component quote boundary.

        The lower endpoint charges one returned root.  The upper endpoint
        charges a proportional, rounded-up share of the current in-flight
        roots and is capped by the normal service horizon.  Causal service
        observations continuously refine the conversion from roots to
        seconds without introducing a model-specific offline curve.
        """

        physical = stamp.get("physical_state")
        if not isinstance(physical, Mapping):
            return PrivateInterval(0.0, 0.0)
        geometry = physical.get("geometry") or {}
        memory = physical.get("memory") or {}
        page_group_bytes = max(
            1, int(geometry.get("page_group_bytes", 0) or 0)
        )
        tokens_per_group = max(
            1, int(geometry.get("tokens_per_page_group", 0) or 0)
        )
        target_groups = max(0, int(target_budget_bytes)) // page_group_bytes
        target_tokens = target_groups * tokens_per_group
        mandatory_tokens = max(
            0,
            int(
                memory.get(
                    "mandatory_service_locked_token_blocks",
                    memory.get("locked_token_blocks", 0),
                )
                or 0
            ),
        )
        shortage = max(0, mandatory_tokens - target_tokens)
        running = tuple(
            row
            for row in (physical.get("running_requests") or ())
            if isinstance(row, Mapping)
        )
        if shortage <= 0 or not running or mandatory_tokens <= 0:
            return PrivateInterval(0.0, 0.0)

        root_count = len(running)
        upper_roots = min(
            root_count,
            max(
                1,
                (root_count * shortage + mandatory_tokens - 1)
                // mandatory_tokens,
            ),
        )
        horizon = max(0.0, float(service_horizon_seconds))
        lower_seconds = min(horizon, 1.0 / float(service_rate.upper))
        upper_seconds = min(
            horizon,
            float(upper_roots) / float(service_rate.lower),
        )
        return PrivateInterval(lower_seconds, max(lower_seconds, upper_seconds))

    def quote_targets(
        self,
        target_budget_bytes: Sequence[int],
        *,
        cut_monotonic_ns: int,
    ) -> ComponentQuoteCut:
        observation = self._latest
        if observation is None:
            raise KVCachedExecutionProviderError("no execution observation is available")
        if int(cut_monotonic_ns) < observation.observed_at_monotonic_ns:
            raise KVCachedExecutionProviderError("quote cut predates its observation")
        targets = tuple(sorted({int(value) for value in target_budget_bytes}))
        domain = self.get_budget_domain()
        if not targets or any(not domain.contains(target) for target in targets):
            raise KVCachedExecutionProviderError(
                "execution target is outside the CMM byte domain"
            )
        stamp = self._latest_state_stamp
        if not isinstance(stamp, Mapping):
            raise KVCachedExecutionProviderError(
                "no scheduler-safe execution state is available"
            )
        physical = stamp.get("physical_state")
        if not isinstance(physical, Mapping):
            raise KVCachedExecutionProviderError("execution physical state is absent")
        if str(physical.get("component_instance_id") or "") != self._component:
            raise KVCachedExecutionProviderError("execution state identity mismatch")
        budget = physical.get("budget") or {}
        source = int(budget.get("actual_bytes", -1))
        if source != int(observation.budget_bytes):
            raise KVCachedExecutionProviderError(
                "execution budget changed during the quote cut"
            )
        physical_epoch = str(
            physical.get("physical_state_digest")
            or stamp.get("physical_state_digest")
            or ""
        )
        if not physical_epoch:
            raise KVCachedExecutionProviderError("execution physical epoch is absent")
        service_floor = int(observation.minimum_service_budget_bytes)
        estimate = estimate_causal_service_rate(
            tuple(self._windows_by_budget.get(source, ())),
            cut_monotonic_ns=int(cut_monotonic_ns),
            physical_rate_lower=float(self._config.physical_rate_lower),
            physical_rate_upper=float(self._config.physical_rate_upper),
            minimum_samples=int(self._config.minimum_rate_samples),
            maximum_recent_samples=int(self._config.maximum_recent_samples),
        )
        work = self._outstanding_work(observation.serving)
        semantic_context = self._latest_semantic_context
        if (
            semantic_context is not None
            and semantic_context.semantic_epoch != observation.semantic_epoch
        ):
            raise KVCachedExecutionProviderError(
                "execution AMS and serving cuts have different semantic epochs"
            )
        successor_reservation = self._successor_reservation_tokens(
            semantic_context,
            stamp=stamp,
        )
        certificates = {}
        for target in targets:
            feasible = target >= service_floor
            base_transition = self._transitions.interval(source, target)
            progress_debt = self._progress_preservation_debt(
                stamp,
                target_budget_bytes=target,
                service_rate=estimate.rate,
                service_horizon_seconds=float(
                    self._config.service_horizon_seconds
                ),
            )
            transition = PrivateInterval(
                float(base_transition.lower) + float(progress_debt.lower),
                float(base_transition.upper) + float(progress_debt.upper),
            )
            preview = PrivateTargetBudgetPreview(
                component_instance_id=self._component,
                source_budget_bytes=source,
                target_budget_bytes=target,
                service_work=work,
                service_rate=estimate.rate,
                service_horizon_seconds=float(
                    self._config.service_horizon_seconds
                ),
                recovery_effects=(),
                transition_seconds=transition,
                shared_execution_stall_fraction=(
                    self._transitions.shared_stall_fraction_interval(
                        source, target
                    )
                ),
                feasibility=FEASIBLE if feasible else INFEASIBLE,
                exact_effect_set=(target == source),
                confidence=float(estimate.confidence),
                semantic_epoch=observation.semantic_epoch,
                physical_epoch=physical_epoch,
                cut_monotonic_ns=int(cut_monotonic_ns),
                latest_observation_finished_monotonic_ns=(
                    int(estimate.latest_observation_finished_monotonic_ns)
                ),
                semantic_recovery_debt=self._semantic_recovery_debt(
                    semantic_context,
                    stamp=stamp,
                    target_budget_bytes=target,
                ),
            )
            os_service = lower_kvcached_expected_service_cost(
                component_instance_id=self._component,
                component_state_stamp=stamp,
                source_budget_bytes=source,
                target_budget_bytes=target,
                outstanding_work=work,
                expected_current_service_rate=estimate.expected_rate,
                current_service_rate_uncertainty=(
                    estimate.prediction_uncertainty_rate
                ),
                service_horizon_seconds=float(
                    self._config.service_horizon_seconds
                ),
                semantic_epoch=observation.semantic_epoch,
                cut_monotonic_ns=int(cut_monotonic_ns),
                latest_observation_finished_monotonic_ns=(
                    int(estimate.latest_observation_finished_monotonic_ns)
                ),
                serialized_successor_work=PrivateInterval(0.0, 0.0),
                post_stage_successor_reservation_tokens=None,
            )
            full_service = lower_kvcached_expected_service_cost(
                component_instance_id=self._component,
                component_state_stamp=stamp,
                source_budget_bytes=source,
                target_budget_bytes=target,
                outstanding_work=work,
                expected_current_service_rate=estimate.expected_rate,
                current_service_rate_uncertainty=(
                    estimate.prediction_uncertainty_rate
                ),
                service_horizon_seconds=float(
                    self._config.service_horizon_seconds
                ),
                semantic_epoch=observation.semantic_epoch,
                cut_monotonic_ns=int(cut_monotonic_ns),
                latest_observation_finished_monotonic_ns=(
                    int(estimate.latest_observation_finished_monotonic_ns)
                ),
                serialized_successor_work=(
                    PrivateInterval(0.0, 0.0)
                    if semantic_context is None
                    else semantic_context.serialized_successor_work
                ),
                post_stage_successor_reservation_tokens=successor_reservation,
            )
            certificates[target] = ClosedTargetQuoteCertificate(
                preview=preview,
                service_quote=os_service.quote,
                semantic_service_quote=full_service.quote,
            )
        return ComponentQuoteCut(
            component_instance_id=self._component,
            budget_domain=domain,
            source_budget_bytes=source,
            semantic_epoch=observation.semantic_epoch,
            physical_epoch=physical_epoch,
            cut_monotonic_ns=int(cut_monotonic_ns),
            certificates=certificates,
        )

    @staticmethod
    def _successor_reservation_tokens(
        context: KVCachedExecutionSemanticContext | None,
        *,
        stamp: Mapping[str, Any],
    ) -> PrivateInterval | None:
        """Compile AMS root mass with CMM-private live request geometry.

        AMS deliberately carries no token or page information.  When an
        integration has not supplied an explicit successor extent, the CMM
        estimates one request's reservation from its current scheduler-safe
        rows and scales it by the anonymous successor-root interval.  Only the
        resulting service seconds leave this adapter.
        """

        if context is None:
            return None
        explicit = context.post_stage_successor_reservation_tokens
        if explicit is not None:
            return explicit
        roots = context.serialized_successor_work
        if roots.upper <= 0.0:
            return None
        physical = stamp.get("physical_state")
        if not isinstance(physical, Mapping):
            return None
        values = []
        for raw in tuple(physical.get("running_requests") or ()) + tuple(
            physical.get("pending_requests") or ()
        ):
            if not isinstance(raw, Mapping):
                continue
            prompt = raw.get("input_tokens")
            growth = raw.get("requested_generation_bound_tokens")
            if not isinstance(prompt, int) or not isinstance(growth, int):
                continue
            if prompt < 0 or growth < 0:
                continue
            values.append(max(1, int(prompt) + int(growth)))
        if not values:
            return None
        values.sort()

        def percentile(fraction: float) -> float:
            index = round((len(values) - 1) * fraction)
            return float(values[max(0, min(len(values) - 1, index))])

        # Interquartile geometry resists one unusually long prompt while the
        # AMS root interval retains uncertainty about how many successors
        # will actually materialize.
        return PrivateInterval(
            float(roots.lower) * percentile(0.25),
            float(roots.upper) * percentile(0.75),
        )

    def _semantic_recovery_debt(
        self,
        context: KVCachedExecutionSemanticContext | None,
        *,
        stamp: Mapping[str, Any],
        target_budget_bytes: int,
    ) -> PrivateInterval:
        """Lower lifecycle state to an opaque bounded recovery-seconds term."""

        if context is None:
            return PrivateInterval(0.0, 0.0)
        try:
            plan = lower_live_cmm_semantic_retention_plan(
                component_instance_id=self._component,
                target_budget_bytes=int(target_budget_bytes),
                state=stamp,
                bindings=tuple(context.bindings),
                intents=tuple(context.intents),
                recovery_priors=context.recovery_priors,
                submitted_generation_bound_tokens=(
                    int(context.submitted_generation_bound_tokens)
                ),
                semantic_epoch=int(context.semantic_epoch),
            )
            latent = estimate_latent_semantic_recovery_debt(
                component_instance_id=self._component,
                target_budget_bytes=int(target_budget_bytes),
                state=stamp,
                bindings=tuple(context.bindings),
                intents=tuple(context.intents),
                recovery_priors=context.recovery_priors,
                submitted_generation_bound_tokens=(
                    int(context.submitted_generation_bound_tokens)
                ),
            )
            upper = max(
                0.0,
                float(plan.residual_recovery_seconds) + float(latent),
            )
            return PrivateInterval(0.0, upper)
        except (CMMSemanticRetentionLoweringError, KeyError, ValueError):
            # Missing local calibration is uncertainty, never evidence that
            # lifecycle recovery is free.  Keep the native details private and
            # publish only a conservative objective bound.
            return PrivateInterval(
                0.0, float(self._config.service_horizon_seconds)
            )
