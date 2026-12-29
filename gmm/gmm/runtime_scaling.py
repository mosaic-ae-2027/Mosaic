"""
Runtime memory scaling strategies.

Runtime scaling is a stateful control loop. A strategy observes live component
state and proposes a paired shrink/expand decision; the executor owns the
memory-safety mechanics shared by all strategies.
"""

import hashlib
import json
import logging
import math
import os
import threading
import time
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from .clock import Clock, SystemClock
from .registry import ComponentHandle, ComponentRegistry
from .types import (
    BudgetSnapshot,
    PriorityTier,
    ScalingEvent,
)

logger = logging.getLogger(__name__)

_ACTUAL_BUDGET_TOLERANCE_BYTES = 64 * 1024 * 1024
_MIN_EFFECTIVE_ADJUSTMENT_BYTES = 64 * 1024 * 1024
_RUNTIME_RESERVE_ACCOUNT = "__reserve__"


@dataclass(frozen=True)
class _Transfer:
    """One byte transfer in an allocation plan: move ``bytes`` shrink -> expand."""

    shrink: ComponentHandle
    expand: ComponentHandle
    bytes: int


@dataclass(frozen=True)
class RuntimeScalingDecision:
    """A strategy decision to move memory from one component to another.

    ``shrink_target`` / ``expand_target`` / ``requested_bytes`` describe the
    primary (largest) transfer and preserve the single-pair contract used by the
    gradual strategy, the executor, and existing tests. ``transfers`` carries the
    full N-component plan (empty for a plain pairwise decision); the multi-donor/
    multi-receiver executor consumes it.
    """

    strategy: str
    shrink_target: ComponentHandle
    expand_target: ComponentHandle
    requested_bytes: int
    direction: str
    reason: str
    metadata: Dict[str, Any]
    transfers: Tuple[_Transfer, ...] = ()


@dataclass(frozen=True)
class RuntimeScalingResult:
    """Outcome of applying a runtime scaling decision."""

    attempted: bool
    success: bool
    applied_bytes: int = 0
    reason: str = ""
    error_message: Optional[str] = None


def _runtime_scaling_bool_config(value: Any, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "enable", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disable", "disabled"}:
        return False
    return bool(default)


def _runtime_scaling_json_ready(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {str(key): _runtime_scaling_json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_runtime_scaling_json_ready(item) for item in value]
    return str(value)


class _RuntimeScalingDecisionTraceWriter:
    """Append-only JSONL writer for per-tick runtime-scaling calibration."""

    def __init__(self, path: str):
        self.path = os.path.abspath(os.path.expanduser(str(path)))
        self._lock = threading.RLock()
        self._file = None

    def write(self, record: Dict[str, Any]) -> None:
        with self._lock:
            if self._file is None:
                directory = os.path.dirname(self.path)
                if directory:
                    os.makedirs(directory, exist_ok=True)
                self._file = open(self.path, "a", encoding="utf-8")
            self._file.write(
                json.dumps(_runtime_scaling_json_ready(record), sort_keys=True) + "\n"
            )
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None


class RuntimeScalingStrategy(ABC):
    """Base class for runtime scaling strategies."""

    name: str

    @property
    @abstractmethod
    def tick_interval_ms(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, now: Optional[float] = None) -> Optional[RuntimeScalingDecision]:
        """Observe live state and return a decision if an action should run."""
        raise NotImplementedError

    @abstractmethod
    def on_action_result(
        self,
        decision: RuntimeScalingDecision,
        result: RuntimeScalingResult,
        now: Optional[float] = None,
    ) -> None:
        """Update strategy state after the executor handles a decision."""
        raise NotImplementedError

    @abstractmethod
    def get_state(self) -> Dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def reset_state(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_config(self) -> Dict[str, Any]:
        raise NotImplementedError

    def _now(self, now: Optional[float]) -> float:
        """Resolve the current monotonic time, preferring an explicit ``now``.

        Timing flows through an injected ``Clock`` (default ``SystemClock``) so
        strategies are deterministically testable with a ``ManualClock``.
        """
        if now is not None:
            return float(now)
        return self._clock.monotonic()


@dataclass
class _PressureState:
    last_adjustment_ts: Optional[float] = None
    last_direction: Optional[str] = None
    last_applied_bytes: int = 0
    pressure_integral: float = 0.0
    last_check_ts: Optional[float] = None


class GradualRuntimeScalingStrategy(RuntimeScalingStrategy):
    """Runtime strategy that moves memory toward sustained queue pressure."""

    name = "gradual"

    def __init__(self, registry: ComponentRegistry, config: Optional[Dict[str, Any]] = None,
                 clock: Optional[Clock] = None):
        self._registry = registry
        self._clock = clock or SystemClock()
        raw = config or {}
        self._adjustment_bytes = int(
            raw.get("adjustment_granularity_bytes", 512 * 1024 * 1024)
        )
        self._check_interval_ms = int(raw.get("check_interval_ms", 5000))
        self._trigger_integral = float(raw.get("trigger_integral", 75.0))
        self._max_adjustment_ratio = float(raw.get("max_adjustment_ratio", 0.1))
        self._state = _PressureState()
        self._lock = threading.RLock()

    @property
    def tick_interval_ms(self) -> int:
        return self._check_interval_ms

    def evaluate(self, now: Optional[float] = None) -> Optional[RuntimeScalingDecision]:
        with self._lock:
            # Select the migratable elastic component (the vector index) and the
            # non-migratable elastic component (the KV cache) by declared
            # capabilities rather than by component identity.
            faiss_handles = self._registry.list_components(
                where=lambda h: h.caps.migratable
            )
            kvcached_handles = self._registry.list_components(
                where=lambda h: h.caps.participates_in_elastic_transfer
                and not h.caps.migratable
            )
            if len(faiss_handles) != 1 or len(kvcached_handles) != 1:
                logger.debug(
                    "Runtime scaling strategy %s requires exactly 1 migratable and "
                    "1 non-migratable elastic component; found %d and %d",
                    self.name,
                    len(faiss_handles),
                    len(kvcached_handles),
                )
                return None

            faiss = faiss_handles[0]
            llm = kvcached_handles[0]
            faiss_info = faiss.connector.get_serving_info()
            llm_info = llm.connector.get_serving_info()
            if not faiss_info.is_active or not llm_info.is_active:
                return None

            pending_diff = int(faiss_info.pending_count) - int(llm_info.pending_count)
            now_ts = self._now(now)
            if self._state.last_check_ts is None:
                dt = self._check_interval_ms / 1000.0
            else:
                dt = max(0.0, now_ts - self._state.last_check_ts)
            self._state.last_check_ts = now_ts
            self._state.pressure_integral += pending_diff * dt

            if abs(self._state.pressure_integral) < self._trigger_integral:
                return None

            integral_snapshot = float(self._state.pressure_integral)
            if integral_snapshot > 0:
                shrink_target = llm
                expand_target = faiss
                direction = "faiss_up"
            else:
                shrink_target = faiss
                expand_target = llm
                direction = "llm_up"

            return RuntimeScalingDecision(
                strategy=self.name,
                shrink_target=shrink_target,
                expand_target=expand_target,
                requested_bytes=self._adjustment_bytes,
                direction=direction,
                reason="pressure_integral",
                metadata={
                    "pending_diff_at_decision": pending_diff,
                    "faiss_pending": int(faiss_info.pending_count),
                    "kvcached_pending": int(llm_info.pending_count),
                    "pressure_integral": integral_snapshot,
                    "requested_bytes": int(self._adjustment_bytes),
                    "max_adjustment_ratio": float(self._max_adjustment_ratio),
                },
            )

    def on_action_result(
        self,
        decision: RuntimeScalingDecision,
        result: RuntimeScalingResult,
        now: Optional[float] = None,
    ) -> None:
        with self._lock:
            self._state.pressure_integral = 0.0
            if result.success:
                self._state.last_adjustment_ts = (
                    self._now(now)
                )
                self._state.last_direction = decision.direction
                self._state.last_applied_bytes = int(result.applied_bytes)

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "last_adjustment_ts": self._state.last_adjustment_ts,
                "last_direction": self._state.last_direction,
                "last_applied_bytes": self._state.last_applied_bytes,
                "pressure_integral": self._state.pressure_integral,
                "last_check_ts": self._state.last_check_ts,
            }

    def reset_state(self) -> None:
        with self._lock:
            self._state = _PressureState()

    def get_config(self) -> Dict[str, Any]:
        return {
            "adjustment_granularity_bytes": self._adjustment_bytes,
            "check_interval_ms": self._check_interval_ms,
            "trigger_integral": self._trigger_integral,
            "max_adjustment_ratio": self._max_adjustment_ratio,
        }

    def bounded_request_bytes(self, faiss_budget: int, llm_budget: int) -> int:
        """Return the request size after applying strategy ratio bounds."""
        max_faiss = int(faiss_budget * self._max_adjustment_ratio)
        max_llm = int(llm_budget * self._max_adjustment_ratio)
        return min(self._adjustment_bytes, max_faiss, max_llm)


_SHADOW_PRICE_QUANTUM_BYTES = 256 * 1024 * 1024
_SHADOW_PRICE_COLD_START_WAIT_S = 2.0
_SHADOW_PRICE_MIN_ACTIVE_SAMPLES = 2
_SHADOW_PRICE_INITIAL_STEP_QUANTA = 1
_SHADOW_PRICE_MAX_STEP_QUANTA = 16
_SHADOW_PRICE_BUSY_DONOR_STEP_QUANTA = 1
_SHADOW_PRICE_SETTLE_TICKS_AFTER_ACTION = 1
_SHADOW_PRICE_BACKLOG_BASELINE_WINDOW_MS = 30_000
_SHADOW_PRICE_MIN_BACKLOG_BASELINE_SAMPLES = 4
_SHADOW_PRICE_FAILED_DONOR_COOLDOWN_TICKS = 3
_SHADOW_PRICE_ACTIVE_DONOR_RESERVE_QUANTA = 4

# Penalty for shrinking a donor below its currently-occupied (used + prealloc)
# bytes. Waiting requests can be recovered quickly, but running requests lose
# active KV/progress and are much more expensive to evict. The penalty is in
# request-equivalents and grows linearly in evicted-bytes / occupied bytes.
_EVICTION_RECOVERY_FACTOR = 0.5
_RUNNING_EVICTION_FACTOR = 4.0


@dataclass
class _ShadowComponentState:
    last_serving: Optional[Any] = None
    samples: int = 0
    mean_budget: float = 0.0
    mean_throughput: float = 0.0
    budget_throughput_cov: float = 0.0
    budget_var: float = 0.0
    last_arrival_rate: float = 0.0
    last_throughput_rate: float = 0.0
    last_beta: float = 0.0
    last_budget: int = 0
    last_pending: int = 0
    active_backlog_window: Deque[float] = field(default_factory=deque)
    last_baseline_backlog: float = 1.0
    service_rate_samples: int = 0
    mean_service_rate: float = 0.0
    last_service_rate: float = 0.0
    last_service_rate_imputed: bool = False
    last_service_rate_confidence: float = 0.0
    pressure_elasticity_samples: int = 0
    mean_pressure_elasticity: float = 0.0
    pressure_expand_elasticity_samples: int = 0
    mean_pressure_expand_elasticity: float = 0.0
    pressure_shrink_elasticity_samples: int = 0
    mean_pressure_shrink_elasticity: float = 0.0
    last_queue_pressure: float = 0.0
    last_clear_time_s: float = 0.0
    last_relative_backlog: float = 1.0
    last_memory_scarcity: float = 0.0
    last_tail_queue_pressure: float = 0.0
    last_tail_relative_backlog: float = 1.0
    last_in_flight: int = 0
    last_running: int = 0


@dataclass(frozen=True)
class _ShadowObservation:
    handle: ComponentHandle
    pending: int
    budget_bytes: int
    used_bytes: int
    prealloc_bytes: int
    lower_bound_bytes: int
    upper_bound_bytes: int
    arrival_rate: float
    throughput_rate: float
    latency_us: float
    beta: float
    elastic_budget_bytes: int = 0
    fixed_bytes: int = 0
    pinned_bytes: int = 0
    in_flight: int = 0
    running: int = 0
    service_rate: float = 0.0
    service_rate_imputed: bool = False
    service_rate_confidence: float = 0.0
    queue_backlog: float = 0.0
    baseline_backlog: float = 1.0
    free_quanta: float = 0.0
    serving_pressure: float = 0.0
    memory_pressure: float = 0.0
    queue_pressure: float = 0.0
    clear_time_s: float = 0.0
    relative_backlog: float = 1.0
    tail_backlog: float = 0.0
    tail_clear_time_s: float = 0.0
    tail_relative_backlog: float = 1.0
    tail_queue_pressure: float = 0.0
    memory_scarcity: float = 0.0
    budget_value_per_quantum: float = 0.0
    shrink_cost_per_quantum: float = 0.0
    pressure_elasticity_per_byte: float = 0.0
    expand_pressure_elasticity_per_byte: float = 0.0
    shrink_pressure_elasticity_per_byte: float = 0.0
    agent_signal_continuation: bool = False
    agent_signal_tool_stall: bool = False


@dataclass(frozen=True)
class RuntimeBudgetVector:
    """One complete, externally generated elastic-budget candidate.

    Candidate generation owns component-local feasibility (page groups,
    Faiss clusters, or another declared lattice).  The runtime controller
    validates bounds and global byte conservation, then scores the whole
    vector without projecting it onto its legacy 256-MiB search coordinate.
    """

    candidate_id: str
    budgets: Tuple[Tuple[str, int], ...]

    @classmethod
    def create(
        cls, candidate_id: str, budgets: Dict[str, int]
    ) -> "RuntimeBudgetVector":
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate_id must be a nonempty string")
        if not isinstance(budgets, dict) or not budgets:
            raise ValueError("runtime budget vector requires component budgets")
        normalized = []
        for component, raw_budget in budgets.items():
            if not isinstance(component, str) or not component.strip():
                raise ValueError("component name must be a nonempty string")
            if (
                not isinstance(raw_budget, int)
                or isinstance(raw_budget, bool)
                or raw_budget < 0
            ):
                raise ValueError("candidate budgets must be nonnegative integers")
            normalized.append((component, int(raw_budget)))
        return cls(candidate_id=candidate_id, budgets=tuple(sorted(normalized)))

    @property
    def by_component(self) -> Dict[str, int]:
        return dict(self.budgets)


@dataclass(frozen=True)
class RuntimeComponentOpportunity:
    """OS-owned objective opportunity for one component and candidate."""

    component_id: str
    current_budget_bytes: int
    candidate_budget_bytes: int
    anonymous_work_mass: float
    objective_improvement: float
    opportunity_per_work: float
    service_rate_work_units_per_second: Optional[float] = None
    service_rate_imputed: Optional[bool] = None
    service_rate_confidence: Optional[float] = None
    tail_amplification: float = 1.0

    def to_mapping(self) -> Dict[str, Any]:
        return {
            "component_id": self.component_id,
            "current_budget_bytes": self.current_budget_bytes,
            "candidate_budget_bytes": self.candidate_budget_bytes,
            "anonymous_work_mass": self.anonymous_work_mass,
            "objective_improvement": self.objective_improvement,
            "opportunity_per_work": self.opportunity_per_work,
            "service_rate_work_units_per_second": (
                self.service_rate_work_units_per_second
            ),
            "service_rate_imputed": self.service_rate_imputed,
            "service_rate_confidence": self.service_rate_confidence,
            "tail_amplification": self.tail_amplification,
        }


@dataclass(frozen=True)
class RuntimeBudgetProjection:
    """Read-only physical terminal for one complete budget vector."""

    candidate_id: str
    budgets: Tuple[Tuple[str, int], ...]
    admitted: bool
    reason: str
    opportunities: Tuple[RuntimeComponentOpportunity, ...] = ()
    current_objective: Optional[float] = None
    candidate_objective: Optional[float] = None
    movement_debt: float = 0.0
    direction_debt: float = 0.0
    os_utility: Optional[float] = None
    transfers: Tuple[Tuple[str, str, int], ...] = ()
    allocation_ledger: Tuple[Tuple[str, str, int], ...] = ()
    pool_budget_bytes: Optional[int] = None
    current_reserve_bytes: Optional[int] = None
    candidate_reserve_bytes: Optional[int] = None
    guard_json: str = "{}"
    policy_guard_passed: Optional[bool] = None
    policy_guard_reason: Optional[str] = None
    recovery_objective_horizon_seconds: Optional[float] = None
    recovery_objective_horizon_digest: Optional[str] = None

    @property
    def transition_debt(self) -> float:
        return float(self.movement_debt) + float(self.direction_debt)

    @property
    def guard(self) -> Dict[str, Any]:
        return json.loads(self.guard_json)

    def to_mapping(self) -> Dict[str, Any]:
        return {
            "schema_version": "gmm.cost-aware-budget-projection.v3",
            "projection_scope": "SCORING_ONLY",
            "candidate_id": self.candidate_id,
            "budgets": dict(self.budgets),
            "admitted": self.admitted,
            "reason": self.reason,
            "component_opportunities": [
                item.to_mapping() for item in self.opportunities
            ],
            "current_objective": self.current_objective,
            "candidate_objective": self.candidate_objective,
            "movement_debt": self.movement_debt,
            "direction_debt": self.direction_debt,
            "transition_debt": self.transition_debt,
            "os_utility": self.os_utility,
            "recovery_objective_horizon_seconds": (
                self.recovery_objective_horizon_seconds
            ),
            "recovery_objective_horizon_digest": (
                self.recovery_objective_horizon_digest
            ),
            "policy_guard_passed": self.policy_guard_passed,
            "policy_guard_reason": self.policy_guard_reason,
            "transfers": [
                {"shrink": shrink, "expand": expand, "bytes": moved}
                for shrink, expand, moved in self.transfers
            ],
            "allocation_ledger": [
                {"source": source, "destination": destination, "bytes": moved}
                for source, destination, moved in self.allocation_ledger
            ],
            "pool_budget_bytes": self.pool_budget_bytes,
            "current_reserve_bytes": self.current_reserve_bytes,
            "candidate_reserve_bytes": self.candidate_reserve_bytes,
            "reserve_delta_bytes": (
                None
                if self.current_reserve_bytes is None
                or self.candidate_reserve_bytes is None
                else self.candidate_reserve_bytes - self.current_reserve_bytes
            ),
            "guard": self.guard,
            "actuation": None,
            "side_effects": False,
        }


@dataclass
class _GMMComponentFeedback:
    expand_benefit_per_quantum: float = 0.0
    expand_harm_per_quantum: float = 0.0
    shrink_harm_per_quantum: float = 0.0
    samples: int = 0
    shrink_cooldown: int = 0


@dataclass(frozen=True)
class _GMMFeedbackSnapshot:
    pressure: float
    queue_backlog: float
    tail_backlog: float
    baseline_backlog: float
    arrival_rate: float
    service_rate: float
    memory_pressure: float


@dataclass(frozen=True)
class _GMMPendingFeedback:
    expand_component: str
    shrink_component: str
    direction: str
    move_quanta: float
    expand_pressure_before: float
    shrink_pressure_before: float
    objective_delta: Optional[float]
    expand_snapshot: Optional[_GMMFeedbackSnapshot] = None
    shrink_snapshot: Optional[_GMMFeedbackSnapshot] = None


class ShadowPriceRuntimeScalingStrategy(RuntimeScalingStrategy):
    """Runtime strategy that moves budget by minimizing one-step queue risk."""

    name = "shadow-price"

    def __init__(
        self,
        registry: ComponentRegistry,
        config: Optional[Dict[str, Any]] = None,
        resource_monitor: Optional[Any] = None,
        clock: Optional[Clock] = None,
    ):
        self._registry = registry
        self._clock = clock or SystemClock()
        self._monitor = resource_monitor
        raw = config or {}
        self._check_interval_ms = int(raw.get("check_interval_ms", 8000))
        self._quantum_bytes = _SHADOW_PRICE_QUANTUM_BYTES
        self._global_budget_bytes: Optional[int] = (
            int(raw["global_budget_bytes"]) if "global_budget_bytes" in raw else None
        )
        self._component_state: Dict[str, _ShadowComponentState] = {}
        self._last_decision: Optional[Dict[str, Any]] = None
        self._last_adjustment_ts: Optional[float] = None
        self._last_direction: Optional[str] = None
        self._last_applied_bytes: int = 0
        self._traffic_active_since: Optional[float] = None
        self._active_samples: int = 0
        self._ramp_limit_quanta: int = _SHADOW_PRICE_INITIAL_STEP_QUANTA
        self._settle_ticks_remaining: int = 0
        # Ticks to wait after a shrink/expand before acting again: the shrink's
        # request-queue drain must finish first, or pileups accumulate across
        # cycles and the queue never empties. Default 2 ticks covers a typical
        # drain; override via config.
        # ponytail: fixed tick count vs. the real drain window — upgrade path is
        # an event-driven "settle until the shrink actually drained" signal.
        self._settle_ticks_after_action: int = int(
            raw.get("settle_ticks_after_action",
                    max(2, _SHADOW_PRICE_SETTLE_TICKS_AFTER_ACTION)))
        self._lock = threading.RLock()

    @property
    def tick_interval_ms(self) -> int:
        return self._check_interval_ms

    def evaluate(self, now: Optional[float] = None) -> Optional[RuntimeScalingDecision]:
        with self._lock:
            now_ts = self._now(now)
            observations = self._observe_components()
            observations = [
                o for o in observations
                if getattr(o.handle, "caps", None) is None
                or o.handle.caps.participates_in_elastic_transfer
            ]
            if len(observations) < 2:
                self._traffic_active_since = None
                self._active_samples = 0
                self._ramp_limit_quanta = _SHADOW_PRICE_INITIAL_STEP_QUANTA
                return None

            # Shared budget accounting for pairwise and N paths.
            self._current_accounting = self._compute_budget_accounting(observations)
            if not self._budget_allows_evaluation(self._current_accounting):
                return None
            # Pairwise transfers are conserved, so the target total equals the
            # current elastic pool. Check it against the global budget now.
            if not self._budget_allows_evaluation(
                self._current_accounting,
                elastic_target_total=self._current_accounting["elastic_pool_bytes"],
            ):
                return None

            if len(observations) > 2:
                return self._evaluate_n_component(observations, now_ts)
            if any(
                self._component_state[obs.handle.name].samples < 2
                for obs in observations
            ):
                return None
            if not self._traffic_is_stable(observations, now_ts):
                self._last_decision = self._decision_state(
                    observations=observations,
                    reason="traffic_warmup",
                    base_score=None,
                    raw_best_score=None,
                    raw_best_n=0,
                    limited_best_score=None,
                    limited_best_n=0,
                    step_cap_quanta=0,
                )
                return None
            if self._settle_ticks_remaining > 0:
                self._settle_ticks_remaining -= 1
                self._last_decision = self._decision_state(
                    observations=observations,
                    reason="settling_after_action",
                    base_score=None,
                    raw_best_score=None,
                    raw_best_n=0,
                    limited_best_score=None,
                    limited_best_n=0,
                    step_cap_quanta=0,
                )
                return None

            first, second = observations
            n_min, n_max = self._transfer_bounds(first, second)
            raw_best_n, base_score, raw_best_score = self._solve_transfer(
                first, second, n_min, n_max
            )
            if raw_best_n == 0 or raw_best_score >= base_score:
                self._last_decision = self._decision_state(
                    observations=observations,
                    reason="no_objective_gain",
                    base_score=base_score,
                    raw_best_score=raw_best_score,
                    raw_best_n=raw_best_n,
                    limited_best_score=raw_best_score,
                    limited_best_n=raw_best_n,
                    step_cap_quanta=self._ramp_limit_quanta,
                )
                return None

            step_cap_quanta = self._step_cap_quanta(raw_best_n, first, second)
            if raw_best_n > 0:
                limited_min = 1
                limited_max = min(n_max, raw_best_n, step_cap_quanta)
            else:
                limited_min = max(n_min, raw_best_n, -step_cap_quanta)
                limited_max = -1
            best_n, _, best_score = self._solve_transfer(
                first, second, limited_min, limited_max
            )
            self._last_decision = self._decision_state(
                observations=observations,
                reason="solved",
                base_score=base_score,
                raw_best_score=raw_best_score,
                raw_best_n=raw_best_n,
                limited_best_score=best_score,
                limited_best_n=best_n,
                step_cap_quanta=step_cap_quanta,
            )
            if best_n == 0 or best_score >= base_score:
                return None

            if best_n > 0:
                expand_target = first.handle
                shrink_target = second.handle
                expand_obs = first
                shrink_obs = second
                direction = f"{first.handle.name}_up"
            else:
                expand_target = second.handle
                shrink_target = first.handle
                expand_obs = second
                shrink_obs = first
                direction = f"{second.handle.name}_up"

            # AC-5: suppress pairwise decisions that would expand a non-GPU-bound
            # component (CPU/IO/NET bottleneck evidence).
            expand_caps = getattr(expand_target, "caps", None)
            if expand_caps is not None:
                from .types import BottleneckClass
                if expand_caps.bottleneck_class != BottleneckClass.GPU_MEM:
                    return None

            requested = abs(best_n) * self._quantum_bytes
            return RuntimeScalingDecision(
                strategy=self.name,
                shrink_target=shrink_target,
                expand_target=expand_target,
                requested_bytes=requested,
                direction=direction,
                reason="shadow_price_objective",
                metadata={
                    "objective": "min_expected_one_step_queue_square",
                    "base_objective": base_score,
                    "best_objective": best_score,
                    "objective_delta": base_score - best_score,
                    "quantum_bytes": self._quantum_bytes,
                    "best_quantum_delta": best_n,
                    "raw_best_quantum_delta": raw_best_n,
                    "step_cap_quanta": step_cap_quanta,
                    "ramp_limit_quanta": self._ramp_limit_quanta,
                    "traffic_active_since": self._traffic_active_since,
                    "active_samples": self._active_samples,
                    "relative_objective_gain": self._relative_objective_gain(
                        base_score, best_score
                    ),
                    "expand_component": expand_target.name,
                    "shrink_component": shrink_target.name,
                    "expand_shadow_price": self._shadow_price(expand_obs),
                    "shrink_shadow_price": self._shadow_price(shrink_obs),
                    "component_scores": {
                        first.handle.name: self._component_metadata(first),
                        second.handle.name: self._component_metadata(second),
                    },
                    **(self._current_accounting if hasattr(self, "_current_accounting") else {}),
                },
            )

    def on_action_result(
        self,
        decision: RuntimeScalingDecision,
        result: RuntimeScalingResult,
        now: Optional[float] = None,
    ) -> None:
        with self._lock:
            if result.success:
                self._last_adjustment_ts = self._now(now)
                if self._last_direction == decision.direction:
                    self._ramp_limit_quanta = min(
                        _SHADOW_PRICE_MAX_STEP_QUANTA,
                        max(
                            _SHADOW_PRICE_INITIAL_STEP_QUANTA,
                            self._ramp_limit_quanta * 2,
                        ),
                    )
                else:
                    self._ramp_limit_quanta = min(
                        _SHADOW_PRICE_MAX_STEP_QUANTA,
                        _SHADOW_PRICE_INITIAL_STEP_QUANTA * 2,
                    )
                self._last_direction = decision.direction
                self._last_applied_bytes = int(result.applied_bytes)
                self._settle_ticks_remaining = self._settle_ticks_after_action
            else:
                self._ramp_limit_quanta = _SHADOW_PRICE_INITIAL_STEP_QUANTA
                self._last_applied_bytes = 0
                self._settle_ticks_remaining = self._settle_ticks_after_action

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "last_adjustment_ts": self._last_adjustment_ts,
                "last_direction": self._last_direction,
                "last_applied_bytes": self._last_applied_bytes,
                "last_decision": self._last_decision,
                "traffic_active_since": self._traffic_active_since,
                "active_samples": self._active_samples,
                "ramp_limit_quanta": self._ramp_limit_quanta,
                "settle_ticks_remaining": self._settle_ticks_remaining,
                "components": {
                    name: {
                        "samples": state.samples,
                        "last_arrival_rate": state.last_arrival_rate,
                        "last_throughput_rate": state.last_throughput_rate,
                        "last_beta": state.last_beta,
                        "last_budget": state.last_budget,
                        "last_pending": state.last_pending,
                    }
                    for name, state in self._component_state.items()
                },
            }

    def reset_state(self) -> None:
        with self._lock:
            self._component_state = {}
            self._last_decision = None
            self._last_adjustment_ts = None
            self._last_direction = None
            self._last_applied_bytes = 0
            self._traffic_active_since = None
            self._active_samples = 0
            self._ramp_limit_quanta = _SHADOW_PRICE_INITIAL_STEP_QUANTA
            self._settle_ticks_remaining = 0

    def get_config(self) -> Dict[str, Any]:
        return {
            "check_interval_ms": self._check_interval_ms,
            "budget_quantum_bytes": self._quantum_bytes,
            "cold_start_wait_s": _SHADOW_PRICE_COLD_START_WAIT_S,
            "max_step_quanta": _SHADOW_PRICE_MAX_STEP_QUANTA,
            "settle_ticks_after_action": self._settle_ticks_after_action,
        }

    def _aggregate_window(self, name: str) -> Optional[Dict[str, float]]:
        """Aggregate the last ``check_interval_ms`` of monitor history for ``name``.

        Returns a dict with arrival_rate / throughput_rate / pending_max /
        latency_us, or None when the monitor is unavailable or has fewer
        than two snapshots in the window. Counters are diffed across the
        window's endpoints (monotonic, lossless); pending is taken as the
        in-window max so that bursts between reads are not hidden.
        """
        if self._monitor is None:
            return None
        getter = getattr(self._monitor, "get_serving_history", None)
        if not callable(getter):
            return None
        # Look back two ticks so a slow monitor still yields >= 2 samples.
        window_s = max(0.001, self._check_interval_ms / 1000.0)
        since = datetime.now() - timedelta(seconds=2.0 * window_s)
        try:
            history = getter(name, since=since)
        except Exception:
            logger.debug("get_serving_history failed for %s", name, exc_info=True)
            return None
        if not history or len(history) < 2:
            return None
        # get_serving_history returns newest-first; reverse to oldest-first.
        ordered = list(reversed(history))
        oldest = ordered[0]
        latest = ordered[-1]
        dt_us = int(latest.last_update_ts_us) - int(oldest.last_update_ts_us)
        if dt_us <= 0:
            return None
        dt_s = dt_us / 1_000_000.0
        d_arrival = int(latest.arrival_count) - int(oldest.arrival_count)
        d_completion = int(latest.completion_count) - int(oldest.completion_count)
        pending_max = max(int(s.pending_count) for s in ordered)
        in_flight_max = max(
            max(0, int(s.arrival_count) - int(s.completion_count)) for s in ordered
        )
        latency_us = max(0.0, float(getattr(latest, "avg_batch_latency_us", 0)))
        return {
            "arrival_rate": max(0.0, d_arrival / dt_s),
            "throughput_rate": max(0.0, d_completion / dt_s),
            "pending_max": max(0, pending_max),
            "in_flight_max": max(0, in_flight_max),
            "latency_us": latency_us,
        }

    def _observe_components(self) -> list[_ShadowObservation]:
        observations: list[_ShadowObservation] = []
        for handle in sorted(self._registry.list_components(), key=lambda item: item.name):
            try:
                serving = handle.connector.get_serving_info()
                memory = handle.connector.get_memory_stats()
            except Exception:
                logger.debug("Shadow-price observation failed for %s", handle.name, exc_info=True)
                continue
            if not serving.is_active:
                continue

            budget = int(memory.total_bytes)
            if budget <= 0:
                continue
            # Budget unification: total_bytes IS the elastic budget (pool-only).
            # fixed_bytes = temp_mem + pinned (constant after startup).
            fixed_bytes = max(0, int(getattr(memory, "fixed_bytes", 0)))
            pinned_bytes = max(0, int(getattr(memory, "pinned_bytes", 0)))
            elastic_budget = budget  # total_bytes = elastic budget directly
            state = self._component_state.setdefault(handle.name, _ShadowComponentState())
            window = self._aggregate_window(handle.name)
            if window is not None:
                arrival_rate = window["arrival_rate"]
                throughput_rate = window["throughput_rate"]
                pending = window["pending_max"]
                latency_us = window["latency_us"]
                state.last_serving = serving
            else:
                rates = serving.compute_rates(state.last_serving) if state.last_serving else None
                state.last_serving = serving
                if rates is None:
                    arrival_rate = 0.0
                    throughput_rate = 0.0
                else:
                    arrival_rate = max(0.0, float(rates["arrival_rate_rps"]))
                    throughput_rate = max(0.0, float(rates["throughput_rps"]))
                pending = max(0, int(serving.pending_count))
                latency_us = max(0.0, float(getattr(serving, "last_batch_latency_us", 0)))

            # S5 fix: FCFS-scheduled backends (e.g. SGLang without session policy)
            # do not increment arrival_count, so arrival_rate collapses to 0 even
            # while the component is actively serving. That blinds the receiver-
            # demand signal and biases every transfer decision toward the other
            # component. Throughput is a lossless lower bound on demand (you cannot
            # complete more work than arrived), so recover arrival_rate from it when
            # arrivals are un-instrumented. When arrivals ARE counted, arrival_rate
            # >= throughput_rate in steady state, so this max() is a no-op.
            arrival_rate = max(arrival_rate, throughput_rate)

            beta = self._update_shadow_state(
                state=state,
                budget=elastic_budget,
                throughput_rate=throughput_rate,
                arrival_rate=arrival_rate,
                pending=int(pending),
            )
            used_bytes = max(0, int(memory.used_bytes))
            prealloc_bytes = max(0, int(getattr(memory, "prealloc_bytes", 0)))
            # Bug 2 fix: lower_bound is the strategy-side floor (min_guarantee).
            # `used + prealloc` is NOT a floor — the executor and component-side
            # scheduler will evict to converge below it, and we model that cost
            # via waiting/running eviction factors in _objective() rather than
            # refusing the move outright.
            lower_bound = int(handle.memory_config.min_guarantee or 0)
            upper_bound = int(handle.memory_config.max_limit)
            try:
                ceiling = int(handle.connector.get_expand_ceiling())
            except Exception:
                ceiling = upper_bound
            if ceiling > 0:
                upper_bound = min(upper_bound, ceiling)

            in_flight = max(0, int(getattr(serving, "in_flight_count", 0)))
            running = max(0, in_flight - int(pending))
            observations.append(
                _ShadowObservation(
                    handle=handle,
                    pending=int(pending),
                    budget_bytes=budget,
                    elastic_budget_bytes=elastic_budget,
                    fixed_bytes=fixed_bytes,
                    pinned_bytes=pinned_bytes,
                    used_bytes=used_bytes,
                    prealloc_bytes=prealloc_bytes,
                    lower_bound_bytes=lower_bound,
                    upper_bound_bytes=max(lower_bound, upper_bound),
                    arrival_rate=arrival_rate,
                    throughput_rate=throughput_rate,
                    latency_us=float(latency_us),
                    beta=beta,
                    in_flight=in_flight,
                    running=running,
                )
            )
        return observations

    def _update_shadow_state(
        self,
        state: _ShadowComponentState,
        budget: int,
        throughput_rate: float,
        arrival_rate: float,
        pending: int,
    ) -> float:
        state.samples += 1
        if state.samples == 1:
            state.mean_budget = float(budget)
            state.mean_throughput = float(throughput_rate)
        else:
            old_mean_budget = state.mean_budget
            old_mean_throughput = state.mean_throughput
            db = float(budget) - old_mean_budget
            state.mean_budget += db / state.samples
            dt = float(throughput_rate) - old_mean_throughput
            state.mean_throughput += dt / state.samples
            state.budget_var += db * (float(budget) - state.mean_budget)
            state.budget_throughput_cov += db * (
                float(throughput_rate) - state.mean_throughput
            )

        density_beta = (
            max(0.0, throughput_rate / float(budget)) if budget > 0 else 0.0
        )
        if state.samples >= 2 and state.budget_var > 0.0:
            covariance_beta = max(0.0, state.budget_throughput_cov / state.budget_var)
            beta = max(covariance_beta, density_beta)
        else:
            beta = density_beta

        state.last_arrival_rate = arrival_rate
        state.last_throughput_rate = throughput_rate
        state.last_beta = beta
        state.last_budget = int(budget)
        state.last_pending = int(pending)
        return beta

    def _traffic_is_stable(
        self,
        observations: list[_ShadowObservation],
        now_ts: float,
    ) -> bool:
        live_traffic = any(
            obs.pending > 0 or obs.arrival_rate > 0.0 or obs.throughput_rate > 0.0
            for obs in observations
        )
        if not live_traffic:
            self._traffic_active_since = None
            self._active_samples = 0
            self._ramp_limit_quanta = _SHADOW_PRICE_INITIAL_STEP_QUANTA
            self._settle_ticks_remaining = 0
            return False

        if self._traffic_active_since is None:
            self._traffic_active_since = now_ts
            self._active_samples = 1
            return False

        self._active_samples += 1
        return (
            now_ts - self._traffic_active_since >= _SHADOW_PRICE_COLD_START_WAIT_S
            and self._active_samples >= _SHADOW_PRICE_MIN_ACTIVE_SAMPLES
        )

    def _solve_transfer(
        self,
        first: _ShadowObservation,
        second: _ShadowObservation,
        n_min: int,
        n_max: int,
    ) -> tuple[int, float, float]:
        base_score = self._transfer_score(first, second, 0)
        if n_min > n_max:
            return 0, base_score, base_score

        best_n = 0
        best_score = base_score
        for n in range(n_min, n_max + 1):
            score = self._transfer_score(first, second, n)
            if score < best_score:
                best_score = score
                best_n = n
        return best_n, base_score, best_score

    def _n_policy_penalty(
        self,
        budgets: "list[int]",
        observations: "list[_ShadowObservation]",
        base_budgets: "list[int]",
    ) -> float:
        """Extra (non-objective) cost a strategy attaches to a candidate vector.

        Base strategies have none; ``cost-aware-gmm`` overrides this to add the
        movement cost that appears in its pairwise ``_transfer_score``.
        """
        return 0.0

    def _n_total_score(
        self,
        budgets: "list[int]",
        observations: "list[_ShadowObservation]",
        base_budgets: "list[int]",
    ) -> float:
        """Total score of a candidate budget vector: objective + policy penalty.

        The greedy auction minimizes this, so subclass cost policy (e.g.
        cost-aware movement cost) participates in the actual objective — the same
        way the pairwise path optimizes through ``_transfer_score``.
        """
        return sum(
            self._objective(observations[i], budgets[i])
            for i in range(len(budgets))
        ) + self._n_policy_penalty(budgets, observations, base_budgets)

    def _n_candidate_blocked(
        self,
        donor: _ShadowObservation,
        receiver: _ShadowObservation,
        budgets: "list[int]",
        base_budgets: "list[int]",
    ) -> bool:
        """Whether the one-quantum move ``donor -> receiver`` is forbidden.

        A per-candidate (donor + receiver) feasibility gate: base strategies
        forbid nothing except a receiver whose bottleneck evidence shows it is
        not GPU-memory-bound (AC-5: CPU/IO/NET-bound components are suppressed
        from receiving additional GPU memory).
        """
        caps = getattr(receiver.handle, "caps", None)
        if caps is not None:
            from .types import BottleneckClass
            if caps.bottleneck_class != BottleneckClass.GPU_MEM:
                return True
        # A component under an active tool-stall should not donate (its budget is
        # being held for the stalled tool's eventual resumption).
        if getattr(donor, "agent_signal_tool_stall", False):
            return True
        return False

    def _n_plan_guard(
        self,
        observations: "list[_ShadowObservation]",
        transfers: "list[_Transfer]",
        base_total: float,
        best_total: float,
    ) -> Dict[str, Any]:
        """Validate the final N plan before emitting a decision.

        Base strategies pass; subclasses override to apply action guards,
        receiver reserve, or direction regularization to the aggregate plan.
        """
        return {"blocked": False}

    def _compute_budget_accounting(
        self,
        elastic_observations: "list[_ShadowObservation]",
    ) -> Dict[str, int]:
        """Shared accounting for both pairwise and N paths.

        Returns a dict with `global_budget_bytes`, `atomic_reservation_bytes`,
        `fixed_reservation_bytes`, `elastic_pool_bytes`, and
        `elastic_min_guarantee_total`.
        """
        atomic_reservation_bytes = 0
        fixed_reservation_bytes = 0
        all_handles = self._registry.list_components()
        for h in all_handles:
            if h.caps.is_atomic:
                try:
                    stats = h.connector.get_memory_stats()
                    atomic_reservation_bytes += int(stats.total_bytes)
                except Exception:
                    atomic_reservation_bytes += int(h.memory_config.max_limit)
            else:
                try:
                    stats = h.connector.get_memory_stats()
                    fixed_reservation_bytes += int(stats.fixed_bytes)
                except Exception:
                    pass

        elastic_pool_bytes = sum(int(o.budget_bytes) for o in elastic_observations)
        elastic_min_guarantee_total = sum(
            int(o.handle.memory_config.min_guarantee or 0) for o in elastic_observations
        )

        if self._global_budget_bytes is not None:
            global_budget_bytes = int(self._global_budget_bytes)
        else:
            global_budget_bytes = elastic_pool_bytes + atomic_reservation_bytes + fixed_reservation_bytes

        return {
            "global_budget_bytes": global_budget_bytes,
            "atomic_reservation_bytes": atomic_reservation_bytes,
            "fixed_reservation_bytes": fixed_reservation_bytes,
            "elastic_pool_bytes": elastic_pool_bytes,
            "elastic_target_total_bytes": elastic_pool_bytes,
            "elastic_min_guarantee_total": elastic_min_guarantee_total,
        }

    def _budget_allows_evaluation(
        self,
        accounting: Dict[str, int],
        elastic_target_total: Optional[int] = None,
    ) -> bool:
        """Check whether the elastic pool allows evaluation or a target vector."""
        b_elastic = (
            accounting["global_budget_bytes"]
            - accounting["atomic_reservation_bytes"]
            - accounting["fixed_reservation_bytes"]
        )
        if b_elastic < accounting["elastic_min_guarantee_total"]:
            return False
        if elastic_target_total is not None:
            if (
                elastic_target_total
                + accounting["atomic_reservation_bytes"]
                + accounting["fixed_reservation_bytes"]
                > accounting["global_budget_bytes"]
            ):
                return False
        return True

    def _solve_transfer_n(
        self,
        observations: "list[_ShadowObservation]",
        max_moves: Optional[int] = None,
    ) -> "tuple[list[int], float, float, bool]":
        """Greedy quantum-auction over N elastic observations.

        At each step, evaluates every feasible ``(donor, receiver)`` one-quantum
        move by the change in ``_n_total_score`` (objective + strategy policy) and
        applies the most-improving move, subject to ``_n_candidate_blocked`` and
        each component's ``[lower_bound, upper_bound]``. Runs to no-regret unless a
        step cap fires. Only continuous elastic components may be passed in.

        Returns ``(target_budgets, base_total, best_total, step_capped)``.
        """
        for obs in observations:
            caps = getattr(obs.handle, "caps", None)
            if caps is not None and not caps.participates_in_elastic_transfer:
                raise ValueError(
                    f"non-elastic component '{obs.handle.name}' cannot enter the "
                    f"continuous byte-transfer solver"
                )

        q = self._quantum_bytes
        n = len(observations)
        base_budgets = [int(o.budget_bytes) for o in observations]
        lowers = [int(o.lower_bound_bytes) for o in observations]
        uppers = [int(o.upper_bound_bytes) for o in observations]
        budgets = list(base_budgets)

        base_total = self._n_total_score(budgets, observations, base_budgets)
        current = base_total
        if max_moves is None:
            feasible = sum(max(0, (uppers[i] - lowers[i]) // q) for i in range(n))
            max_moves = max(1, feasible)

        eps = 0.0
        moves = 0
        step_capped = False
        while True:
            if moves >= max_moves:
                step_capped = True
                break
            best_pair: Optional["tuple[int, int]"] = None
            best_score = current - eps
            for d in range(n):
                if budgets[d] - q < lowers[d]:
                    continue
                for r in range(n):
                    if r == d or budgets[r] + q > uppers[r]:
                        continue
                    if self._n_candidate_blocked(
                        observations[d], observations[r], budgets, base_budgets
                    ):
                        continue
                    budgets[d] -= q
                    budgets[r] += q
                    score = self._n_total_score(budgets, observations, base_budgets)
                    budgets[d] += q
                    budgets[r] -= q
                    if score < best_score:
                        best_score = score
                        best_pair = (d, r)
            if best_pair is None:
                break
            d, r = best_pair
            budgets[d] -= q
            budgets[r] += q
            current = best_score
            moves += 1

        best_total = current
        return budgets, base_total, best_total, step_capped

    def _plan_transfers(
        self,
        observations: "list[_ShadowObservation]",
        target_budgets: "list[int]",
    ) -> "list[_Transfer]":
        """Match donor released bytes to receiver requested bytes (conservation).

        Each donor's released bytes are consumed by at most one receiver segment
        at a time (no double-claimed slack); total shrink equals total grow
        because ``sum(deltas) == 0`` for a conserved auction.
        """
        deltas = [
            int(target_budgets[i]) - int(observations[i].budget_bytes)
            for i in range(len(observations))
        ]
        donors = [[i, -deltas[i]] for i in range(len(deltas)) if deltas[i] < 0]
        receivers = [[i, deltas[i]] for i in range(len(deltas)) if deltas[i] > 0]
        transfers: "list[_Transfer]" = []
        di = ri = 0
        while di < len(donors) and ri < len(receivers):
            d_idx, d_avail = donors[di]
            r_idx, r_need = receivers[ri]
            move = min(d_avail, r_need)
            if move > 0:
                transfers.append(
                    _Transfer(
                        shrink=observations[d_idx].handle,
                        expand=observations[r_idx].handle,
                        bytes=int(move),
                    )
                )
            donors[di][1] -= move
            receivers[ri][1] -= move
            if donors[di][1] == 0:
                di += 1
            if receivers[ri][1] == 0:
                ri += 1
        return transfers

    def _plan_allocation_ledger(
        self,
        observations: "Sequence[_ShadowObservation]",
        target_budgets: "Sequence[int]",
        current_reserve_bytes: int,
    ) -> "list[tuple[str, str, int]]":
        """Construct a byte-exact component/reserve funding ledger.

        Component donors fund component receivers first.  Any released remainder
        is credited to the global reserve; if receivers need more than current
        donors release, the difference is debited from the existing reserve.
        The method is read-only and does not imply an actuation order.
        """

        if len(observations) != len(target_budgets):
            raise ValueError("observation and target budget lengths differ")
        if current_reserve_bytes < 0:
            raise ValueError("current reserve must be nonnegative")
        deltas = [
            int(target_budgets[index]) - int(observation.budget_bytes)
            for index, observation in enumerate(observations)
        ]
        donors = [[index, -delta] for index, delta in enumerate(deltas) if delta < 0]
        receivers = [[index, delta] for index, delta in enumerate(deltas) if delta > 0]
        ledger: "list[tuple[str, str, int]]" = []

        donor_index = receiver_index = 0
        while donor_index < len(donors) and receiver_index < len(receivers):
            source_index, available = donors[donor_index]
            destination_index, needed = receivers[receiver_index]
            moved = min(available, needed)
            if moved > 0:
                ledger.append(
                    (
                        observations[source_index].handle.name,
                        observations[destination_index].handle.name,
                        int(moved),
                    )
                )
            donors[donor_index][1] -= moved
            receivers[receiver_index][1] -= moved
            if donors[donor_index][1] == 0:
                donor_index += 1
            if receivers[receiver_index][1] == 0:
                receiver_index += 1

        for source_index, available in donors:
            if available > 0:
                ledger.append(
                    (
                        observations[source_index].handle.name,
                        _RUNTIME_RESERVE_ACCOUNT,
                        int(available),
                    )
                )

        reserve_debit = 0
        for destination_index, needed in receivers:
            if needed > 0:
                reserve_debit += int(needed)
                ledger.append(
                    (
                        _RUNTIME_RESERVE_ACCOUNT,
                        observations[destination_index].handle.name,
                        int(needed),
                    )
                )
        if reserve_debit > current_reserve_bytes:
            raise ValueError("candidate expansion overdraws the elastic reserve")
        return ledger

    def _evaluate_n_component(
        self,
        observations: "list[_ShadowObservation]",
        now_ts: float,
    ) -> Optional[RuntimeScalingDecision]:
        """N (>2) elastic components: greedy quantum-auction allocation.

        Applies the same warmup/traffic/settle gates as the pairwise path, then
        runs the N-component auction and emits a multi-transfer decision whose
        primary pair mirrors the largest transfer for the single-pair executor.
        """
        if any(
            self._component_state[obs.handle.name].samples < 2
            for obs in observations
        ):
            return None
        if not self._traffic_is_stable(observations, now_ts):
            self._last_decision = self._decision_state(
                observations=observations, reason="traffic_warmup",
                base_score=None, raw_best_score=None, raw_best_n=0,
                limited_best_score=None, limited_best_n=0, step_cap_quanta=0,
            )
            return None
        if self._settle_ticks_remaining > 0:
            self._settle_ticks_remaining -= 1
            self._last_decision = self._decision_state(
                observations=observations, reason="settling_after_action",
                base_score=None, raw_best_score=None, raw_best_n=0,
                limited_best_score=None, limited_best_n=0, step_cap_quanta=0,
            )
            return None

        # Advance failed-donor cooldown timers (v1+) so a cooling-down donor is
        # not re-selected this tick; this is the pairwise path's behavior too.
        tick_cooldown = getattr(self, "_tick_failed_donor_cooldown", None)
        if callable(tick_cooldown):
            tick_cooldown()

        # Shared accounting for the elastic pool + atomic/fixed reservations.
        accounting = self._compute_budget_accounting(observations)
        if not self._budget_allows_evaluation(accounting):
            self._last_decision = self._decision_state(
                observations=observations, reason="elastic_pool_insufficient",
                base_score=None, raw_best_score=None, raw_best_n=0,
                limited_best_score=None, limited_best_n=0, step_cap_quanta=0,
            )
            return None

        budgets, base_total, best_total, step_capped = self._solve_transfer_n(
            observations,
            max_moves=max(1, self._ramp_limit_quanta),
        )

        # Enforce B_elastic constraint against the configured global budget.
        elastic_target_total = sum(int(b) for b in budgets)
        if not self._budget_allows_evaluation(accounting, elastic_target_total):
            self._last_decision = self._decision_state(
                observations=observations, reason="elastic_exceeds_global_budget",
                base_score=base_total, raw_best_score=best_total, raw_best_n=0,
                limited_best_score=best_total, limited_best_n=0, step_cap_quanta=0,
            )
            return None

        if best_total >= base_total:
            self._last_decision = self._decision_state(
                observations=observations, reason="no_objective_gain",
                base_score=base_total, raw_best_score=best_total, raw_best_n=0,
                limited_best_score=best_total, limited_best_n=0, step_cap_quanta=0,
            )
            return None

        transfers = self._plan_transfers(observations, budgets)
        if not transfers:
            return None
        primary = max(transfers, key=lambda t: t.bytes)
        # Final-plan validation: let the strategy suppress an N plan that its
        # pairwise path would block (action guard, receiver reserve, etc.).
        guard = self._n_plan_guard(observations, transfers, base_total, best_total)
        if guard.get("blocked"):
            self._last_decision = self._decision_state(
                observations=observations,
                reason=str(guard.get("blocked_reason") or "n_plan_guard"),
                base_score=base_total, raw_best_score=best_total, raw_best_n=0,
                limited_best_score=best_total, limited_best_n=0, step_cap_quanta=0,
            )
            return None
        # Evaluation is a proposal: it records only diagnostic state. Settle /
        # direction / cooldown state is advanced by on_action_result after the
        # executor reports the actual outcome.
        self._last_decision = self._decision_state(
            observations=observations, reason="solved_n_component",
            base_score=base_total, raw_best_score=best_total, raw_best_n=0,
            limited_best_score=best_total, limited_best_n=0, step_cap_quanta=0,
        )
        metadata = {
            "objective": "min_expected_one_step_queue_square",
            "n_components": len(observations),
            "base_objective": base_total,
            "best_objective": best_total,
            "objective_delta": base_total - best_total,
            "quantum_bytes": self._quantum_bytes,
            "step_capped": step_capped,
            "target_budgets": {
                observations[i].handle.name: int(budgets[i])
                for i in range(len(observations))
            },
            "transfer_bytes": {
                f"{t.shrink.name}->{t.expand.name}": int(t.bytes) for t in transfers
            },
            "atomic_reservation_bytes": int(accounting["atomic_reservation_bytes"]),
            "fixed_reservation_bytes": int(accounting["fixed_reservation_bytes"]),
            "elastic_pool_bytes": int(accounting["elastic_pool_bytes"]),
            "elastic_target_total_bytes": sum(int(b) for b in budgets),
            "global_budget_bytes": int(accounting["global_budget_bytes"]),
        }
        return RuntimeScalingDecision(
            strategy=self.name,
            shrink_target=primary.shrink,
            expand_target=primary.expand,
            requested_bytes=int(primary.bytes),
            direction=f"{primary.expand.name}_up",
            reason="shadow_price_n_component",
            metadata=metadata,
            transfers=tuple(transfers),
        )

    def _transfer_bounds(
        self,
        first: _ShadowObservation,
        second: _ShadowObservation,
    ) -> tuple[int, int]:
        q = self._quantum_bytes
        n_min = max(
            self._ceil_div(first.lower_bound_bytes - first.budget_bytes, q),
            self._ceil_div(second.budget_bytes - second.upper_bound_bytes, q),
        )
        n_max = min(
            self._floor_div(first.upper_bound_bytes - first.budget_bytes, q),
            self._floor_div(second.budget_bytes - second.lower_bound_bytes, q),
        )
        return n_min, n_max

    def _transfer_score(
        self,
        first: _ShadowObservation,
        second: _ShadowObservation,
        n: int,
    ) -> float:
        q = self._quantum_bytes
        return self._objective(first, first.budget_bytes + n * q) + self._objective(
            second, second.budget_bytes - n * q
        )

    def _objective(self, obs: _ShadowObservation, candidate_budget: int) -> float:
        horizon_s = self._check_interval_ms / 1000.0
        candidate_elastic = self._candidate_elastic_budget(obs, candidate_budget)
        delta_budget = float(candidate_elastic - self._observation_elastic_budget(obs))
        service_rate = max(0.0, obs.throughput_rate + obs.beta * delta_budget)
        eviction_penalty = self._eviction_penalty_requests(obs, candidate_budget)
        mean_queue = max(
            0.0,
            self._effective_pending(obs)
            + horizon_s * (obs.arrival_rate - service_rate)
            + eviction_penalty,
        )
        poisson_variance = (
            horizon_s * (obs.arrival_rate + service_rate) if mean_queue > 0.0 else 0.0
        )
        return mean_queue * mean_queue + poisson_variance

    @staticmethod
    def _observation_elastic_budget(obs: _ShadowObservation) -> int:
        # Budget unification: elastic_budget_bytes = total_bytes directly
        return int(obs.elastic_budget_bytes) if int(obs.elastic_budget_bytes) > 0 else int(obs.budget_bytes)

    @staticmethod
    def _candidate_elastic_budget(
        obs: _ShadowObservation, candidate_budget: int
    ) -> int:
        # Budget unification: candidate_budget IS elastic (pool-only).
        # No subtraction needed — fixed overhead is constant, not in budget.
        return max(0, int(candidate_budget))

    @classmethod
    def _eviction_penalty_requests(
        cls, obs: _ShadowObservation, candidate_budget: int
    ) -> float:
        """Request-equivalents penalty when the candidate budget evicts memory.

        When ``candidate_budget < used + prealloc`` the donor must drop some
        requests. Waiting requests are modeled as quick recoveries, while
        running requests are weighted more heavily because they lose active
        KV/progress. Eviction is assumed proportional to occupied overflow.
        Returns 0 when no eviction is implied.
        """
        occupied = obs.used_bytes + obs.prealloc_bytes
        candidate_elastic = cls._candidate_elastic_budget(obs, candidate_budget)
        if occupied <= 0 or candidate_elastic >= occupied:
            return 0.0
        overflow_share = float(occupied - candidate_elastic) / float(occupied)
        running = min(
            max(0, int(obs.in_flight)),
            max(0, int(obs.running) or int(obs.in_flight) - int(obs.pending)),
        )
        waiting = max(0, int(obs.in_flight) - running)
        return overflow_share * (
            _EVICTION_RECOVERY_FACTOR * float(waiting)
            + _RUNNING_EVICTION_FACTOR * float(running)
        )

    def _step_cap_quanta(
        self,
        raw_best_n: int,
        first: _ShadowObservation,
        second: _ShadowObservation,
    ) -> int:
        if raw_best_n == 0:
            return 0

        # Smooth halving for stress signals (replaces the binary `cap=1` clamp
        # that was forcing 0.25GB/tick during burst). Each independent stress
        # signal — direction flip OR donor backpressure — divides cap by 2,
        # preserving momentum gathered in `_ramp_limit_quanta` when the system
        # is calm and avoiding the 1↔16 yo-yo seen in 14-01.
        cap = self._ramp_limit_quanta
        direction = self._direction_for_delta(raw_best_n, first, second)
        if self._last_direction != direction:
            cap = max(_SHADOW_PRICE_INITIAL_STEP_QUANTA, cap // 2)

        donor = second if raw_best_n > 0 else first
        if self._donor_has_queue_pressure(donor):
            cap = max(_SHADOW_PRICE_INITIAL_STEP_QUANTA, cap // 2)

        return max(
            _SHADOW_PRICE_INITIAL_STEP_QUANTA,
            min(_SHADOW_PRICE_MAX_STEP_QUANTA, cap, abs(raw_best_n)),
        )

    def _donor_has_queue_pressure(self, obs: _ShadowObservation) -> bool:
        return obs.pending > 0 or obs.arrival_rate > obs.throughput_rate

    def _direction_for_delta(
        self,
        n: int,
        first: _ShadowObservation,
        second: _ShadowObservation,
    ) -> str:
        return f"{first.handle.name}_up" if n > 0 else f"{second.handle.name}_up"

    def _relative_objective_gain(self, base_score: float, best_score: float) -> float:
        return max(0.0, float(base_score) - float(best_score)) / max(
            1.0, abs(float(base_score))
        )

    def _effective_pending(self, obs: _ShadowObservation) -> float:
        latency_s = max(0.0, obs.latency_us) / 1_000_000.0
        return float(obs.pending) + max(0.0, obs.throughput_rate) * latency_s

    def _shadow_price(self, obs: _ShadowObservation) -> float:
        horizon_s = self._check_interval_ms / 1000.0
        mean_queue = max(
            0.0,
            self._effective_pending(obs)
            + horizon_s * (obs.arrival_rate - obs.throughput_rate),
        )
        return 2.0 * horizon_s * obs.beta * mean_queue

    def _component_metadata(self, obs: _ShadowObservation) -> Dict[str, Any]:
        return {
            "pending": obs.pending,
            "in_flight": obs.in_flight,
            "running": obs.running,
            "budget_bytes": obs.budget_bytes,
            "elastic_budget_bytes": obs.elastic_budget_bytes,
            "fixed_bytes": obs.fixed_bytes,
            "pinned_bytes": obs.pinned_bytes,
            "used_bytes": obs.used_bytes,
            "prealloc_bytes": obs.prealloc_bytes,
            "lower_bound_bytes": obs.lower_bound_bytes,
            "upper_bound_bytes": obs.upper_bound_bytes,
            "arrival_rate_rps": obs.arrival_rate,
            "throughput_rps": obs.throughput_rate,
            "latency_us": obs.latency_us,
            "effective_pending": self._effective_pending(obs),
            "service_beta_rps_per_byte": obs.beta,
            "shadow_price": self._shadow_price(obs),
        }

    def _decision_state(
        self,
        observations: list[_ShadowObservation],
        reason: str,
        base_score: Optional[float],
        raw_best_score: Optional[float],
        raw_best_n: int,
        limited_best_score: Optional[float],
        limited_best_n: int,
        step_cap_quanta: int,
    ) -> Dict[str, Any]:
        return {
            "reason": reason,
            "component_scores": {
                obs.handle.name: self._component_metadata(obs) for obs in observations
            },
            "base_objective": base_score,
            "raw_best_objective": raw_best_score,
            "best_objective": limited_best_score,
            "raw_best_quantum_delta": raw_best_n,
            "best_quantum_delta": limited_best_n,
            "step_cap_quanta": step_cap_quanta,
            "ramp_limit_quanta": self._ramp_limit_quanta,
            "relative_objective_gain": (
                None
                if base_score is None or limited_best_score is None
                else self._relative_objective_gain(base_score, limited_best_score)
            ),
            "traffic_active_since": self._traffic_active_since,
            "active_samples": self._active_samples,
            "settle_ticks_remaining": self._settle_ticks_remaining,
            "quantum_bytes": self._quantum_bytes,
        }

    @staticmethod
    def _ceil_div(value: int, divisor: int) -> int:
        return -((-int(value)) // int(divisor))

    @staticmethod
    def _floor_div(value: int, divisor: int) -> int:
        return int(value) // int(divisor)


ShadowPriceRuntimeScalingStrategyBackup = ShadowPriceRuntimeScalingStrategy


class ShadowPriceV1RuntimeScalingStrategy(ShadowPriceRuntimeScalingStrategy):
    """Clear-time shadow-price strategy with donor pressure protection."""

    name = "shadow-price-v1"

    def __init__(
        self,
        registry: ComponentRegistry,
        config: Optional[Dict[str, Any]] = None,
        resource_monitor: Optional[Any] = None,
        clock: Optional[Clock] = None,
    ):
        super().__init__(registry, config, resource_monitor=resource_monitor, clock=clock)
        self._failed_donor_cooldown: Dict[str, int] = {}

    def evaluate(self, now: Optional[float] = None) -> Optional[RuntimeScalingDecision]:
        with self._lock:
            now_ts = self._now(now)
            observations = self._observe_components()
            observations = [
                o for o in observations
                if getattr(o.handle, "caps", None) is None
                or o.handle.caps.participates_in_elastic_transfer
            ]
            if len(observations) < 2:
                self._traffic_active_since = None
                self._active_samples = 0
                self._ramp_limit_quanta = _SHADOW_PRICE_INITIAL_STEP_QUANTA
                return None

            # Shared budget accounting for pairwise and N paths.
            self._current_accounting = self._compute_budget_accounting(observations)
            if not self._budget_allows_evaluation(self._current_accounting):
                return None
            # Pairwise transfers are conserved, so the target total equals the
            # current elastic pool. Check it against the global budget now.
            if not self._budget_allows_evaluation(
                self._current_accounting,
                elastic_target_total=self._current_accounting["elastic_pool_bytes"],
            ):
                return None

            if len(observations) > 2:
                return self._evaluate_n_component(observations, now_ts)
            if any(
                self._component_state[obs.handle.name].samples < 2
                for obs in observations
            ):
                return None
            if not self._traffic_is_stable(observations, now_ts):
                self._last_decision = self._decision_state(
                    observations=observations,
                    reason="traffic_warmup",
                    base_score=None,
                    raw_best_score=None,
                    raw_best_n=0,
                    limited_best_score=None,
                    limited_best_n=0,
                    step_cap_quanta=0,
                )
                return None
            if self._settle_ticks_remaining > 0:
                self._settle_ticks_remaining -= 1
                self._last_decision = self._decision_state(
                    observations=observations,
                    reason="settling_after_action",
                    base_score=None,
                    raw_best_score=None,
                    raw_best_n=0,
                    limited_best_score=None,
                    limited_best_n=0,
                    step_cap_quanta=0,
                )
                return None
            self._tick_failed_donor_cooldown()

            first, second = observations
            n_min, n_max = self._transfer_bounds(first, second)
            raw_best_n, base_score, raw_best_score = self._solve_transfer(
                first, second, n_min, n_max
            )
            if raw_best_n == 0 or raw_best_score >= base_score:
                self._last_decision = self._decision_state(
                    observations=observations,
                    reason="no_objective_gain",
                    base_score=base_score,
                    raw_best_score=raw_best_score,
                    raw_best_n=raw_best_n,
                    limited_best_score=raw_best_score,
                    limited_best_n=raw_best_n,
                    step_cap_quanta=self._ramp_limit_quanta,
                )
                return None
            donor_guard = self._donor_guard_terms(raw_best_n, first, second)
            if donor_guard["blocked"]:
                self._last_decision = self._decision_state(
                    observations=observations,
                    reason=str(
                        donor_guard.get("blocked_reason")
                        or "donor_pressure_guard"
                    ),
                    base_score=base_score,
                    raw_best_score=raw_best_score,
                    raw_best_n=raw_best_n,
                    limited_best_score=raw_best_score,
                    limited_best_n=0,
                    step_cap_quanta=0,
                )
                self._last_decision["donor_guard"] = donor_guard
                return None

            step_cap_quanta = self._step_cap_quanta(raw_best_n, first, second)
            receiver_min_transfer_quanta = self._receiver_min_transfer_quanta(
                raw_best_n, first, second
            )
            receiver_min_transfer_quanta = max(
                _SHADOW_PRICE_INITIAL_STEP_QUANTA,
                int(receiver_min_transfer_quanta),
            )
            if step_cap_quanta < receiver_min_transfer_quanta:
                self._last_decision = self._decision_state(
                    observations=observations,
                    reason="receiver_min_transfer_infeasible",
                    base_score=base_score,
                    raw_best_score=raw_best_score,
                    raw_best_n=raw_best_n,
                    limited_best_score=base_score,
                    limited_best_n=0,
                    step_cap_quanta=step_cap_quanta,
                )
                self._last_decision[
                    "receiver_min_transfer_quanta"
                ] = receiver_min_transfer_quanta
                return None

            target_transfer_quanta = min(
                step_cap_quanta,
                max(abs(raw_best_n), receiver_min_transfer_quanta),
            )
            if raw_best_n > 0:
                limited_min = receiver_min_transfer_quanta
                limited_max = min(n_max, target_transfer_quanta)
            else:
                limited_min = max(n_min, -target_transfer_quanta)
                limited_max = -receiver_min_transfer_quanta
            if limited_min > limited_max:
                self._last_decision = self._decision_state(
                    observations=observations,
                    reason="receiver_min_transfer_infeasible",
                    base_score=base_score,
                    raw_best_score=raw_best_score,
                    raw_best_n=raw_best_n,
                    limited_best_score=base_score,
                    limited_best_n=0,
                    step_cap_quanta=step_cap_quanta,
                )
                self._last_decision[
                    "receiver_min_transfer_quanta"
                ] = receiver_min_transfer_quanta
                self._last_decision["limited_transfer_bounds"] = [
                    limited_min,
                    limited_max,
                ]
                return None

            best_n, _, best_score = self._solve_transfer(
                first, second, limited_min, limited_max
            )
            self._last_decision = self._decision_state(
                observations=observations,
                reason="solved",
                base_score=base_score,
                raw_best_score=raw_best_score,
                raw_best_n=raw_best_n,
                limited_best_score=best_score,
                limited_best_n=best_n,
                step_cap_quanta=step_cap_quanta,
            )
            self._last_decision[
                "receiver_min_transfer_quanta"
            ] = receiver_min_transfer_quanta
            self._last_decision["limited_transfer_bounds"] = [
                limited_min,
                limited_max,
            ]
            if best_n == 0 or best_score >= base_score:
                return None

            action_guard = self._action_guard_terms(
                first=first,
                second=second,
                best_n=best_n,
                base_score=base_score,
                best_score=best_score,
            )
            if self._last_decision is not None:
                self._last_decision["action_guard"] = action_guard
            if action_guard.get("blocked"):
                blocked_state = self._decision_state(
                    observations=observations,
                    reason=str(action_guard.get("blocked_reason") or "action_guard"),
                    base_score=base_score,
                    raw_best_score=raw_best_score,
                    raw_best_n=raw_best_n,
                    limited_best_score=base_score,
                    limited_best_n=0,
                    step_cap_quanta=step_cap_quanta,
                )
                blocked_state["guarded_best_objective"] = best_score
                blocked_state["guarded_best_quantum_delta"] = best_n
                blocked_state["action_guard"] = action_guard
                self._last_decision = blocked_state
                return None

            if best_n > 0:
                expand_target = first.handle
                shrink_target = second.handle
                expand_obs = first
                shrink_obs = second
                direction = f"{first.handle.name}_up"
            else:
                expand_target = second.handle
                shrink_target = first.handle
                expand_obs = second
                shrink_obs = first
                direction = f"{second.handle.name}_up"

            expand_caps = getattr(expand_target, "caps", None)
            if expand_caps is not None:
                from .types import BottleneckClass
                if expand_caps.bottleneck_class != BottleneckClass.GPU_MEM:
                    return None

            requested = abs(best_n) * self._quantum_bytes
            return RuntimeScalingDecision(
                strategy=self.name,
                shrink_target=shrink_target,
                expand_target=expand_target,
                requested_bytes=requested,
                direction=direction,
                reason=self._decision_reason(),
                metadata={
                    "objective": self._objective_name(),
                    "base_objective": base_score,
                    "best_objective": best_score,
                    "objective_delta": base_score - best_score,
                    "quantum_bytes": self._quantum_bytes,
                    "best_quantum_delta": best_n,
                    "raw_best_quantum_delta": raw_best_n,
                    "step_cap_quanta": step_cap_quanta,
                    "receiver_min_transfer_quanta": receiver_min_transfer_quanta,
                    "limited_transfer_bounds": [limited_min, limited_max],
                    "ramp_limit_quanta": self._ramp_limit_quanta,
                    "traffic_active_since": self._traffic_active_since,
                    "active_samples": self._active_samples,
                    "relative_objective_gain": self._relative_objective_gain(
                        base_score, best_score
                    ),
                    "expand_component": expand_target.name,
                    "shrink_component": shrink_target.name,
                    "expand_shadow_price": self._shadow_price(expand_obs),
                    "shrink_shadow_price": self._shadow_price(shrink_obs),
                    "pressure_guard": {
                        "expand_pressure": expand_obs.queue_pressure,
                        "shrink_pressure": shrink_obs.queue_pressure,
                        "shrink_pending": shrink_obs.pending,
                        "shrink_active_work": self._donor_has_active_work(shrink_obs),
                        "shrink_free_quanta": shrink_obs.free_quanta,
                        "active_donor_reserve_quanta": (
                            _SHADOW_PRICE_ACTIVE_DONOR_RESERVE_QUANTA
                        ),
                    },
                    "failed_donor_cooldown": dict(self._failed_donor_cooldown),
                    "action_guard": action_guard,
                    "component_scores": {
                        first.handle.name: self._component_metadata(first),
                        second.handle.name: self._component_metadata(second),
                    },
                    **self._extra_decision_metadata(first, second, best_n),
                    **(self._current_accounting if hasattr(self, "_current_accounting") else {}),
                },
            )

    def on_action_result(
        self,
        decision: RuntimeScalingDecision,
        result: RuntimeScalingResult,
        now: Optional[float] = None,
    ) -> None:
        super().on_action_result(decision, result, now)
        with self._lock:
            if result.success:
                self._failed_donor_cooldown.pop(decision.shrink_target.name, None)
                return
            if result.reason in {
                "shrink_timeout",
                "actual_budget_not_released",
                "pending_shrink",
                "pending_shrink_before_expand",
            }:
                self._failed_donor_cooldown[
                    decision.shrink_target.name
                ] = _SHADOW_PRICE_FAILED_DONOR_COOLDOWN_TICKS
                self._last_direction = decision.direction

    def reset_state(self) -> None:
        super().reset_state()
        with self._lock:
            self._failed_donor_cooldown = {}

    def get_config(self) -> Dict[str, Any]:
        return {
            "check_interval_ms": self._check_interval_ms,
            "budget_quantum_bytes": self._quantum_bytes,
            "cold_start_wait_s": _SHADOW_PRICE_COLD_START_WAIT_S,
            "max_step_quanta": _SHADOW_PRICE_MAX_STEP_QUANTA,
            "settle_ticks_after_action": self._settle_ticks_after_action,
            "pressure_model": "clear_time_seconds_rolling_relative_backlog_boost",
            "horizon_seconds": self._control_horizon_s(),
            "backlog_baseline_window_ms": _SHADOW_PRICE_BACKLOG_BASELINE_WINDOW_MS,
            "backlog_baseline_window_samples": self._backlog_baseline_window_samples(),
            "failed_donor_cooldown_ticks": _SHADOW_PRICE_FAILED_DONOR_COOLDOWN_TICKS,
            "active_donor_reserve_quanta": _SHADOW_PRICE_ACTIVE_DONOR_RESERVE_QUANTA,
            "legacy_backup_strategy": "shadow-price",
        }

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "last_adjustment_ts": self._last_adjustment_ts,
                "last_direction": self._last_direction,
                "last_applied_bytes": self._last_applied_bytes,
                "last_decision": self._last_decision,
                "traffic_active_since": self._traffic_active_since,
                "active_samples": self._active_samples,
                "ramp_limit_quanta": self._ramp_limit_quanta,
                "settle_ticks_remaining": self._settle_ticks_remaining,
                "failed_donor_cooldown": dict(self._failed_donor_cooldown),
                "components": {
                    name: {
                        "samples": state.samples,
                        "last_arrival_rate": state.last_arrival_rate,
                        "last_throughput_rate": state.last_throughput_rate,
                        "last_service_rate": state.last_service_rate,
                        "mean_service_rate": state.mean_service_rate,
                        "last_service_rate_imputed": state.last_service_rate_imputed,
                        "last_service_rate_confidence": state.last_service_rate_confidence,
                        "last_beta": state.last_beta,
                        "last_budget": state.last_budget,
                        "last_pending": state.last_pending,
                        "last_in_flight": state.last_in_flight,
                        "last_running": state.last_running,
                        "rolling_active_backlog_samples": len(
                            state.active_backlog_window
                        ),
                        "last_baseline_backlog": state.last_baseline_backlog,
                        "last_queue_pressure": state.last_queue_pressure,
                        "last_clear_time_s": state.last_clear_time_s,
                        "last_relative_backlog": state.last_relative_backlog,
                        "last_memory_scarcity": state.last_memory_scarcity,
                        "last_tail_queue_pressure": state.last_tail_queue_pressure,
                        "last_tail_relative_backlog": state.last_tail_relative_backlog,
                        "mean_pressure_elasticity": state.mean_pressure_elasticity,
                        "mean_pressure_expand_elasticity": (
                            state.mean_pressure_expand_elasticity
                        ),
                        "mean_pressure_shrink_elasticity": (
                            state.mean_pressure_shrink_elasticity
                        ),
                    }
                    for name, state in self._component_state.items()
                },
            }

    def _observe_components(self) -> list[_ShadowObservation]:
        observations: list[_ShadowObservation] = []
        for handle in sorted(self._registry.list_components(), key=lambda item: item.name):
            try:
                serving = handle.connector.get_serving_info()
                memory = handle.connector.get_memory_stats()
            except Exception:
                logger.debug(
                    "Shadow-price-v1 observation failed for %s",
                    handle.name,
                    exc_info=True,
                )
                continue
            if not serving.is_active:
                continue

            budget = int(memory.total_bytes)
            if budget <= 0:
                continue
            # Budget unification: total_bytes IS the elastic budget (pool-only).
            # fixed_bytes = temp_mem + pinned (constant after startup).
            fixed_bytes = max(0, int(getattr(memory, "fixed_bytes", 0)))
            pinned_bytes = max(0, int(getattr(memory, "pinned_bytes", 0)))
            elastic_budget = budget  # total_bytes = elastic budget directly
            state = self._component_state.setdefault(handle.name, _ShadowComponentState())
            window = self._aggregate_window(handle.name)
            if window is not None:
                arrival_rate = window["arrival_rate"]
                throughput_rate = window["throughput_rate"]
                pending = int(window["pending_max"])
                in_flight = int(window["in_flight_max"])
                latency_us = window["latency_us"]
                state.last_serving = serving
            else:
                rates = serving.compute_rates(state.last_serving) if state.last_serving else None
                state.last_serving = serving
                if rates is None:
                    arrival_rate = 0.0
                    throughput_rate = 0.0
                else:
                    arrival_rate = max(0.0, float(rates["arrival_rate_rps"]))
                    throughput_rate = max(0.0, float(rates["throughput_rps"]))
                pending = max(0, int(serving.pending_count))
                in_flight = max(0, int(getattr(serving, "in_flight_count", 0)))
                latency_us = max(0.0, float(getattr(serving, "last_batch_latency_us", 0)))

            used_bytes = max(0, int(memory.used_bytes))
            prealloc_bytes = max(0, int(getattr(memory, "prealloc_bytes", 0)))
            # Bug 2 fix (mirrors V0): treat min_guarantee as the only hard
            # floor; eviction below used+prealloc is allowed and modelled by
            # _eviction_penalty_requests in the objective.
            lower_bound = int(handle.memory_config.min_guarantee or 0)
            upper_bound = int(handle.memory_config.max_limit)
            try:
                ceiling = int(handle.connector.get_expand_ceiling())
            except Exception:
                ceiling = upper_bound
            if ceiling > 0:
                upper_bound = min(upper_bound, ceiling)

            running = max(0, in_flight - pending)
            metrics = self._update_shadow_v1_state(
                state=state,
                budget=elastic_budget,
                lower_bound=max(0, lower_bound - fixed_bytes),
                arrival_rate=arrival_rate,
                throughput_rate=throughput_rate,
                pending=pending,
                in_flight=in_flight,
                running=running,
                latency_us=latency_us,
            )

            observations.append(
                _ShadowObservation(
                    handle=handle,
                    pending=pending,
                    budget_bytes=budget,
                    elastic_budget_bytes=elastic_budget,
                    fixed_bytes=fixed_bytes,
                    pinned_bytes=pinned_bytes,
                    used_bytes=used_bytes,
                    prealloc_bytes=prealloc_bytes,
                    lower_bound_bytes=lower_bound,
                    upper_bound_bytes=max(lower_bound, upper_bound),
                    arrival_rate=arrival_rate,
                    throughput_rate=throughput_rate,
                    latency_us=latency_us,
                    beta=float(metrics["throughput_beta"]),
                    in_flight=in_flight,
                    running=running,
                    service_rate=float(metrics["service_rate"]),
                    service_rate_imputed=bool(metrics["service_rate_imputed"]),
                    service_rate_confidence=float(metrics["service_rate_confidence"]),
                    queue_backlog=float(metrics["queue_backlog"]),
                    baseline_backlog=float(metrics["baseline_backlog"]),
                    free_quanta=float(metrics["free_quanta"]),
                    serving_pressure=float(metrics["serving_pressure"]),
                    memory_pressure=float(metrics["memory_pressure"]),
                    queue_pressure=float(metrics["queue_pressure"]),
                    clear_time_s=float(metrics["clear_time_s"]),
                    relative_backlog=float(metrics["relative_backlog"]),
                    tail_backlog=float(metrics["tail_backlog"]),
                    tail_clear_time_s=float(metrics["tail_clear_time_s"]),
                    tail_relative_backlog=float(metrics["tail_relative_backlog"]),
                    tail_queue_pressure=float(metrics["tail_queue_pressure"]),
                    memory_scarcity=float(metrics["memory_scarcity"]),
                    budget_value_per_quantum=float(metrics["budget_value_per_quantum"]),
                    shrink_cost_per_quantum=float(metrics["shrink_cost_per_quantum"]),
                    pressure_elasticity_per_byte=float(
                        metrics["pressure_elasticity_per_byte"]
                    ),
                    expand_pressure_elasticity_per_byte=float(
                        metrics["expand_pressure_elasticity_per_byte"]
                    ),
                    shrink_pressure_elasticity_per_byte=float(
                        metrics["shrink_pressure_elasticity_per_byte"]
                    ),
                )
            )
        return observations

    def _update_shadow_v1_state(
        self,
        state: _ShadowComponentState,
        budget: int,
        lower_bound: int,
        arrival_rate: float,
        throughput_rate: float,
        pending: int,
        in_flight: int,
        running: int,
        latency_us: float,
    ) -> Dict[str, float]:
        state.samples += 1
        if state.samples == 1:
            state.mean_budget = float(budget)
            state.mean_throughput = float(throughput_rate)
        else:
            old_mean_budget = state.mean_budget
            old_mean_throughput = state.mean_throughput
            db = float(budget) - old_mean_budget
            state.mean_budget += db / state.samples
            dt = float(throughput_rate) - old_mean_throughput
            state.mean_throughput += dt / state.samples
            state.budget_var += db * (float(budget) - state.mean_budget)
            state.budget_throughput_cov += db * (
                float(throughput_rate) - state.mean_throughput
            )

        density_beta = (
            max(0.0, throughput_rate / float(budget)) if budget > 0 else 0.0
        )
        if state.samples >= 2 and state.budget_var > 0.0:
            covariance_beta = max(0.0, state.budget_throughput_cov / state.budget_var)
            throughput_beta = max(covariance_beta, density_beta)
        else:
            throughput_beta = density_beta

        if throughput_rate > 0.0:
            state.service_rate_samples += 1
            state.mean_service_rate += (
                throughput_rate - state.mean_service_rate
            ) / state.service_rate_samples

        base_backlog = max(float(pending), float(in_flight))
        horizon_s = self._control_horizon_s()
        has_live_work = (
            base_backlog > 0.0
            or arrival_rate > 0.0
            or throughput_rate > 0.0
            or running > 0
        )

        latency_s = max(0.0, latency_us) / 1_000_000.0
        running_capacity = 0.0
        if running > 0 and latency_s > 0.0 and state.mean_service_rate > 0.0:
            running_capacity = min(float(running) / latency_s, state.mean_service_rate)
        service_prior = state.mean_service_rate if has_live_work else 0.0
        observed_service_rate = max(throughput_rate, running_capacity, service_prior)
        service_rate_imputed = False
        if observed_service_rate > 1e-9:
            service_rate = observed_service_rate
            if throughput_rate > 0.0:
                service_rate_confidence = 1.0
            else:
                service_rate_confidence = min(
                    1.0, max(0.25, state.service_rate_samples / 3.0)
                )
        elif has_live_work:
            # A short control window with arrivals but no completions is a
            # right-censored service observation, not evidence that service is
            # effectively zero. Use a neutral busy-period prior so cold-start
            # pressure grows with backlog instead of exploding via a 1e-9
            # denominator.
            service_rate = self._cold_start_service_rate_floor(
                arrival_rate=arrival_rate,
                base_backlog=base_backlog,
                running=running,
                horizon_s=horizon_s,
            )
            service_rate_imputed = True
            service_rate_confidence = 0.25
        else:
            service_rate = 1e-9
            service_rate_confidence = 0.0

        queue_backlog = base_backlog + horizon_s * max(0.0, arrival_rate - service_rate)
        baseline_backlog = self._rolling_backlog_baseline(
            state,
            fallback=max(1.0, base_backlog),
        )
        relative_backlog = queue_backlog / max(1.0, baseline_backlog)
        clear_time_s = queue_backlog / service_rate
        pressure_boost = self._relative_backlog_boost(relative_backlog)
        serving_pressure = clear_time_s * pressure_boost
        free_quanta = max(
            0.0,
            float(budget - lower_bound) / float(max(1, self._quantum_bytes)),
        )
        memory_scarcity = 1.0 / (1.0 + free_quanta)
        memory_pressure = self._memory_pressure(
            memory_scarcity=memory_scarcity,
            queue_backlog=queue_backlog,
            arrival_rate=arrival_rate,
            throughput_rate=throughput_rate,
            running=running,
        )
        queue_pressure = serving_pressure + memory_pressure

        if has_live_work:
            state.active_backlog_window.append(float(queue_backlog))
            self._trim_backlog_window(state)
            tail_backlog = self._rolling_backlog_quantile(
                state,
                quantile=self._tail_observation_quantile(),
                fallback=queue_backlog,
            )
            tail_relative_backlog = tail_backlog / max(1.0, baseline_backlog)
            tail_clear_time_s = tail_backlog / service_rate
            tail_pressure_boost = self._relative_backlog_boost(tail_relative_backlog)
            tail_memory_multiplier = math.sqrt(
                max(1.0, tail_relative_backlog) / max(1.0, relative_backlog)
            )
            tail_queue_pressure = (
                tail_clear_time_s * tail_pressure_boost
                + memory_pressure * min(4.0, max(1.0, tail_memory_multiplier))
            )
        else:
            tail_backlog = 0.0
            tail_relative_backlog = 0.0
            tail_clear_time_s = 0.0
            tail_queue_pressure = 0.0

        if state.last_budget > 0 and state.last_queue_pressure >= 0.0:
            db = float(budget - state.last_budget)
            if db != 0.0:
                sample = -(queue_pressure - state.last_queue_pressure) / db
                if sample > 0.0 and math.isfinite(sample):
                    state.pressure_elasticity_samples += 1
                    state.mean_pressure_elasticity += (
                        sample - state.mean_pressure_elasticity
                    ) / state.pressure_elasticity_samples
                    if db > 0.0:
                        state.pressure_expand_elasticity_samples += 1
                        state.mean_pressure_expand_elasticity += (
                            sample - state.mean_pressure_expand_elasticity
                        ) / state.pressure_expand_elasticity_samples
                    else:
                        state.pressure_shrink_elasticity_samples += 1
                        state.mean_pressure_shrink_elasticity += (
                            sample - state.mean_pressure_shrink_elasticity
                        ) / state.pressure_shrink_elasticity_samples

        learned_expand_value = (
            state.mean_pressure_expand_elasticity * float(self._quantum_bytes)
        )
        learned_shrink_cost = (
            state.mean_pressure_shrink_elasticity * float(self._quantum_bytes)
        )
        baseline_pressure = max(queue_pressure, tail_queue_pressure)
        baseline_value = baseline_pressure / max(1.0, free_quanta + 1.0)
        budget_value_per_quantum = max(0.0, learned_expand_value, baseline_value)
        shrink_cost_per_quantum = max(
            queue_pressure / max(1.0, free_quanta),
            learned_shrink_cost,
        )

        state.last_arrival_rate = arrival_rate
        state.last_throughput_rate = throughput_rate
        state.last_service_rate = float(service_rate)
        state.last_service_rate_imputed = bool(service_rate_imputed)
        state.last_service_rate_confidence = float(service_rate_confidence)
        state.last_beta = throughput_beta
        state.last_budget = int(budget)
        state.last_pending = int(pending)
        state.last_queue_pressure = float(queue_pressure)
        state.last_clear_time_s = float(clear_time_s)
        state.last_relative_backlog = float(relative_backlog)
        state.last_baseline_backlog = float(baseline_backlog)
        state.last_memory_scarcity = float(memory_scarcity)
        state.last_tail_queue_pressure = float(tail_queue_pressure)
        state.last_tail_relative_backlog = float(tail_relative_backlog)
        state.last_in_flight = int(in_flight)
        state.last_running = int(running)

        return {
            "throughput_beta": throughput_beta,
            "service_rate": service_rate,
            "service_rate_imputed": service_rate_imputed,
            "service_rate_confidence": service_rate_confidence,
            "queue_backlog": queue_backlog,
            "baseline_backlog": baseline_backlog,
            "free_quanta": free_quanta,
            "pressure_boost": pressure_boost,
            "serving_pressure": serving_pressure,
            "memory_pressure": memory_pressure,
            "queue_pressure": queue_pressure,
            "clear_time_s": clear_time_s,
            "relative_backlog": relative_backlog,
            "tail_backlog": tail_backlog,
            "tail_clear_time_s": tail_clear_time_s,
            "tail_relative_backlog": tail_relative_backlog,
            "tail_queue_pressure": tail_queue_pressure,
            "memory_scarcity": memory_scarcity,
            "budget_value_per_quantum": budget_value_per_quantum,
            "shrink_cost_per_quantum": shrink_cost_per_quantum,
            "pressure_elasticity_per_byte": state.mean_pressure_elasticity,
            "expand_pressure_elasticity_per_byte": (
                state.mean_pressure_expand_elasticity
            ),
            "shrink_pressure_elasticity_per_byte": (
                state.mean_pressure_shrink_elasticity
            ),
        }

    def _rolling_backlog_baseline(
        self,
        state: _ShadowComponentState,
        fallback: float,
    ) -> float:
        if not state.active_backlog_window:
            return float(fallback)
        ordered = sorted(state.active_backlog_window)
        mid = len(ordered) // 2
        if len(ordered) % 2:
            return max(1.0, float(ordered[mid]))
        return max(1.0, float(ordered[mid - 1] + ordered[mid]) / 2.0)

    def _tail_observation_quantile(self) -> float:
        return 0.90

    def _rolling_backlog_quantile(
        self,
        state: _ShadowComponentState,
        quantile: float,
        fallback: float,
    ) -> float:
        if not state.active_backlog_window:
            return max(0.0, float(fallback))
        ordered = sorted(float(value) for value in state.active_backlog_window)
        if len(ordered) == 1:
            return max(0.0, ordered[0])
        q = min(0.999, max(0.0, float(quantile)))
        pos = q * float(len(ordered) - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return max(0.0, ordered[lo])
        weight = pos - float(lo)
        return max(0.0, ordered[lo] * (1.0 - weight) + ordered[hi] * weight)

    def _trim_backlog_window(self, state: _ShadowComponentState) -> None:
        limit = self._backlog_baseline_window_samples()
        while len(state.active_backlog_window) > limit:
            state.active_backlog_window.popleft()

    def _backlog_baseline_window_samples(self) -> int:
        return max(
            _SHADOW_PRICE_MIN_BACKLOG_BASELINE_SAMPLES,
            int(
                math.ceil(
                    _SHADOW_PRICE_BACKLOG_BASELINE_WINDOW_MS
                    / float(max(1, self._check_interval_ms))
                )
            ),
        )

    def _relative_backlog_boost(self, relative_backlog: float) -> float:
        return 1.0 + math.log1p(max(0.0, float(relative_backlog) - 1.0))

    def _cold_start_service_rate_floor(
        self,
        arrival_rate: float,
        base_backlog: float,
        running: int,
        horizon_s: float,
    ) -> float:
        candidates = []
        if arrival_rate > 0.0:
            candidates.append(float(arrival_rate))
        horizon = max(1e-3, float(horizon_s))
        if base_backlog > 0.0:
            candidates.append(float(base_backlog) / horizon)
        if running > 0:
            candidates.append(float(running) / horizon)
        return max(1e-9, max(candidates) if candidates else 1.0)

    def _memory_pressure(
        self,
        memory_scarcity: float,
        queue_backlog: float,
        arrival_rate: float,
        throughput_rate: float,
        running: int,
    ) -> float:
        has_live_work = (
            queue_backlog > 0.0
            or arrival_rate > 0.0
            or throughput_rate > 0.0
            or running > 0
        )
        if not has_live_work:
            return 0.0
        return self._control_horizon_s() * max(0.0, float(memory_scarcity))

    def _control_horizon_s(self) -> float:
        return (self._check_interval_ms / 1000.0) * (
            1.0 + float(_SHADOW_PRICE_SETTLE_TICKS_AFTER_ACTION)
        )

    def _objective(self, obs: _ShadowObservation, candidate_budget: int) -> float:
        if candidate_budget < obs.lower_bound_bytes:
            return float("inf")
        if candidate_budget > obs.upper_bound_bytes:
            return float("inf")
        delta_q = float(
            self._candidate_elastic_budget(obs, candidate_budget)
            - self._observation_elastic_budget(obs)
        ) / float(
            max(1, self._quantum_bytes)
        )
        if delta_q >= 0.0:
            pressure = max(
                0.0,
                obs.queue_pressure - delta_q * obs.budget_value_per_quantum,
            )
        else:
            pressure = obs.queue_pressure + (-delta_q) * obs.shrink_cost_per_quantum

        service_rate = max(obs.service_rate, 1e-9)
        # Eviction penalty (Bug 2 companion): when the candidate would shrink
        # below used+prealloc, the donor evicts in-flight requests. Express the
        # cost as added clear-time seconds so it sums into `pressure` (which
        # already lives in clear-time-seconds units).
        eviction_requests = self._eviction_penalty_requests(obs, candidate_budget)
        if eviction_requests > 0.0:
            pressure = pressure + eviction_requests / service_rate

        variance_backlog = self._control_horizon_s() * (
            max(0.0, obs.arrival_rate) + service_rate
        )
        variance_seconds = variance_backlog / (service_rate * service_rate)
        return pressure * pressure + variance_seconds * math.log1p(
            max(0.0, obs.relative_backlog)
        )

    def _transfer_bounds(
        self,
        first: _ShadowObservation,
        second: _ShadowObservation,
    ) -> tuple[int, int]:
        n_min, n_max = super()._transfer_bounds(first, second)
        if self._failed_donor_cooldown.get(first.handle.name, 0) > 0:
            n_min = max(n_min, 0)
        if self._failed_donor_cooldown.get(second.handle.name, 0) > 0:
            n_max = min(n_max, 0)
        return n_min, n_max

    def _step_cap_quanta(
        self,
        raw_best_n: int,
        first: _ShadowObservation,
        second: _ShadowObservation,
    ) -> int:
        if raw_best_n == 0:
            return 0

        # Same smooth halving as V0; replaces the previous binary
        # BUSY_DONOR_STEP_QUANTA clamp + sqrt(MAX) reset. Each stress signal
        # halves cap; concurrent signals stack multiplicatively (≤ 1/4 reduction
        # in the worst case).
        cap = self._ramp_limit_quanta
        direction = self._direction_for_delta(raw_best_n, first, second)
        if self._last_direction != direction:
            cap = max(_SHADOW_PRICE_INITIAL_STEP_QUANTA, cap // 2)

        donor = second if raw_best_n > 0 else first
        if self._donor_has_active_work(donor):
            cap = max(_SHADOW_PRICE_INITIAL_STEP_QUANTA, cap // 2)

        return max(
            _SHADOW_PRICE_INITIAL_STEP_QUANTA,
            min(_SHADOW_PRICE_MAX_STEP_QUANTA, cap, abs(raw_best_n)),
        )

    def _tick_failed_donor_cooldown(self) -> None:
        expired = []
        for name, ticks in self._failed_donor_cooldown.items():
            remaining = int(ticks) - 1
            if remaining <= 0:
                expired.append(name)
            else:
                self._failed_donor_cooldown[name] = remaining
        for name in expired:
            self._failed_donor_cooldown.pop(name, None)

    def _n_candidate_blocked(self, donor, receiver, budgets, base_budgets) -> bool:
        """v1: base bottleneck check + cooldown + donor guard."""
        if super()._n_candidate_blocked(donor, receiver, budgets, base_budgets):
            return True
        if self._failed_donor_cooldown.get(donor.handle.name, 0) > 0:
            return True
        if self._donor_guard_terms(1, receiver, donor).get("blocked"):
            return True
        return False

    def _n_plan_guard(self, observations, transfers, base_total, best_total):
        """v1: apply the pairwise action guard to EVERY donor->receiver edge."""
        if not transfers:
            return {"blocked": False}
        obs_by_name = {o.handle.name: o for o in observations}
        for t in transfers:
            donor_obs = obs_by_name.get(t.shrink.name)
            receiver_obs = obs_by_name.get(t.expand.name)
            if donor_obs is None or receiver_obs is None:
                continue
            best_n = t.bytes // max(1, self._quantum_bytes)
            guard = self._action_guard_terms(
                first=receiver_obs, second=donor_obs,
                best_n=best_n, base_score=base_total, best_score=best_total,
            )
            if guard.get("blocked"):
                return guard
        return {"blocked": False}

    def _donor_has_active_work(self, obs: _ShadowObservation) -> bool:
        return (
            obs.pending > 0
            or obs.in_flight > 0
            or obs.running > 0
            or obs.arrival_rate > obs.throughput_rate
        )

    def _donor_is_protected(self, obs: _ShadowObservation) -> bool:
        if obs.pending > 0:
            return True
        return (
            self._donor_has_active_work(obs)
            and obs.free_quanta <= float(_SHADOW_PRICE_ACTIVE_DONOR_RESERVE_QUANTA)
        )

    def _donor_guard_terms(
        self,
        n: int,
        first: _ShadowObservation,
        second: _ShadowObservation,
    ) -> Dict[str, Any]:
        if n > 0:
            receiver = first
            donor = second
        else:
            receiver = second
            donor = first

        donor_protected = self._donor_is_protected(donor)
        queue_pressure_allows = (
            receiver.queue_pressure + 1e-9 >= donor.queue_pressure
        )
        blocked_reason = None
        if donor_protected:
            blocked_reason = "donor_protected"
        elif not queue_pressure_allows:
            blocked_reason = "donor_pressure_guard"

        return {
            "enabled": True,
            "blocked": blocked_reason is not None,
            "blocked_reason": blocked_reason,
            "receiver_component": receiver.handle.name,
            "donor_component": donor.handle.name,
            "transfer_direction_quanta": int(n),
            "donor_protected": donor_protected,
            "queue_pressure_allows": queue_pressure_allows,
            "receiver_queue_pressure": receiver.queue_pressure,
            "donor_queue_pressure": donor.queue_pressure,
            "receiver_tail_queue_pressure": receiver.tail_queue_pressure,
            "donor_tail_queue_pressure": donor.tail_queue_pressure,
        }

    def _donor_guard_allows(
        self,
        n: int,
        first: _ShadowObservation,
        second: _ShadowObservation,
    ) -> bool:
        return not self._donor_guard_terms(n, first, second)["blocked"]

    def _effective_pending(self, obs: _ShadowObservation) -> float:
        return obs.queue_backlog

    def _shadow_price(self, obs: _ShadowObservation) -> float:
        return (
            2.0
            * max(0.0, obs.queue_pressure)
            * max(0.0, obs.budget_value_per_quantum)
            / float(max(1, self._quantum_bytes))
        )

    def _component_metadata(self, obs: _ShadowObservation) -> Dict[str, Any]:
        return {
            "pending": obs.pending,
            "in_flight": obs.in_flight,
            "running": obs.running,
            "budget_bytes": obs.budget_bytes,
            "elastic_budget_bytes": obs.elastic_budget_bytes,
            "fixed_bytes": obs.fixed_bytes,
            "pinned_bytes": obs.pinned_bytes,
            "used_bytes": obs.used_bytes,
            "prealloc_bytes": obs.prealloc_bytes,
            "lower_bound_bytes": obs.lower_bound_bytes,
            "upper_bound_bytes": obs.upper_bound_bytes,
            "arrival_rate_rps": obs.arrival_rate,
            "throughput_rps": obs.throughput_rate,
            "latency_us": obs.latency_us,
            "service_rate_rps": obs.service_rate,
            "service_rate_imputed": obs.service_rate_imputed,
            "service_rate_confidence": obs.service_rate_confidence,
            "queue_backlog": obs.queue_backlog,
            "effective_pending": obs.queue_backlog,
            "baseline_backlog": obs.baseline_backlog,
            "free_quanta": obs.free_quanta,
            "clear_time_s": obs.clear_time_s,
            "relative_backlog": obs.relative_backlog,
            "tail_backlog": obs.tail_backlog,
            "tail_clear_time_s": obs.tail_clear_time_s,
            "tail_relative_backlog": obs.tail_relative_backlog,
            "tail_queue_pressure": obs.tail_queue_pressure,
            "pressure_boost": self._relative_backlog_boost(obs.relative_backlog),
            "serving_pressure": obs.serving_pressure,
            "memory_pressure": obs.memory_pressure,
            "queue_pressure": obs.queue_pressure,
            "memory_scarcity": obs.memory_scarcity,
            "budget_value_per_quantum": obs.budget_value_per_quantum,
            "shrink_cost_per_quantum": obs.shrink_cost_per_quantum,
            "pressure_elasticity_per_byte": obs.pressure_elasticity_per_byte,
            "expand_pressure_elasticity_per_byte": (
                obs.expand_pressure_elasticity_per_byte
            ),
            "shrink_pressure_elasticity_per_byte": (
                obs.shrink_pressure_elasticity_per_byte
            ),
            "shadow_price": self._shadow_price(obs),
        }

    def _decision_reason(self) -> str:
        return "shadow_price_v1_objective"

    def _objective_name(self) -> str:
        return "min_expected_clear_time_pressure_square"

    def _extra_decision_metadata(
        self,
        first: _ShadowObservation,
        second: _ShadowObservation,
        best_n: int,
    ) -> Dict[str, Any]:
        return {}

    def _receiver_min_transfer_quanta(
        self,
        raw_best_n: int,
        first: _ShadowObservation,
        second: _ShadowObservation,
    ) -> int:
        return _SHADOW_PRICE_INITIAL_STEP_QUANTA

    def _action_guard_terms(
        self,
        first: _ShadowObservation,
        second: _ShadowObservation,
        best_n: float,
        base_score: float,
        best_score: float,
    ) -> Dict[str, Any]:
        return {
            "enabled": False,
            "blocked": False,
            "blocked_reason": None,
        }


class CostAwareGMMRuntimeScalingStrategy(ShadowPriceV1RuntimeScalingStrategy):
    """Cost-aware GMM runtime strategy with explicit scaling costs.

    The strategy keeps the shadow-price-v1 pressure model and solves the same
    one-dimensional transfer problem, but it minimizes mean pressure, tail
    pressure risk, and movement cost:

        Phi_mean(b) + eta * Phi_tail(b)
        + a_i [delta_i]_+ + s_i [-delta_i]_+
        + 0.5 * kappa_i * delta_i^2
        + I[direction flip] * switching_deadband

    ``Phi_tail`` is a rolling-quantile/CVaR-style penalty for P90 backlog
    pressure above the mean-pressure safety band. Non-zero costs create a
    formal movement deadband: pressure improvement must exceed the donor shrink
    cost, receiver expansion cost, and quadratic move cost before rebalancing.
    Directional regularization adds the online-control switching cost that is
    missing from a myopic one-step optimizer: a near-tie reversal must beat a
    relative objective deadband, and the deadband is stronger inside the dwell
    window after the last accepted move.
    """

    name = "cost-aware-gmm"

    def __init__(
        self,
        registry: ComponentRegistry,
        config: Optional[Dict[str, Any]] = None,
        resource_monitor: Optional[Any] = None,
        clock: Optional[Clock] = None,
    ):
        raw = dict(config or {})
        raw.setdefault("check_interval_ms", 2000)
        super().__init__(registry, raw, resource_monitor=resource_monitor, clock=clock)
        self._raw_cost_config = dict(raw)
        pool_budget = raw.get("elastic_pool_budget_bytes")
        if pool_budget is None:
            self._elastic_pool_budget_bytes: Optional[int] = None
        elif (
            not isinstance(pool_budget, int)
            or isinstance(pool_budget, bool)
            or pool_budget <= 0
        ):
            raise ValueError("elastic_pool_budget_bytes must be a positive integer")
        else:
            self._elastic_pool_budget_bytes = int(pool_budget)
        self._default_expand_cost_per_quantum = self._nonnegative_float(
            raw.get("expand_cost_per_quantum"), 0.05
        )
        self._default_shrink_cost_per_quantum = self._nonnegative_float(
            raw.get("shrink_cost_per_quantum"), 0.05
        )
        self._default_quadratic_cost_per_quantum_sq = self._nonnegative_float(
            raw.get("quadratic_cost_per_quantum_sq"), 0.01
        )
        self._direction_hysteresis_relative_gain = self._bounded_float(
            raw.get("direction_hysteresis_relative_gain"), 0.05, 0.0, 1.0
        )
        self._direction_dwell_relative_gain = self._bounded_float(
            raw.get("direction_dwell_relative_gain"), 0.10, 0.0, 1.0
        )
        self._direction_min_dwell_ms = int(
            max(0, self._nonnegative_float(raw.get("direction_min_dwell_ms"), 8000.0))
        )
        self._direction_switch_cost_per_quantum = self._nonnegative_float(
            raw.get("direction_switch_cost_per_quantum"), 0.0
        )
        self._tail_emergency_override_enabled = self._bool_config(
            raw.get("tail_emergency_override_enabled"), True
        )
        self._tail_emergency_min_pressure = self._nonnegative_float(
            raw.get("tail_emergency_min_pressure"), 6.0
        )
        self._tail_emergency_min_pressure_ratio = self._nonnegative_float(
            raw.get("tail_emergency_min_pressure_ratio"), 1.25
        )
        self._tail_emergency_min_relative_backlog = self._nonnegative_float(
            raw.get("tail_emergency_min_relative_backlog"), 1.15
        )
        self._tail_emergency_min_utilization = self._bounded_float(
            raw.get("tail_emergency_min_utilization"), 0.95, 0.0, 1.0
        )
        self._censored_service_guard_enabled = self._bool_config(
            raw.get("censored_service_guard_enabled"), True
        )
        self._censored_service_min_pressure = self._nonnegative_float(
            raw.get("censored_service_min_pressure"), 8.0
        )
        self._censored_service_min_pressure_ratio = self._nonnegative_float(
            raw.get("censored_service_min_pressure_ratio"), 2.50
        )
        self._censored_service_min_tail_relative_backlog = self._nonnegative_float(
            raw.get("censored_service_min_tail_relative_backlog"), 1.25
        )
        self._tail_emergency_min_active_samples = int(
            max(0, self._nonnegative_float(raw.get("tail_emergency_min_active_samples"), 6.0))
        )
        self._kvcached_donor_reserve_enabled = self._bool_config(
            raw.get("kvcached_donor_reserve_enabled"), True
        )
        self._kvcached_donor_min_post_shrink_headroom_quanta = (
            self._nonnegative_float(
                raw.get("kvcached_donor_min_post_shrink_headroom_quanta"),
                8.0,
            )
        )
        self._kvcached_active_donor_floor_enabled = self._bool_config(
            raw.get("kvcached_active_donor_floor_enabled"), True
        )
        self._kvcached_active_donor_min_budget_quanta = self._nonnegative_float(
            raw.get("kvcached_active_donor_min_budget_quanta"), 24.0
        )
        self._kvcached_active_donor_max_step_quanta = int(
            max(
                1,
                self._nonnegative_float(
                    raw.get("kvcached_active_donor_max_step_quanta"), 1.0
                ),
            )
        )
        self._faiss_donor_floor_enabled = self._bool_config(
            raw.get("faiss_donor_floor_enabled"), True
        )
        self._faiss_donor_min_budget_quanta = self._nonnegative_float(
            raw.get("faiss_donor_min_budget_quanta"), 12.0
        )
        self._finite_horizon_gate_enabled = self._bool_config(
            raw.get("finite_horizon_gate_enabled"), True
        )
        self._finite_horizon_multiplier = max(
            1.0,
            self._nonnegative_float(raw.get("finite_horizon_multiplier"), 2.0),
        )
        self._finite_horizon_draining_load_threshold = self._bounded_float(
            raw.get("finite_horizon_draining_load_threshold"), 0.50, 0.0, 1.0
        )
        self._finite_horizon_min_projected_arrivals = self._nonnegative_float(
            raw.get("finite_horizon_min_projected_arrivals"), 8.0
        )
        self._finite_horizon_min_relative_gain = self._bounded_float(
            raw.get("finite_horizon_min_relative_gain"), 0.20, 0.0, 1.0
        )
        self._kvcached_receiver_reserve_enabled = self._bool_config(
            raw.get("kvcached_receiver_reserve_enabled"), True
        )
        self._kvcached_receiver_min_post_expand_headroom_quanta = (
            self._nonnegative_float(
                raw.get("kvcached_receiver_min_post_expand_headroom_quanta"),
                4.0,
            )
        )
        self._kvcached_receiver_reserve_epsilon = self._bounded_float(
            raw.get("kvcached_receiver_reserve_epsilon"), 0.10, 1e-6, 0.50
        )
        self._kvcached_receiver_burst_headroom_cap_quanta = (
            self._nonnegative_float(
                raw.get("kvcached_receiver_burst_headroom_cap_quanta"),
                0.25,
            )
        )
        self._kvcached_receiver_reserve_objective_enabled = self._bool_config(
            raw.get("kvcached_receiver_reserve_objective_enabled"), True
        )
        self._kvcached_receiver_reserve_shortage_weight = (
            self._nonnegative_float(
                raw.get("kvcached_receiver_reserve_shortage_weight"),
                1.0,
            )
        )
        self._kvcached_receiver_reserve_objective_min_active_samples = int(
            max(
                0,
                self._nonnegative_float(
                    raw.get("kvcached_receiver_reserve_objective_min_active_samples"),
                    6.0,
                ),
            )
        )
        self._kvcached_receiver_reserve_objective_min_active_work = (
            self._nonnegative_float(
                raw.get("kvcached_receiver_reserve_objective_min_active_work"),
                4.0,
            )
        )
        self._kvcached_receiver_reserve_objective_min_utilization = (
            self._bounded_float(
                raw.get("kvcached_receiver_reserve_objective_min_utilization"),
                0.95,
                0.0,
                1.0,
            )
        )
        self._current_eval_ts: Optional[float] = None
        self._feedback_enabled = self._bool_config(
            raw.get("online_feedback_enabled"), True
        )
        self._feedback_alpha = self._bounded_float(
            raw.get("feedback_alpha"), 0.30, 0.0, 1.0
        )
        self._feedback_expand_benefit_weight = self._nonnegative_float(
            raw.get("feedback_expand_benefit_weight"), 0.50
        )
        self._feedback_expand_harm_weight = self._nonnegative_float(
            raw.get("feedback_expand_harm_weight"), 1.00
        )
        self._feedback_shrink_harm_weight = self._nonnegative_float(
            raw.get("feedback_shrink_harm_weight"), 1.00
        )
        self._feedback_harm_cooldown_ticks = int(
            max(0, self._nonnegative_float(raw.get("feedback_harm_cooldown_ticks"), 2.0))
        )
        self._feedback_harm_deadband_per_quantum = self._nonnegative_float(
            raw.get("feedback_harm_deadband_per_quantum"), 0.02
        )
        self._feedback_failure_cost_per_quantum = self._nonnegative_float(
            raw.get("feedback_failure_cost_per_quantum"), 1.0
        )
        self._feedback_min_samples_for_cost = int(
            max(1, self._nonnegative_float(raw.get("feedback_min_samples_for_cost"), 1.0))
        )
        self._feedback_counterfactual_enabled = self._bool_config(
            raw.get("feedback_counterfactual_enabled"), True
        )
        self._tail_latency_weight = self._nonnegative_float(
            raw.get("tail_latency_weight"), 0.35
        )
        self._tail_latency_quantile = self._bounded_float(
            raw.get("tail_latency_quantile"), 0.90, 0.50, 0.99
        )
        self._tail_min_relative_backlog = self._nonnegative_float(
            raw.get("tail_min_relative_backlog"), 1.05
        )
        self._tail_pressure_sensitivity_cap = max(
            1.0,
            self._nonnegative_float(raw.get("tail_pressure_sensitivity_cap"), 4.0),
        )
        self._tail_aggressive_step_enabled = self._bool_config(
            raw.get("tail_aggressive_step_enabled"), True
        )
        self._tail_aggressive_step_min_quanta = int(
            max(
                1,
                self._nonnegative_float(raw.get("tail_aggressive_step_min_quanta"), 2.0),
            )
        )
        self._tail_aggressive_step_max_quanta = int(
            max(
                self._tail_aggressive_step_min_quanta,
                self._nonnegative_float(raw.get("tail_aggressive_step_max_quanta"), 4.0),
            )
        )
        self._tail_aggressive_min_pressure_ratio = self._nonnegative_float(
            raw.get("tail_aggressive_min_pressure_ratio"), 1.50
        )
        self._tail_aggressive_min_relative_backlog = self._nonnegative_float(
            raw.get("tail_aggressive_min_relative_backlog"), 1.25
        )
        self._feedback: Dict[str, _GMMComponentFeedback] = {}
        self._pending_feedback: Optional[_GMMPendingFeedback] = None
        self._last_feedback_update: Optional[Dict[str, Any]] = None

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "strategy_model": "cost_aware_gmm",
                "elastic_pool_budget_bytes": self._elastic_pool_budget_bytes,
                "pressure_objective": "avg_clear_time_plus_p90_tail_pressure",
                "movement_objective": (
                    "linear_expand_shrink_plus_quadratic_cost_plus_online_feedback_"
                    "plus_directional_regularization"
                ),
                "expand_cost_per_quantum": self._default_expand_cost_per_quantum,
                "shrink_cost_per_quantum": self._default_shrink_cost_per_quantum,
                "quadratic_cost_per_quantum_sq": (
                    self._default_quadratic_cost_per_quantum_sq
                ),
                "direction_hysteresis_relative_gain": (
                    self._direction_hysteresis_relative_gain
                ),
                "direction_dwell_relative_gain": self._direction_dwell_relative_gain,
                "direction_min_dwell_ms": self._direction_min_dwell_ms,
                "direction_switch_cost_per_quantum": (
                    self._direction_switch_cost_per_quantum
                ),
                "tail_emergency_override_enabled": (
                    self._tail_emergency_override_enabled
                ),
                "tail_emergency_min_pressure": (
                    self._tail_emergency_min_pressure
                ),
                "tail_emergency_min_pressure_ratio": (
                    self._tail_emergency_min_pressure_ratio
                ),
                "tail_emergency_min_relative_backlog": (
                    self._tail_emergency_min_relative_backlog
                ),
                "tail_emergency_min_utilization": (
                    self._tail_emergency_min_utilization
                ),
                "censored_service_guard_enabled": (
                    self._censored_service_guard_enabled
                ),
                "censored_service_min_pressure": (
                    self._censored_service_min_pressure
                ),
                "censored_service_min_pressure_ratio": (
                    self._censored_service_min_pressure_ratio
                ),
                "censored_service_min_tail_relative_backlog": (
                    self._censored_service_min_tail_relative_backlog
                ),
                "tail_emergency_min_active_samples": (
                    self._tail_emergency_min_active_samples
                ),
                "kvcached_donor_reserve_enabled": (
                    self._kvcached_donor_reserve_enabled
                ),
                "kvcached_donor_min_post_shrink_headroom_quanta": (
                    self._kvcached_donor_min_post_shrink_headroom_quanta
                ),
                "kvcached_active_donor_floor_enabled": (
                    self._kvcached_active_donor_floor_enabled
                ),
                "kvcached_active_donor_min_budget_quanta": (
                    self._kvcached_active_donor_min_budget_quanta
                ),
                "kvcached_active_donor_max_step_quanta": (
                    self._kvcached_active_donor_max_step_quanta
                ),
                "faiss_donor_floor_enabled": self._faiss_donor_floor_enabled,
                "faiss_donor_min_budget_quanta": (
                    self._faiss_donor_min_budget_quanta
                ),
                "finite_horizon_gate_enabled": self._finite_horizon_gate_enabled,
                "finite_horizon_multiplier": self._finite_horizon_multiplier,
                "finite_horizon_draining_load_threshold": (
                    self._finite_horizon_draining_load_threshold
                ),
                "finite_horizon_min_projected_arrivals": (
                    self._finite_horizon_min_projected_arrivals
                ),
                "finite_horizon_min_relative_gain": (
                    self._finite_horizon_min_relative_gain
                ),
                "kvcached_receiver_reserve_enabled": (
                    self._kvcached_receiver_reserve_enabled
                ),
                "kvcached_receiver_min_post_expand_headroom_quanta": (
                    self._kvcached_receiver_min_post_expand_headroom_quanta
                ),
                "kvcached_receiver_reserve_epsilon": (
                    self._kvcached_receiver_reserve_epsilon
                ),
                "kvcached_receiver_burst_headroom_cap_quanta": (
                    self._kvcached_receiver_burst_headroom_cap_quanta
                ),
                "kvcached_receiver_reserve_objective_enabled": (
                    self._kvcached_receiver_reserve_objective_enabled
                ),
                "kvcached_receiver_reserve_shortage_weight": (
                    self._kvcached_receiver_reserve_shortage_weight
                ),
                "kvcached_receiver_reserve_objective_min_active_samples": (
                    self._kvcached_receiver_reserve_objective_min_active_samples
                ),
                "kvcached_receiver_reserve_objective_min_active_work": (
                    self._kvcached_receiver_reserve_objective_min_active_work
                ),
                "kvcached_receiver_reserve_objective_min_utilization": (
                    self._kvcached_receiver_reserve_objective_min_utilization
                ),
                "online_feedback_enabled": self._feedback_enabled,
                "feedback_alpha": self._feedback_alpha,
                "feedback_expand_benefit_weight": self._feedback_expand_benefit_weight,
                "feedback_expand_harm_weight": self._feedback_expand_harm_weight,
                "feedback_shrink_harm_weight": self._feedback_shrink_harm_weight,
                "feedback_harm_cooldown_ticks": self._feedback_harm_cooldown_ticks,
                "feedback_harm_deadband_per_quantum": (
                    self._feedback_harm_deadband_per_quantum
                ),
                "feedback_failure_cost_per_quantum": (
                    self._feedback_failure_cost_per_quantum
                ),
                "feedback_min_samples_for_cost": self._feedback_min_samples_for_cost,
                "feedback_counterfactual_enabled": (
                    self._feedback_counterfactual_enabled
                ),
                "tail_latency_weight": self._tail_latency_weight,
                "tail_latency_quantile": self._tail_latency_quantile,
                "tail_min_relative_backlog": self._tail_min_relative_backlog,
                "tail_pressure_sensitivity_cap": self._tail_pressure_sensitivity_cap,
                "tail_aggressive_step_enabled": self._tail_aggressive_step_enabled,
                "tail_aggressive_step_min_quanta": (
                    self._tail_aggressive_step_min_quanta
                ),
                "tail_aggressive_step_max_quanta": (
                    self._tail_aggressive_step_max_quanta
                ),
                "tail_aggressive_min_pressure_ratio": (
                    self._tail_aggressive_min_pressure_ratio
                ),
                "tail_aggressive_min_relative_backlog": (
                    self._tail_aggressive_min_relative_backlog
                ),
                "component_specific_cost_keys": [
                    "{component}.expand_cost_per_quantum",
                    "{component}.shrink_cost_per_quantum",
                    "{component}.quadratic_cost_per_quantum_sq",
                    "{component_type}.expand_cost_per_quantum",
                    "{component_type}.shrink_cost_per_quantum",
                    "{component_type}.quadratic_cost_per_quantum_sq",
                ],
            }
        )
        return config

    def evaluate(self, now: Optional[float] = None) -> Optional[RuntimeScalingDecision]:
        with self._lock:
            self._current_eval_ts = self._now(now)
            try:
                return super().evaluate(now=now)
            finally:
                self._current_eval_ts = None

    def project_budget_vectors(
        self,
        candidates: Sequence[RuntimeBudgetVector],
        now: Optional[float] = None,
    ) -> Tuple[RuntimeBudgetProjection, ...]:
        """Observe once and score an externally generated finite vector set.

        This is the stable read-only boundary used by AME shadow evaluation.
        It updates the controller's ordinary rolling observation state exactly
        as a control tick would, but it issues no command and cannot change the
        supplied candidate set.  Component-local lattice generation remains
        outside the physical controller.
        """

        with self._lock:
            self._current_eval_ts = self._now(now)
            try:
                observations = [
                    item
                    for item in self._observe_components()
                    if getattr(item.handle, "caps", None) is None
                    or item.handle.caps.participates_in_elastic_transfer
                ]
                return self._project_budget_vectors_from_observations(
                    candidates, observations
                )
            finally:
                self._current_eval_ts = None

    def _project_budget_vectors_from_observations(
        self,
        candidates: Sequence[RuntimeBudgetVector],
        observations: Sequence[_ShadowObservation],
    ) -> Tuple[RuntimeBudgetProjection, ...]:
        """Pure candidate scoring over one already materialized observation."""

        if not candidates:
            raise ValueError("candidate vector set must not be empty")
        candidate_ids = [item.candidate_id for item in candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("candidate vector ids must be unique")

        ordered = sorted(observations, key=lambda item: item.handle.name)
        if len(ordered) < 2:
            return tuple(
                RuntimeBudgetProjection(
                    candidate_id=item.candidate_id,
                    budgets=item.budgets,
                    admitted=False,
                    reason="INSUFFICIENT_ACTIVE_ELASTIC_COMPONENTS",
                )
                for item in candidates
            )
        by_name = {item.handle.name: item for item in ordered}
        names = sorted(by_name)
        if len(names) != len(ordered):
            raise ValueError("observation component names must be unique")

        current_budgets = {
            name: int(by_name[name].budget_bytes) for name in names
        }
        current_total = sum(current_budgets.values())
        pool_budget = (
            current_total
            if self._elastic_pool_budget_bytes is None
            else self._elastic_pool_budget_bytes
        )
        if current_total > pool_budget:
            return tuple(
                RuntimeBudgetProjection(
                    candidate_id=item.candidate_id,
                    budgets=item.budgets,
                    admitted=False,
                    reason="CURRENT_ELASTIC_BUDGET_EXCEEDS_POOL",
                    pool_budget_bytes=pool_budget,
                )
                for item in candidates
            )
        current_reserve = pool_budget - current_total
        current_components = {
            name: float(self._objective(by_name[name], current_budgets[name]))
            for name in names
        }
        if not all(math.isfinite(value) for value in current_components.values()):
            # A live observer may attach before the component has converged
            # from its backend-default budget onto the experiment lattice.  In
            # that transient state tail/reserve objectives intentionally return
            # infinity for an out-of-bounds current budget.  This is an
            # unavailable projection epoch, not a controller/process failure.
            return tuple(
                RuntimeBudgetProjection(
                    candidate_id=item.candidate_id,
                    budgets=item.budgets,
                    admitted=False,
                    reason="NONFINITE_CURRENT_OBJECTIVE",
                    pool_budget_bytes=pool_budget,
                    current_reserve_bytes=current_reserve,
                )
                for item in candidates
            )
        current_objective = sum(current_components.values())
        anonymous_mass = {
            name: self._projection_anonymous_work_mass(by_name[name])
            for name in names
        }
        recovery_horizon_seconds = float(self._control_horizon_s())
        recovery_horizon_body = {
            "schema_version": "gmm.recovery-objective-horizon.v1",
            "objective_name": self._objective_name(),
            "horizon_seconds": recovery_horizon_seconds,
            "mean_objective": "CLEAR_TIME_PRESSURE_SQUARED",
            "tail_latency_weight": float(self._tail_latency_weight),
            "tail_min_relative_backlog": float(
                self._tail_min_relative_backlog
            ),
        }
        recovery_horizon_digest = hashlib.sha256(
            json.dumps(
                recovery_horizon_body,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        results: List[RuntimeBudgetProjection] = []

        for vector in candidates:
            budgets = vector.by_component
            candidate_total = sum(budgets.values())
            candidate_reserve = pool_budget - candidate_total
            terminal_reason: Optional[str] = None
            if set(budgets) != set(names):
                terminal_reason = "COMPONENT_SET_MISMATCH"
            elif (
                self._elastic_pool_budget_bytes is None
                and candidate_total != current_total
            ):
                terminal_reason = "ELASTIC_BYTES_NOT_CONSERVED"
            elif candidate_total > pool_budget:
                terminal_reason = "ELASTIC_POOL_OVERCOMMITTED"
            else:
                for name in names:
                    obs = by_name[name]
                    if budgets[name] < int(obs.lower_bound_bytes):
                        terminal_reason = f"BELOW_LOWER_BOUND:{name}"
                        break
                    if budgets[name] > int(obs.upper_bound_bytes):
                        terminal_reason = f"ABOVE_UPPER_BOUND:{name}"
                        break
            if terminal_reason is not None:
                results.append(
                    RuntimeBudgetProjection(
                        candidate_id=vector.candidate_id,
                        budgets=vector.budgets,
                        admitted=False,
                        reason=terminal_reason,
                        pool_budget_bytes=pool_budget,
                        current_reserve_bytes=current_reserve,
                        candidate_reserve_bytes=(
                            candidate_reserve if candidate_reserve >= 0 else None
                        ),
                    )
                )
                continue

            candidate_components = {
                name: float(self._objective(by_name[name], budgets[name]))
                for name in names
            }
            if not all(
                math.isfinite(value) for value in candidate_components.values()
            ):
                results.append(
                    RuntimeBudgetProjection(
                        candidate_id=vector.candidate_id,
                        budgets=vector.budgets,
                        admitted=False,
                        reason="NONFINITE_CANDIDATE_OBJECTIVE",
                        pool_budget_bytes=pool_budget,
                        current_reserve_bytes=current_reserve,
                        candidate_reserve_bytes=candidate_reserve,
                    )
                )
                continue

            # The projection objective contains smoothed physical signals
            # (for example, a recently observed clear-time pressure).  Those
            # signals may remain non-zero for a short time after a component
            # has no pending, in-flight, running, queued, or projected work.
            # Such a residual cannot contribute to a work-completion
            # objective: there is no work mass over which to factor its
            # candidate delta.  Normalize the idle component to its incumbent
            # objective here.  Physical lower bounds, donor previews, and the
            # transaction coordinator still decide whether cached residency
            # can actually be reclaimed safely.
            for name, mass in anonymous_mass.items():
                if mass <= 0.0:
                    candidate_components[name] = current_components[name]

            opportunities: List[RuntimeComponentOpportunity] = []
            opportunity_error = None
            for name in names:
                improvement = current_components[name] - candidate_components[name]
                mass = anonymous_mass[name]
                if mass <= 0.0 and not math.isclose(
                    improvement, 0.0, rel_tol=0.0, abs_tol=1e-12
                ):
                    opportunity_error = (
                        f"NONZERO_OPPORTUNITY_WITHOUT_ANONYMOUS_WORK:{name}"
                    )
                    break
                opportunities.append(
                    RuntimeComponentOpportunity(
                        component_id=name,
                        current_budget_bytes=current_budgets[name],
                        candidate_budget_bytes=budgets[name],
                        anonymous_work_mass=mass,
                        objective_improvement=improvement,
                        opportunity_per_work=(
                            0.0 if mass <= 0.0 else improvement / mass
                        ),
                        service_rate_work_units_per_second=float(
                            by_name[name].service_rate
                        ),
                        service_rate_imputed=bool(
                            by_name[name].service_rate_imputed
                        ),
                        service_rate_confidence=float(
                            by_name[name].service_rate_confidence
                        ),
                        tail_amplification=(
                            max(
                                1.0,
                                float(self._tail_pressure_sensitivity(by_name[name])),
                            )
                            if self._tail_latency_weight > 0.0
                            else 1.0
                        ),
                    )
                )
            if opportunity_error is not None:
                results.append(
                    RuntimeBudgetProjection(
                        candidate_id=vector.candidate_id,
                        budgets=vector.budgets,
                        admitted=False,
                        reason=opportunity_error,
                        pool_budget_bytes=pool_budget,
                        current_reserve_bytes=current_reserve,
                        candidate_reserve_bytes=candidate_reserve,
                    )
                )
                continue

            target_budgets = [budgets[item.handle.name] for item in ordered]
            allocation_ledger = self._plan_allocation_ledger(
                ordered, target_budgets, current_reserve
            )
            transfers = [
                _Transfer(
                    shrink=by_name[source].handle,
                    expand=by_name[destination].handle,
                    bytes=int(moved),
                )
                for source, destination, moved in allocation_ledger
                if source != _RUNTIME_RESERVE_ACCOUNT
                and destination != _RUNTIME_RESERVE_ACCOUNT
            ]
            movement_debt = 0.0
            for name in names:
                delta_quanta = (
                    float(budgets[name] - current_budgets[name])
                    / float(max(1, self._quantum_bytes))
                )
                movement_debt += float(
                    self._movement_cost_terms(by_name[name], delta_quanta)[
                        "total_cost"
                    ]
                )

            direction_debt = 0.0
            guard_rows = []
            blocked_reason = None
            candidate_objective = sum(candidate_components.values())
            provisional_score = candidate_objective + movement_debt
            for transfer in transfers:
                donor = by_name[transfer.shrink.name]
                receiver = by_name[transfer.expand.name]
                transfer_quanta = float(transfer.bytes) / float(
                    max(1, self._quantum_bytes)
                )
                direction = self._direction_regularization_terms(
                    receiver, donor, transfer_quanta
                )
                direction_debt += float(direction["cost"])
                donor_guard = self._donor_guard_terms(
                    transfer_quanta, receiver, donor
                )
                safe_limits = (
                    self._kvcached_donor_reserve_terms(donor),
                    self._kvcached_active_donor_floor_terms(donor),
                    self._faiss_donor_floor_terms(donor, receiver),
                )
                amount_block = next(
                    (
                        item
                        for item in safe_limits
                        if item.get("enabled")
                        and transfer_quanta
                        > float(item.get("max_safe_shrink_quanta", 0.0)) + 1e-12
                    ),
                    None,
                )
                action_guard = self._action_guard_terms(
                    first=receiver,
                    second=donor,
                    best_n=transfer_quanta,
                    base_score=current_objective,
                    best_score=provisional_score + direction_debt,
                )
                feedback = self._feedback.get(donor.handle.name)
                feedback_cooldown = bool(
                    self._feedback_enabled
                    and feedback is not None
                    and feedback.shrink_cooldown > 0
                )
                row_reason = None
                if donor_guard.get("blocked"):
                    row_reason = str(donor_guard.get("blocked_reason"))
                elif amount_block is not None:
                    row_reason = "candidate_exceeds_donor_safe_shrink"
                elif action_guard.get("blocked"):
                    row_reason = str(action_guard.get("blocked_reason"))
                elif feedback_cooldown:
                    row_reason = "feedback_shrink_cooldown"
                if blocked_reason is None and row_reason is not None:
                    blocked_reason = row_reason
                guard_rows.append(
                    {
                        "shrink": donor.handle.name,
                        "expand": receiver.handle.name,
                        "bytes": int(transfer.bytes),
                        "transfer_quanta": transfer_quanta,
                        "blocked": row_reason is not None,
                        "blocked_reason": row_reason,
                        "donor_guard": donor_guard,
                        "donor_amount_limits": list(safe_limits),
                        "action_guard": action_guard,
                        "feedback_shrink_cooldown": feedback_cooldown,
                        "direction_regularization": direction,
                    }
                )

            transition_debt = movement_debt + direction_debt
            os_utility = (
                current_objective - candidate_objective - transition_debt
            )
            # Candidate admission is deliberately narrower than the legacy
            # action policy.  Bounds, byte conservation, and finite objective
            # checks above define whether an externally generated vector can
            # participate in the common Static/Ours-OS/Ours-Full comparison.
            # Dwell windows, step caps, reserve heuristics, and feedback
            # cooldowns remain useful diagnostics, but allowing them to delete
            # a vector here would give the OS baseline a different candidate
            # set from the semantic overlay.  Actual CMM reclaim feasibility is
            # checked independently by the scheduler-safe shrink preview.
            admitted = True
            results.append(
                RuntimeBudgetProjection(
                    candidate_id=vector.candidate_id,
                    budgets=vector.budgets,
                    admitted=admitted,
                    reason="ADMITTED",
                    opportunities=tuple(opportunities),
                    current_objective=current_objective,
                    candidate_objective=candidate_objective,
                    movement_debt=movement_debt,
                    direction_debt=direction_debt,
                    os_utility=os_utility,
                    recovery_objective_horizon_seconds=(
                        recovery_horizon_seconds
                    ),
                    recovery_objective_horizon_digest=(
                        recovery_horizon_digest
                    ),
                    policy_guard_passed=blocked_reason is None,
                    policy_guard_reason=blocked_reason,
                    transfers=tuple(
                        (
                            item.shrink.name,
                            item.expand.name,
                            int(item.bytes),
                        )
                        for item in transfers
                    ),
                    allocation_ledger=tuple(allocation_ledger),
                    pool_budget_bytes=pool_budget,
                    current_reserve_bytes=current_reserve,
                    candidate_reserve_bytes=candidate_reserve,
                    guard_json=json.dumps(
                        _runtime_scaling_json_ready(
                            {
                                "blocked": blocked_reason is not None,
                                "blocked_reason": blocked_reason,
                                "transfers": guard_rows,
                            }
                        ),
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                )
            )
        return tuple(results)

    def _projection_anonymous_work_mass(
        self, obs: _ShadowObservation
    ) -> float:
        """Stable-ABI work mass used only to factor the physical objective."""

        projected_arrivals = max(0.0, float(obs.arrival_rate)) * max(
            0.0, float(self._control_horizon_s())
        )
        return max(
            0.0,
            float(obs.pending),
            float(obs.in_flight),
            float(obs.running),
            float(obs.queue_backlog),
            projected_arrivals,
        )

    def _observe_components(self) -> list[_ShadowObservation]:
        observations = super()._observe_components()
        if self._feedback_enabled:
            self._tick_feedback_cooldowns()
            self._apply_pending_feedback(observations)
        return observations

    def on_action_result(
        self,
        decision: RuntimeScalingDecision,
        result: RuntimeScalingResult,
        now: Optional[float] = None,
    ) -> None:
        super().on_action_result(decision, result, now)
        with self._lock:
            if not self._feedback_enabled:
                return
            if result.success and result.applied_bytes > 0:
                self._pending_feedback = self._pending_feedback_from_decision(
                    decision=decision,
                    applied_bytes=int(result.applied_bytes),
                )
                return

            if result.attempted and not result.success:
                feedback = self._feedback_for(decision.shrink_target.name)
                self._blend_feedback(
                    feedback,
                    shrink_harm_sample=self._feedback_failure_cost_per_quantum,
                )
                feedback.shrink_cooldown = max(
                    feedback.shrink_cooldown,
                    self._feedback_harm_cooldown_ticks,
                )
                self._pending_feedback = None
                self._last_feedback_update = {
                    "reason": "action_failed",
                    "shrink_component": decision.shrink_target.name,
                    "result_reason": result.reason,
                    "shrink_harm_sample": self._feedback_failure_cost_per_quantum,
                }

    def get_state(self) -> Dict[str, Any]:
        state = super().get_state()
        with self._lock:
            elapsed_s = self._seconds_since_last_adjustment()
            state["feedback_model"] = {
                "enabled": self._feedback_enabled,
                "counterfactual_enabled": self._feedback_counterfactual_enabled,
                "pending": (
                    None
                    if self._pending_feedback is None
                    else {
                        "expand_component": self._pending_feedback.expand_component,
                        "shrink_component": self._pending_feedback.shrink_component,
                        "direction": self._pending_feedback.direction,
                        "move_quanta": self._pending_feedback.move_quanta,
                        "expand_pressure_before": (
                            self._pending_feedback.expand_pressure_before
                        ),
                        "shrink_pressure_before": (
                            self._pending_feedback.shrink_pressure_before
                        ),
                    }
                ),
                "last_update": self._last_feedback_update,
                "components": {
                    name: self._feedback_metadata(name)
                    for name in sorted(self._feedback)
                },
            }
            state["directional_regularization"] = {
                "hysteresis_relative_gain": self._direction_hysteresis_relative_gain,
                "dwell_relative_gain": self._direction_dwell_relative_gain,
                "min_dwell_ms": self._direction_min_dwell_ms,
                "switch_cost_per_quantum": self._direction_switch_cost_per_quantum,
                "tail_emergency_override_enabled": (
                    self._tail_emergency_override_enabled
                ),
                "tail_emergency_min_pressure": self._tail_emergency_min_pressure,
                "tail_emergency_min_pressure_ratio": (
                    self._tail_emergency_min_pressure_ratio
                ),
                "tail_emergency_min_relative_backlog": (
                    self._tail_emergency_min_relative_backlog
                ),
                "tail_emergency_min_utilization": (
                    self._tail_emergency_min_utilization
                ),
                "last_direction": self._last_direction,
                "seconds_since_last_adjustment": elapsed_s,
            }
        return state

    def reset_state(self) -> None:
        super().reset_state()
        with self._lock:
            self._feedback = {}
            self._pending_feedback = None
            self._last_feedback_update = None
            self._current_eval_ts = None

    def _pending_feedback_from_decision(
        self,
        decision: RuntimeScalingDecision,
        applied_bytes: int,
    ) -> Optional[_GMMPendingFeedback]:
        scores = decision.metadata.get("component_scores") or {}
        expand_score = scores.get(decision.expand_target.name) or {}
        shrink_score = scores.get(decision.shrink_target.name) or {}
        expand_pressure = self._score_feedback_pressure(expand_score)
        shrink_pressure = self._score_feedback_pressure(shrink_score)
        if expand_pressure is None or shrink_pressure is None:
            return None
        return _GMMPendingFeedback(
            expand_component=decision.expand_target.name,
            shrink_component=decision.shrink_target.name,
            direction=decision.direction,
            move_quanta=max(
                1.0,
                float(applied_bytes) / float(max(1, self._quantum_bytes)),
            ),
            expand_pressure_before=expand_pressure,
            shrink_pressure_before=shrink_pressure,
            objective_delta=self._as_nonnegative_float(
                decision.metadata.get("objective_delta")
            ),
            expand_snapshot=self._feedback_snapshot_from_score(
                expand_score, expand_pressure
            ),
            shrink_snapshot=self._feedback_snapshot_from_score(
                shrink_score, shrink_pressure
            ),
        )

    def _apply_pending_feedback(
        self,
        observations: Sequence[_ShadowObservation],
    ) -> None:
        pending = self._pending_feedback
        if pending is None:
            return
        by_name = {obs.handle.name: obs for obs in observations}
        receiver = by_name.get(pending.expand_component)
        donor = by_name.get(pending.shrink_component)
        if receiver is None or donor is None:
            return

        if not (
            self._observation_has_live_work(receiver)
            or self._observation_has_live_work(donor)
        ):
            self._last_feedback_update = {
                "reason": "post_action_idle_observation_ignored",
                "direction": pending.direction,
                "move_quanta": max(1.0, float(pending.move_quanta)),
                "receiver_component": pending.expand_component,
                "donor_component": pending.shrink_component,
            }
            self._pending_feedback = None
            return

        q = max(1.0, float(pending.move_quanta))
        receiver_after = self._observation_feedback_pressure(receiver)
        donor_after = self._observation_feedback_pressure(donor)
        receiver_before = max(0.0, float(pending.expand_pressure_before))
        donor_before = max(0.0, float(pending.shrink_pressure_before))

        receiver_reference = receiver_before
        donor_reference = donor_before
        if self._feedback_counterfactual_enabled:
            receiver_reference = self._counterfactual_feedback_pressure(
                pending.expand_snapshot, receiver
            ) or receiver_before
            donor_reference = self._counterfactual_feedback_pressure(
                pending.shrink_snapshot, donor
            ) or donor_before

        receiver_benefit = max(0.0, receiver_reference - receiver_after) / q
        receiver_harm = max(0.0, receiver_after - receiver_reference) / q
        donor_harm = max(0.0, donor_after - donor_reference) / q
        net_reference = receiver_reference + donor_reference
        net_after = receiver_after + donor_after
        net_harm = max(0.0, net_after - net_reference) / q

        receiver_feedback = self._feedback_for(pending.expand_component)
        donor_feedback = self._feedback_for(pending.shrink_component)
        self._blend_feedback(
            receiver_feedback,
            expand_benefit_sample=receiver_benefit,
            expand_harm_sample=receiver_harm,
        )
        self._blend_feedback(donor_feedback, shrink_harm_sample=donor_harm)

        harmful_shrink = (
            donor_harm
            > receiver_benefit + self._feedback_harm_deadband_per_quantum
            or net_harm > self._feedback_harm_deadband_per_quantum
        )
        if harmful_shrink:
            donor_feedback.shrink_cooldown = max(
                donor_feedback.shrink_cooldown,
                self._feedback_harm_cooldown_ticks,
            )

        self._last_feedback_update = {
            "reason": "post_action_observation",
            "direction": pending.direction,
            "move_quanta": q,
            "receiver_component": pending.expand_component,
            "donor_component": pending.shrink_component,
            "receiver_pressure_before": receiver_before,
            "receiver_pressure_after": receiver_after,
            "donor_pressure_before": donor_before,
            "donor_pressure_after": donor_after,
            "counterfactual_feedback_enabled": self._feedback_counterfactual_enabled,
            "receiver_reference_pressure": receiver_reference,
            "donor_reference_pressure": donor_reference,
            "receiver_benefit_per_quantum_sample": receiver_benefit,
            "receiver_harm_per_quantum_sample": receiver_harm,
            "donor_harm_per_quantum_sample": donor_harm,
            "net_harm_per_quantum_sample": net_harm,
            "harmful_shrink": harmful_shrink,
        }
        self._pending_feedback = None

    def _blend_feedback(
        self,
        feedback: _GMMComponentFeedback,
        expand_benefit_sample: Optional[float] = None,
        expand_harm_sample: Optional[float] = None,
        shrink_harm_sample: Optional[float] = None,
    ) -> None:
        alpha = self._feedback_alpha

        def blend(old: float, sample: Optional[float], samples: int) -> float:
            if sample is None:
                return old
            sample = max(0.0, float(sample))
            if samples <= 0:
                return sample
            return (1.0 - alpha) * old + alpha * sample

        samples = feedback.samples
        feedback.expand_benefit_per_quantum = blend(
            feedback.expand_benefit_per_quantum,
            expand_benefit_sample,
            samples,
        )
        feedback.expand_harm_per_quantum = blend(
            feedback.expand_harm_per_quantum,
            expand_harm_sample,
            samples,
        )
        feedback.shrink_harm_per_quantum = blend(
            feedback.shrink_harm_per_quantum,
            shrink_harm_sample,
            samples,
        )
        feedback.samples += 1

    def _tick_feedback_cooldowns(self) -> None:
        for feedback in self._feedback.values():
            if feedback.shrink_cooldown > 0:
                feedback.shrink_cooldown -= 1

    def _score_feedback_pressure(self, score: Dict[str, Any]) -> Optional[float]:
        queue_pressure = self._as_nonnegative_float(score.get("queue_pressure"))
        tail_pressure = self._as_nonnegative_float(score.get("tail_queue_pressure"))
        if queue_pressure is None and tail_pressure is None:
            return None
        return max(queue_pressure or 0.0, tail_pressure or 0.0)

    def _observation_feedback_pressure(self, obs: _ShadowObservation) -> float:
        return max(
            0.0,
            float(obs.queue_pressure),
            float(obs.tail_queue_pressure),
        )

    def _feedback_snapshot_from_score(
        self, score: Dict[str, Any], pressure: float
    ) -> Optional[_GMMFeedbackSnapshot]:
        queue_backlog = self._as_nonnegative_float(score.get("queue_backlog"))
        baseline_backlog = self._as_nonnegative_float(score.get("baseline_backlog"))
        arrival_rate = self._as_nonnegative_float(score.get("arrival_rate_rps"))
        service_rate = self._as_nonnegative_float(score.get("service_rate_rps"))
        if (
            queue_backlog is None
            or baseline_backlog is None
            or arrival_rate is None
            or service_rate is None
            or service_rate <= 1e-9
        ):
            return None
        tail_backlog = self._as_nonnegative_float(score.get("tail_backlog"))
        memory_pressure = self._as_nonnegative_float(score.get("memory_pressure"))
        return _GMMFeedbackSnapshot(
            pressure=max(0.0, float(pressure)),
            queue_backlog=max(0.0, queue_backlog),
            tail_backlog=max(0.0, tail_backlog if tail_backlog is not None else queue_backlog),
            baseline_backlog=max(1.0, baseline_backlog),
            arrival_rate=max(0.0, arrival_rate),
            service_rate=max(1e-9, service_rate),
            memory_pressure=max(0.0, memory_pressure or 0.0),
        )

    def _counterfactual_feedback_pressure(
        self,
        snapshot: Optional[_GMMFeedbackSnapshot],
        obs: _ShadowObservation,
    ) -> Optional[float]:
        if snapshot is None:
            return None
        service_rate = max(1e-9, float(snapshot.service_rate))
        arrival_rate = max(0.0, float(obs.arrival_rate))
        if arrival_rate <= 0.0 and snapshot.queue_backlog > 0.0:
            arrival_rate = max(0.0, float(snapshot.arrival_rate))
        horizon_s = self._control_horizon_s()
        predicted_backlog = max(
            0.0,
            float(snapshot.queue_backlog)
            + horizon_s * (arrival_rate - service_rate),
        )
        baseline = max(1.0, float(snapshot.baseline_backlog))
        relative_backlog = predicted_backlog / baseline
        memory_pressure = max(0.0, float(snapshot.memory_pressure))
        mean_pressure = (
            predicted_backlog
            / service_rate
            * self._relative_backlog_boost(relative_backlog)
            + memory_pressure
        )

        tail_backlog = max(predicted_backlog, float(snapshot.tail_backlog))
        tail_relative_backlog = tail_backlog / baseline
        tail_pressure = (
            tail_backlog
            / service_rate
            * self._relative_backlog_boost(tail_relative_backlog)
        )
        if tail_backlog > 0.0:
            tail_memory_multiplier = math.sqrt(
                max(1.0, tail_relative_backlog) / max(1.0, relative_backlog)
            )
            tail_pressure += memory_pressure * min(
                4.0, max(1.0, tail_memory_multiplier)
            )
        return max(0.0, float(snapshot.pressure), mean_pressure, tail_pressure)

    def _observation_has_live_work(self, obs: _ShadowObservation) -> bool:
        return (
            obs.pending > 0
            or obs.in_flight > 0
            or obs.running > 0
            or obs.arrival_rate > 0.0
            or obs.throughput_rate > 0.0
        )

    def _feedback_for(self, name: str) -> _GMMComponentFeedback:
        return self._feedback.setdefault(name, _GMMComponentFeedback())

    def _feedback_metadata(self, name: str) -> Dict[str, Any]:
        feedback = self._feedback_for(name)
        return {
            "expand_benefit_per_quantum": feedback.expand_benefit_per_quantum,
            "expand_harm_per_quantum": feedback.expand_harm_per_quantum,
            "shrink_harm_per_quantum": feedback.shrink_harm_per_quantum,
            "samples": feedback.samples,
            "shrink_cooldown": feedback.shrink_cooldown,
        }

    def _feedback_terms(self, obs: _ShadowObservation) -> Dict[str, float]:
        # Candidate projection is a read-only operation.  Do not create an
        # empty feedback cell merely because a shadow candidate asks for its
        # movement terms; an absent cell is exactly the zero-sample prior.
        feedback = self._feedback.get(obs.handle.name)
        if feedback is None:
            return {
                "expand_benefit_credit_per_quantum": 0.0,
                "expand_harm_penalty_per_quantum": 0.0,
                "shrink_harm_penalty_per_quantum": 0.0,
                "samples": 0.0,
                "shrink_cooldown": 0.0,
            }
        if feedback.samples < self._feedback_min_samples_for_cost:
            return {
                "expand_benefit_credit_per_quantum": 0.0,
                "expand_harm_penalty_per_quantum": 0.0,
                "shrink_harm_penalty_per_quantum": 0.0,
                "samples": float(feedback.samples),
                "shrink_cooldown": float(feedback.shrink_cooldown),
            }
        return {
            "expand_benefit_credit_per_quantum": (
                self._feedback_expand_benefit_weight
                * feedback.expand_benefit_per_quantum
            ),
            "expand_harm_penalty_per_quantum": (
                self._feedback_expand_harm_weight * feedback.expand_harm_per_quantum
            ),
            "shrink_harm_penalty_per_quantum": (
                self._feedback_shrink_harm_weight * feedback.shrink_harm_per_quantum
            ),
            "samples": float(feedback.samples),
            "shrink_cooldown": float(feedback.shrink_cooldown),
        }

    @staticmethod
    def _as_nonnegative_float(value: Any) -> Optional[float]:
        try:
            if value is None:
                return None
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(parsed):
            return None
        return max(0.0, parsed)

    @staticmethod
    def _bool_config(value: Any, default: bool) -> bool:
        if value is None:
            return bool(default)
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        text = str(value).strip().lower()
        if text in {"1", "true", "yes", "y", "on"}:
            return True
        if text in {"0", "false", "no", "n", "off"}:
            return False
        return bool(default)

    @classmethod
    def _bounded_float(
        cls,
        value: Any,
        default: float,
        lower: float,
        upper: float,
    ) -> float:
        parsed = cls._nonnegative_float(value, default)
        return min(max(parsed, float(lower)), float(upper))

    def _decision_reason(self) -> str:
        return "cost_aware_gmm_objective"

    def _objective_name(self) -> str:
        return "min_avg_and_p90_pressure_plus_online_feedback_scaling_cost"

    def _objective(self, obs: _ShadowObservation, candidate_budget: int) -> float:
        base_objective = super()._objective(obs, candidate_budget)
        if not math.isfinite(base_objective):
            return base_objective
        tail_cost = 0.0
        if self._tail_latency_weight > 0.0:
            tail_cost = self._tail_objective_terms(
                obs, candidate_budget
            )["tail_objective_cost"]
        reserve_cost = self._kvcached_receiver_reserve_objective_terms(
            obs, candidate_budget
        )["reserve_objective_cost"]
        return base_objective + tail_cost + reserve_cost

    def _kvcached_receiver_reserve_objective_terms(
        self,
        obs: _ShadowObservation,
        candidate_budget: int,
    ) -> Dict[str, Any]:
        is_kvcached = obs.handle.caps.receiver_reserve
        enabled = (
            self._kvcached_receiver_reserve_objective_enabled
            and self._kvcached_receiver_reserve_enabled
            and is_kvcached
        )
        q = float(max(1, self._quantum_bytes))
        occupied = max(0.0, float(obs.used_bytes) + float(obs.prealloc_bytes))
        post_headroom_quanta = (float(candidate_budget) - occupied) / q
        utilization = self._component_memory_utilization(obs)

        horizon_s = self._finite_horizon_seconds()
        expected_arrivals = max(0.0, float(obs.arrival_rate)) * horizon_s
        epsilon = self._kvcached_receiver_reserve_epsilon
        cantelli_z = math.sqrt(max(0.0, (1.0 - epsilon) / epsilon))
        active_work = max(
            0.0,
            float(obs.in_flight),
            float(obs.pending),
            float(obs.running),
            float(obs.queue_backlog),
        )
        if expected_arrivals > 0.0 and active_work > 0.0:
            burst_estimate = cantelli_z * math.sqrt(expected_arrivals) / active_work
        else:
            burst_estimate = 0.0
        burst_headroom_quanta = min(
            self._kvcached_receiver_burst_headroom_cap_quanta,
            burst_estimate,
        )
        required_headroom_quanta = (
            self._kvcached_receiver_min_post_expand_headroom_quanta
            + burst_headroom_quanta
        )
        shortage_quanta = max(0.0, required_headroom_quanta - post_headroom_quanta)
        sample_gate = (
            self._active_samples
            >= self._kvcached_receiver_reserve_objective_min_active_samples
        )
        work_gate = (
            active_work
            >= self._kvcached_receiver_reserve_objective_min_active_work
        )
        utilization_gate = (
            utilization
            >= self._kvcached_receiver_reserve_objective_min_utilization
        )
        active = enabled and sample_gate and work_gate and utilization_gate
        reserve_objective_cost = (
            self._kvcached_receiver_reserve_shortage_weight
            * shortage_quanta
            * shortage_quanta
            if active
            else 0.0
        )
        return {
            "enabled": enabled,
            "active": active,
            "component": obs.handle.name,
            "is_kvcached": is_kvcached,
            "candidate_budget_bytes": int(candidate_budget),
            "occupied_bytes": int(occupied),
            "post_headroom_quanta": post_headroom_quanta,
            "required_headroom_quanta": required_headroom_quanta,
            "shortage_quanta": shortage_quanta,
            "shortage_weight": self._kvcached_receiver_reserve_shortage_weight,
            "reserve_objective_cost": reserve_objective_cost,
            "min_active_samples": (
                self._kvcached_receiver_reserve_objective_min_active_samples
            ),
            "active_samples": self._active_samples,
            "min_active_work": (
                self._kvcached_receiver_reserve_objective_min_active_work
            ),
            "active_work": active_work,
            "min_utilization": (
                self._kvcached_receiver_reserve_objective_min_utilization
            ),
            "utilization": utilization,
            "sample_gate": sample_gate,
            "work_gate": work_gate,
            "utilization_gate": utilization_gate,
            "burst_headroom_quanta": burst_headroom_quanta,
            "burst_headroom_cap_quanta": (
                self._kvcached_receiver_burst_headroom_cap_quanta
            ),
            "epsilon": epsilon,
            "cantelli_z": cantelli_z,
            "horizon_s": horizon_s,
            "expected_arrivals": expected_arrivals,
        }

    def _candidate_queue_pressure(
        self, obs: _ShadowObservation, candidate_budget: int
    ) -> float:
        if candidate_budget < obs.lower_bound_bytes:
            return float("inf")
        if candidate_budget > obs.upper_bound_bytes:
            return float("inf")
        delta_q = float(
            self._candidate_elastic_budget(obs, candidate_budget)
            - self._observation_elastic_budget(obs)
        ) / float(max(1, self._quantum_bytes))
        if delta_q >= 0.0:
            pressure = max(
                0.0,
                obs.queue_pressure - delta_q * obs.budget_value_per_quantum,
            )
        else:
            pressure = obs.queue_pressure + (-delta_q) * obs.shrink_cost_per_quantum

        service_rate = max(obs.service_rate, 1e-9)
        eviction_requests = self._eviction_penalty_requests(obs, candidate_budget)
        if eviction_requests > 0.0:
            pressure = pressure + eviction_requests / service_rate
        return pressure

    def _tail_pressure_sensitivity(self, obs: _ShadowObservation) -> float:
        mean_relative = max(1.0, float(obs.relative_backlog))
        tail_relative = max(mean_relative, float(obs.tail_relative_backlog))
        ratio = tail_relative / mean_relative
        return min(self._tail_pressure_sensitivity_cap, max(1.0, ratio))

    def _candidate_tail_pressure(
        self, obs: _ShadowObservation, candidate_budget: int
    ) -> float:
        if candidate_budget < obs.lower_bound_bytes:
            return float("inf")
        if candidate_budget > obs.upper_bound_bytes:
            return float("inf")
        delta_q = float(
            self._candidate_elastic_budget(obs, candidate_budget)
            - self._observation_elastic_budget(obs)
        ) / float(max(1, self._quantum_bytes))
        current_tail = max(
            0.0,
            float(obs.queue_pressure),
            float(obs.tail_queue_pressure),
        )
        sensitivity = self._tail_pressure_sensitivity(obs)
        if delta_q >= 0.0:
            pressure = max(
                0.0,
                current_tail - delta_q * obs.budget_value_per_quantum * sensitivity,
            )
        else:
            pressure = current_tail + (
                (-delta_q) * obs.shrink_cost_per_quantum * sensitivity
            )

        service_rate = max(obs.service_rate, 1e-9)
        eviction_requests = self._eviction_penalty_requests(obs, candidate_budget)
        if eviction_requests > 0.0:
            pressure = pressure + eviction_requests / service_rate * sensitivity
        return pressure

    def _tail_objective_terms(
        self, obs: _ShadowObservation, candidate_budget: int
    ) -> Dict[str, float]:
        candidate_mean = self._candidate_queue_pressure(obs, candidate_budget)
        candidate_tail = self._candidate_tail_pressure(obs, candidate_budget)
        if not math.isfinite(candidate_mean) or not math.isfinite(candidate_tail):
            return {
                "enabled": float(self._tail_latency_weight > 0.0),
                "tail_quantile": self._tail_latency_quantile,
                "tail_latency_weight": self._tail_latency_weight,
                "tail_pressure_sensitivity": self._tail_pressure_sensitivity(obs),
                "candidate_mean_pressure": candidate_mean,
                "candidate_tail_pressure": candidate_tail,
                "tail_excess_pressure": float("inf"),
                "tail_objective_cost": float("inf"),
            }
        tail_floor = candidate_mean * max(1.0, self._tail_min_relative_backlog)
        tail_excess = max(0.0, candidate_tail - tail_floor)
        return {
            "enabled": float(self._tail_latency_weight > 0.0),
            "tail_quantile": self._tail_latency_quantile,
            "tail_latency_weight": self._tail_latency_weight,
            "tail_pressure_sensitivity": self._tail_pressure_sensitivity(obs),
            "candidate_mean_pressure": candidate_mean,
            "candidate_tail_pressure": candidate_tail,
            "tail_excess_pressure": tail_excess,
            "tail_objective_cost": self._tail_latency_weight * tail_excess * tail_excess,
        }


    def _step_cap_quanta(
        self,
        raw_best_n: int,
        first: _ShadowObservation,
        second: _ShadowObservation,
    ) -> int:
        base_cap = super()._step_cap_quanta(raw_best_n, first, second)
        if raw_best_n == 0:
            return base_cap

        receiver = first if raw_best_n > 0 else second
        donor = second if raw_best_n > 0 else first
        hard_cap = _SHADOW_PRICE_MAX_STEP_QUANTA
        reserve_terms = self._kvcached_donor_reserve_terms(donor)
        if reserve_terms["enabled"]:
            allowed_quanta = int(reserve_terms["max_safe_shrink_quanta"])
            if allowed_quanta <= 0:
                return 0
            hard_cap = min(hard_cap, allowed_quanta)

        active_floor_terms = self._kvcached_active_donor_floor_terms(donor)
        if active_floor_terms["enabled"]:
            allowed_quanta = int(active_floor_terms["max_safe_shrink_quanta"])
            if allowed_quanta <= 0:
                return 0
            hard_cap = min(hard_cap, allowed_quanta)

        floor_terms = self._faiss_donor_floor_terms(donor, receiver)
        if floor_terms["enabled"]:
            allowed_quanta = int(floor_terms["max_safe_shrink_quanta"])
            if allowed_quanta <= 0:
                return 0
            hard_cap = min(hard_cap, allowed_quanta)
        base_cap = min(base_cap, hard_cap)

        if not self._tail_aggressive_step_enabled:
            return base_cap
        if self._donor_is_protected(donor):
            return base_cap

        emergency_terms = self._tail_emergency_terms(receiver, donor)
        if emergency_terms["active"]:
            target_cap = min(
                _SHADOW_PRICE_MAX_STEP_QUANTA,
                max(
                    self._tail_aggressive_step_min_quanta,
                    self._tail_aggressive_step_max_quanta,
                ),
                abs(raw_best_n),
            )
            return min(hard_cap, max(base_cap, target_cap))

        if receiver.service_rate_imputed and receiver.throughput_rate <= 0.0:
            return base_cap

        receiver_pressure = max(receiver.queue_pressure, receiver.tail_queue_pressure)
        donor_pressure = max(donor.queue_pressure, donor.tail_queue_pressure)
        pressure_ratio = receiver_pressure / max(1e-9, donor_pressure)
        tail_trigger = (
            receiver.tail_relative_backlog
            >= self._tail_aggressive_min_relative_backlog
            or pressure_ratio >= self._tail_aggressive_min_pressure_ratio
        )
        if not tail_trigger:
            return base_cap

        target_cap = min(
            _SHADOW_PRICE_MAX_STEP_QUANTA,
            max(
                self._tail_aggressive_step_min_quanta,
                self._tail_aggressive_step_max_quanta,
            ),
            abs(raw_best_n),
        )
        return min(hard_cap, max(base_cap, target_cap))

    def _tail_emergency_terms(
        self,
        receiver: _ShadowObservation,
        donor: _ShadowObservation,
    ) -> Dict[str, Any]:
        receiver_pressure = max(
            0.0,
            float(receiver.queue_pressure),
            float(receiver.tail_queue_pressure),
        )
        donor_pressure = max(
            0.0,
            float(donor.queue_pressure),
            float(donor.tail_queue_pressure),
        )
        pressure_ratio = receiver_pressure / max(1e-9, donor_pressure)
        relative_backlog = max(
            0.0,
            float(receiver.relative_backlog),
            float(receiver.tail_relative_backlog),
        )
        utilization = self._component_memory_utilization(receiver)
        pressure_gate = receiver_pressure >= self._tail_emergency_min_pressure
        ratio_gate = pressure_ratio >= self._tail_emergency_min_pressure_ratio
        backlog_gate = (
            relative_backlog >= self._tail_emergency_min_relative_backlog
        )
        utilization_gate = utilization >= self._tail_emergency_min_utilization
        warmup_gate = (
            self._active_samples >= self._tail_emergency_min_active_samples
            or receiver.handle.caps.receiver_reserve
        )
        active = (
            self._tail_emergency_override_enabled
            and warmup_gate
            and pressure_gate
            and (ratio_gate or backlog_gate or utilization_gate)
        )
        return {
            "enabled": self._tail_emergency_override_enabled,
            "active": active,
            "receiver_component": receiver.handle.name,
            "donor_component": donor.handle.name,
            "receiver_pressure": receiver_pressure,
            "donor_pressure": donor_pressure,
            "pressure_ratio": pressure_ratio,
            "relative_backlog": relative_backlog,
            "memory_utilization": utilization,
            "min_pressure": self._tail_emergency_min_pressure,
            "min_pressure_ratio": self._tail_emergency_min_pressure_ratio,
            "min_relative_backlog": (
                self._tail_emergency_min_relative_backlog
            ),
            "min_utilization": self._tail_emergency_min_utilization,
            "min_active_samples": self._tail_emergency_min_active_samples,
            "active_samples": self._active_samples,
            "warmup_gate": warmup_gate,
            "pressure_gate": pressure_gate,
            "ratio_gate": ratio_gate,
            "backlog_gate": backlog_gate,
            "utilization_gate": utilization_gate,
        }

    def _censored_service_guard_terms(
        self,
        receiver: _ShadowObservation,
        donor: _ShadowObservation,
    ) -> Dict[str, Any]:
        receiver_pressure = max(
            0.0,
            float(receiver.queue_pressure),
            float(receiver.tail_queue_pressure),
        )
        donor_pressure = max(
            0.0,
            float(donor.queue_pressure),
            float(donor.tail_queue_pressure),
        )
        pressure_ratio = receiver_pressure / max(1e-9, donor_pressure)
        tail_relative_backlog = max(
            0.0,
            float(receiver.relative_backlog),
            float(receiver.tail_relative_backlog),
        )
        censored = bool(
            receiver.service_rate_imputed and receiver.throughput_rate <= 0.0
        )
        high_confidence = (
            receiver_pressure >= self._censored_service_min_pressure
            or pressure_ratio >= self._censored_service_min_pressure_ratio
            or tail_relative_backlog
            >= self._censored_service_min_tail_relative_backlog
        )
        blocked = (
            self._censored_service_guard_enabled
            and censored
            and not high_confidence
        )
        return {
            "enabled": self._censored_service_guard_enabled,
            "blocked": blocked,
            "receiver_component": receiver.handle.name,
            "donor_component": donor.handle.name,
            "receiver_service_rate_imputed": receiver.service_rate_imputed,
            "receiver_throughput_rps": receiver.throughput_rate,
            "receiver_pressure": receiver_pressure,
            "donor_pressure": donor_pressure,
            "pressure_ratio": pressure_ratio,
            "tail_relative_backlog": tail_relative_backlog,
            "min_pressure": self._censored_service_min_pressure,
            "min_pressure_ratio": self._censored_service_min_pressure_ratio,
            "min_tail_relative_backlog": (
                self._censored_service_min_tail_relative_backlog
            ),
            "high_confidence": high_confidence,
        }

    def _component_memory_utilization(self, obs: _ShadowObservation) -> float:
        # S4 fix: measure occupancy against the PHYSICAL ceiling (upper_bound =
        # registered max_limit capped by the live expand ceiling / GPU headroom),
        # NOT the current elastic budget. `used/budget` is degenerate: the elastic
        # allocator sizes budget to track usage, so this ratio is pinned ~0.98 for
        # every component at every load and carries no information — it made the
        # tail-emergency utilization_gate always-true, bypassing the intended
        # ratio/backlog memory guard. Utilization vs the physical ceiling instead
        # reports genuine "how close to the memory wall am I" (e.g. 4.9GB used vs
        # 10GB ceiling = 0.49, not 0.98) and only approaches 1.0 under real
        # memory pressure. Fall back to budget when no meaningful ceiling exists.
        occupied = max(0.0, float(obs.used_bytes) + float(obs.prealloc_bytes))
        physical_cap = max(
            float(obs.upper_bound_bytes),
            float(obs.budget_bytes),
        )
        if physical_cap <= 1.0:
            return occupied / max(1.0, float(obs.budget_bytes))
        return occupied / physical_cap

    def _component_headroom_quanta(self, obs: _ShadowObservation) -> float:
        occupied = max(0.0, float(obs.used_bytes) + float(obs.prealloc_bytes))
        return (float(obs.budget_bytes) - occupied) / float(max(1, self._quantum_bytes))

    def _kvcached_donor_reserve_terms(
        self,
        donor: _ShadowObservation,
    ) -> Dict[str, Any]:
        is_kvcached = donor.handle.caps.donor_reserve
        enabled = self._kvcached_donor_reserve_enabled and is_kvcached
        current_headroom = self._component_headroom_quanta(donor)
        min_headroom = self._kvcached_donor_min_post_shrink_headroom_quanta
        if enabled and self._observation_has_live_work(donor):
            max_safe = int(math.floor(current_headroom - min_headroom))
        else:
            max_safe = _SHADOW_PRICE_MAX_STEP_QUANTA
        max_safe = max(0, max_safe)
        return {
            "enabled": enabled,
            "component": donor.handle.name,
            "is_kvcached": is_kvcached,
            "has_live_work": self._observation_has_live_work(donor),
            "current_headroom_quanta": current_headroom,
            "min_post_shrink_headroom_quanta": min_headroom,
            "max_safe_shrink_quanta": max_safe,
            "blocked": enabled and max_safe <= 0,
        }

    def _kvcached_active_donor_floor_terms(
        self,
        donor: _ShadowObservation,
    ) -> Dict[str, Any]:
        is_kvcached = donor.handle.caps.donor_reserve
        has_live_work = self._observation_has_live_work(donor)
        enabled = (
            self._kvcached_active_donor_floor_enabled
            and is_kvcached
            and has_live_work
        )
        min_budget_quanta = self._kvcached_active_donor_min_budget_quanta
        min_budget_bytes = int(
            math.ceil(min_budget_quanta * float(max(1, self._quantum_bytes)))
        )
        budget_margin_quanta = (
            float(donor.budget_bytes - min_budget_bytes)
            / float(max(1, self._quantum_bytes))
        )
        if enabled:
            max_safe = min(
                int(math.floor(budget_margin_quanta)),
                int(self._kvcached_active_donor_max_step_quanta),
            )
        else:
            max_safe = _SHADOW_PRICE_MAX_STEP_QUANTA
        max_safe = max(0, max_safe)
        return {
            "enabled": enabled,
            "component": donor.handle.name,
            "is_kvcached": is_kvcached,
            "has_live_work": has_live_work,
            "current_budget_bytes": donor.budget_bytes,
            "min_budget_bytes": min_budget_bytes,
            "min_budget_quanta": min_budget_quanta,
            "budget_margin_quanta": budget_margin_quanta,
            "max_step_quanta": self._kvcached_active_donor_max_step_quanta,
            "max_safe_shrink_quanta": max_safe,
            "blocked": enabled and max_safe <= 0,
        }

    def _faiss_donor_floor_terms(
        self,
        donor: _ShadowObservation,
        receiver: Optional[_ShadowObservation] = None,
    ) -> Dict[str, Any]:
        is_faiss = donor.handle.caps.donor_floor
        enabled = self._faiss_donor_floor_enabled and is_faiss
        min_budget_quanta = self._faiss_donor_min_budget_quanta
        min_budget_bytes = int(
            math.ceil(min_budget_quanta * float(max(1, self._quantum_bytes)))
        )
        budget_margin_quanta = (
            float(donor.budget_bytes - min_budget_bytes)
            / float(max(1, self._quantum_bytes))
        )
        if enabled:
            max_safe = int(math.floor(budget_margin_quanta))
        else:
            max_safe = _SHADOW_PRICE_MAX_STEP_QUANTA
        max_safe = max(0, max_safe)
        return {
            "enabled": enabled,
            "component": donor.handle.name,
            "is_faiss": is_faiss,
            "has_live_work": self._observation_has_live_work(donor),
            "current_budget_bytes": donor.budget_bytes,
            "min_budget_bytes": min_budget_bytes,
            "min_budget_quanta": min_budget_quanta,
            "budget_margin_quanta": budget_margin_quanta,
            "max_safe_shrink_quanta": max_safe,
            "blocked": enabled and max_safe <= 0,
        }

    def _receiver_min_transfer_quanta(
        self,
        raw_best_n: int,
        first: _ShadowObservation,
        second: _ShadowObservation,
    ) -> int:
        if raw_best_n == 0:
            return _SHADOW_PRICE_INITIAL_STEP_QUANTA
        receiver = first if raw_best_n > 0 else second
        reserve_terms = self._kvcached_receiver_reserve_terms(
            receiver=receiver,
            transfer_quanta=0,
        )
        if not reserve_terms["enabled"]:
            return _SHADOW_PRICE_INITIAL_STEP_QUANTA
        needed_headroom = max(
            0.0,
            reserve_terms["required_headroom_quanta"]
            - reserve_terms["post_headroom_quanta"],
        )
        if needed_headroom <= 0.0:
            return _SHADOW_PRICE_INITIAL_STEP_QUANTA
        return max(
            _SHADOW_PRICE_INITIAL_STEP_QUANTA,
            int(math.ceil(needed_headroom - 1e-9)),
        )

    def _action_guard_terms(
        self,
        first: _ShadowObservation,
        second: _ShadowObservation,
        best_n: float,
        base_score: float,
        best_score: float,
    ) -> Dict[str, Any]:
        if best_n == 0:
            return {
                "enabled": True,
                "blocked": False,
                "blocked_reason": None,
            }

        receiver = first if best_n > 0 else second
        donor = second if best_n > 0 else first
        transfer_quanta = abs(float(best_n))
        relative_gain = self._relative_objective_gain(base_score, best_score)
        finite_terms = self._finite_horizon_gate_terms(
            receiver=receiver,
            donor=donor,
            relative_gain=relative_gain,
        )
        reserve_terms = self._kvcached_receiver_reserve_terms(
            receiver=receiver,
            transfer_quanta=transfer_quanta,
        )

        blocked_reason = None
        if reserve_terms["blocked"]:
            blocked_reason = "kvcached_receiver_reserve_guard"
        elif finite_terms["blocked"]:
            blocked_reason = "finite_horizon_gate"

        return {
            "enabled": True,
            "blocked": blocked_reason is not None,
            "blocked_reason": blocked_reason,
            "receiver_component": receiver.handle.name,
            "donor_component": donor.handle.name,
            "transfer_quanta": transfer_quanta,
            "relative_objective_gain": relative_gain,
            "finite_horizon_gate": finite_terms,
            "kvcached_receiver_reserve": reserve_terms,
        }

    def _finite_horizon_seconds(self) -> float:
        return max(
            self._control_horizon_s(),
            self._control_horizon_s() * self._finite_horizon_multiplier,
        )

    def _finite_horizon_gate_terms(
        self,
        receiver: _ShadowObservation,
        donor: _ShadowObservation,
        relative_gain: float,
    ) -> Dict[str, Any]:
        horizon_s = self._finite_horizon_seconds()
        service_rate = max(1e-9, float(receiver.service_rate))
        arrival_rate = max(0.0, float(receiver.arrival_rate))
        receiver_load = arrival_rate / service_rate
        drain_rate = max(0.0, service_rate - arrival_rate)
        if drain_rate > 1e-9:
            mean_clear_time_s = max(0.0, float(receiver.queue_backlog)) / drain_rate
        else:
            mean_clear_time_s = float("inf")
        projected_arrivals = arrival_rate * horizon_s
        load_gate = receiver_load <= self._finite_horizon_draining_load_threshold
        drain_gate = mean_clear_time_s <= horizon_s
        arrival_gate = (
            projected_arrivals <= self._finite_horizon_min_projected_arrivals
        )
        gain_gate = relative_gain < self._finite_horizon_min_relative_gain
        blocked = (
            self._finite_horizon_gate_enabled
            and load_gate
            and drain_gate
            and arrival_gate
            and gain_gate
        )
        return {
            "enabled": self._finite_horizon_gate_enabled,
            "blocked": blocked,
            "receiver_component": receiver.handle.name,
            "donor_component": donor.handle.name,
            "horizon_s": horizon_s,
            "receiver_arrival_rate_rps": arrival_rate,
            "receiver_service_rate_rps": service_rate,
            "receiver_load": receiver_load,
            "drain_rate_rps": drain_rate,
            "mean_clear_time_s": mean_clear_time_s,
            "projected_arrivals": projected_arrivals,
            "relative_objective_gain": relative_gain,
            "min_relative_gain": self._finite_horizon_min_relative_gain,
            "draining_load_threshold": (
                self._finite_horizon_draining_load_threshold
            ),
            "min_projected_arrivals": (
                self._finite_horizon_min_projected_arrivals
            ),
            "load_gate": load_gate,
            "drain_gate": drain_gate,
            "arrival_gate": arrival_gate,
            "gain_gate": gain_gate,
        }

    def _kvcached_receiver_reserve_terms(
        self,
        receiver: _ShadowObservation,
        transfer_quanta: float,
    ) -> Dict[str, Any]:
        is_kvcached = receiver.handle.caps.receiver_reserve
        enabled = self._kvcached_receiver_reserve_enabled and is_kvcached
        q = float(max(1, self._quantum_bytes))
        candidate_budget = int(
            receiver.budget_bytes
            + float(max(0.0, transfer_quanta)) * self._quantum_bytes
        )
        occupied = max(0.0, float(receiver.used_bytes) + float(receiver.prealloc_bytes))
        post_headroom_quanta = (float(candidate_budget) - occupied) / q

        horizon_s = self._finite_horizon_seconds()
        expected_arrivals = max(0.0, float(receiver.arrival_rate)) * horizon_s
        epsilon = self._kvcached_receiver_reserve_epsilon
        cantelli_z = math.sqrt(max(0.0, (1.0 - epsilon) / epsilon))
        active_work = max(
            1.0,
            float(receiver.in_flight),
            float(receiver.pending),
            float(receiver.running),
            float(receiver.queue_backlog),
        )
        if expected_arrivals > 0.0:
            burst_estimate = cantelli_z * math.sqrt(expected_arrivals) / active_work
        else:
            burst_estimate = 0.0
        burst_headroom_quanta = min(
            self._kvcached_receiver_burst_headroom_cap_quanta,
            burst_estimate,
        )
        required_headroom_quanta = (
            self._kvcached_receiver_min_post_expand_headroom_quanta
            + burst_headroom_quanta
        )
        blocked = enabled and post_headroom_quanta < required_headroom_quanta
        return {
            "enabled": enabled,
            "blocked": blocked,
            "component": receiver.handle.name,
            "is_kvcached": is_kvcached,
            "candidate_budget_bytes": candidate_budget,
            "occupied_bytes": int(occupied),
            "post_headroom_quanta": post_headroom_quanta,
            "min_post_expand_headroom_quanta": (
                self._kvcached_receiver_min_post_expand_headroom_quanta
            ),
            "burst_headroom_quanta": burst_headroom_quanta,
            "burst_headroom_cap_quanta": (
                self._kvcached_receiver_burst_headroom_cap_quanta
            ),
            "required_headroom_quanta": required_headroom_quanta,
            "epsilon": epsilon,
            "cantelli_z": cantelli_z,
            "horizon_s": horizon_s,
            "expected_arrivals": expected_arrivals,
            "active_work": active_work,
        }

    def _donor_guard_terms(
        self,
        n: float,
        first: _ShadowObservation,
        second: _ShadowObservation,
    ) -> Dict[str, Any]:
        if n > 0:
            receiver = first
            donor = second
        else:
            receiver = second
            donor = first

        donor_protected = self._donor_is_protected(donor)
        queue_pressure_allows = (
            receiver.queue_pressure + 1e-9 >= donor.queue_pressure
        )
        base_blocked = donor_protected or not queue_pressure_allows
        censored_terms = self._censored_service_guard_terms(receiver, donor)
        donor_reserve_terms = self._kvcached_donor_reserve_terms(donor)
        active_floor_terms = self._kvcached_active_donor_floor_terms(donor)
        faiss_floor_terms = self._faiss_donor_floor_terms(donor, receiver)

        blocked_reason = None
        if base_blocked:
            if donor_protected:
                blocked_reason = "donor_protected"
            else:
                blocked_reason = "donor_pressure_guard"
        elif censored_terms["blocked"]:
            blocked_reason = "censored_service_guard"
        elif donor_reserve_terms["blocked"]:
            blocked_reason = "kvcached_donor_reserve_guard"
        elif active_floor_terms["blocked"]:
            blocked_reason = "kvcached_active_donor_floor_guard"
        elif faiss_floor_terms["blocked"]:
            blocked_reason = "faiss_donor_floor_guard"

        return {
            "enabled": True,
            "blocked": blocked_reason is not None,
            "blocked_reason": blocked_reason,
            "receiver_component": receiver.handle.name,
            "donor_component": donor.handle.name,
            "transfer_direction_quanta": float(n),
            "donor_protected": donor_protected,
            "queue_pressure_allows": queue_pressure_allows,
            "receiver_queue_pressure": receiver.queue_pressure,
            "donor_queue_pressure": donor.queue_pressure,
            "receiver_tail_queue_pressure": receiver.tail_queue_pressure,
            "donor_tail_queue_pressure": donor.tail_queue_pressure,
            "censored_service_guard": censored_terms,
            "kvcached_donor_reserve": donor_reserve_terms,
            "kvcached_active_donor_floor": active_floor_terms,
            "faiss_donor_floor": faiss_floor_terms,
        }

    def _donor_guard_allows(
        self,
        n: int,
        first: _ShadowObservation,
        second: _ShadowObservation,
    ) -> bool:
        return not self._donor_guard_terms(n, first, second)["blocked"]

    def _tail_observation_quantile(self) -> float:
        return self._tail_latency_quantile

    def _transfer_bounds(
        self,
        first: _ShadowObservation,
        second: _ShadowObservation,
    ) -> tuple[int, int]:
        n_min, n_max = super()._transfer_bounds(first, second)
        if not self._feedback_enabled:
            return n_min, n_max
        if self._feedback_for(first.handle.name).shrink_cooldown > 0:
            n_min = max(n_min, 0)
        if self._feedback_for(second.handle.name).shrink_cooldown > 0:
            n_max = min(n_max, 0)
        return n_min, n_max

    def _transfer_score(
        self,
        first: _ShadowObservation,
        second: _ShadowObservation,
        n: int,
    ) -> float:
        pressure_score = super()._transfer_score(first, second, n)
        return (
            pressure_score
            + self._movement_cost(first, n)
            + self._movement_cost(second, -n)
            + self._direction_regularization_cost(first, second, n)
        )

    def _direction_regularization_cost(
        self,
        first: _ShadowObservation,
        second: _ShadowObservation,
        n: int,
    ) -> float:
        return float(self._direction_regularization_terms(first, second, n)["cost"])

    def _direction_regularization_terms(
        self,
        first: _ShadowObservation,
        second: _ShadowObservation,
        n: float,
    ) -> Dict[str, Any]:
        if n == 0:
            return {
                "enabled": True,
                "direction": None,
                "last_direction": self._last_direction,
                "is_reversal": False,
                "in_dwell": False,
                "seconds_since_last_adjustment": self._seconds_since_last_adjustment(),
                "min_dwell_s": self._direction_min_dwell_ms / 1000.0,
                "relative_deadband": 0.0,
                "absolute_switch_cost": 0.0,
                "base_objective_reference": super()._transfer_score(first, second, 0),
                "tail_emergency_override": None,
                "cost": 0.0,
            }

        direction = self._direction_for_delta(n, first, second)
        receiver = first if n > 0 else second
        donor = second if n > 0 else first
        emergency_terms = self._tail_emergency_terms(receiver, donor)
        last_direction = self._last_direction
        is_reversal = last_direction is not None and direction != last_direction
        elapsed_s = self._seconds_since_last_adjustment()
        min_dwell_s = self._direction_min_dwell_ms / 1000.0
        in_dwell = (
            is_reversal
            and elapsed_s is not None
            and min_dwell_s > 0.0
            and elapsed_s < min_dwell_s
        )

        relative_deadband = 0.0
        if is_reversal and not emergency_terms["active"]:
            relative_deadband += self._direction_hysteresis_relative_gain
            if in_dwell:
                dwell_remaining = (min_dwell_s - float(elapsed_s)) / min_dwell_s
                relative_deadband += (
                    self._direction_dwell_relative_gain
                    * min(1.0, max(0.0, dwell_remaining))
                )

        base_reference = super()._transfer_score(first, second, 0)
        if not math.isfinite(base_reference):
            relative_cost = 0.0
        else:
            relative_cost = relative_deadband * max(1.0, abs(float(base_reference)))
        absolute_cost = (
            self._direction_switch_cost_per_quantum * abs(float(n))
            if is_reversal and not emergency_terms["active"]
            else 0.0
        )
        return {
            "enabled": True,
            "direction": direction,
            "last_direction": last_direction,
            "is_reversal": is_reversal,
            "in_dwell": in_dwell,
            "seconds_since_last_adjustment": elapsed_s,
            "min_dwell_s": min_dwell_s,
            "relative_deadband": relative_deadband,
            "absolute_switch_cost": absolute_cost,
            "base_objective_reference": base_reference,
            "tail_emergency_override": emergency_terms,
            "cost": relative_cost + absolute_cost,
        }

    def _seconds_since_last_adjustment(self) -> Optional[float]:
        if self._last_adjustment_ts is None:
            return None
        now_ts = self._current_eval_ts
        if now_ts is None:
            now_ts = self._clock.monotonic()
        return max(0.0, float(now_ts) - float(self._last_adjustment_ts))

    def _movement_cost(self, obs: _ShadowObservation, delta_quanta: int) -> float:
        terms = self._movement_cost_terms(obs, delta_quanta)
        return float(terms["total_cost"])

    def _n_policy_penalty(self, budgets, observations, base_budgets) -> float:
        """cost-aware: add per-component movement cost (mirrors _transfer_score).

        The movement cost that regularizes the pairwise objective is separable
        per component, so it participates directly in the N-component score.
        """
        q = self._quantum_bytes
        total = 0.0
        for i in range(len(budgets)):
            delta_quanta = (
                float(int(budgets[i]) - int(base_budgets[i])) / float(max(1, q))
            )
            if delta_quanta != 0:
                total += self._movement_cost(observations[i], delta_quanta)
        return total

    def _n_candidate_blocked(self, donor, receiver, budgets, base_budgets) -> bool:
        """cost-aware: v1 guards, plus the active donor-floor guards."""
        if super()._n_candidate_blocked(donor, receiver, budgets, base_budgets):
            return True
        if self._faiss_donor_floor_terms(donor).get("blocked"):
            return True
        if self._kvcached_active_donor_floor_terms(donor).get("blocked"):
            return True
        return False

    def _n_plan_guard(self, observations, transfers, base_total, best_total):
        """cost-aware: v1 action guard + direction-regularization re-score.

        The N plan is suppressed if the v1 action guard blocks it, or if the
        direction-regularization cost (deadband, dwell) for ANY edge makes the
        plan non-improving when added to the score.
        """
        parent = super()._n_plan_guard(observations, transfers, base_total, best_total)
        if parent.get("blocked"):
            return parent
        if not transfers:
            return {"blocked": False}
        obs_by_name = {o.handle.name: o for o in observations}
        total_reg = 0.0
        for t in transfers:
            donor_obs = obs_by_name.get(t.shrink.name)
            receiver_obs = obs_by_name.get(t.expand.name)
            if donor_obs is not None and receiver_obs is not None:
                best_n = float(t.bytes) / float(max(1, self._quantum_bytes))
                total_reg += self._direction_regularization_cost(receiver_obs, donor_obs, best_n)
        if total_reg > 0 and best_total + total_reg >= base_total:
            return {
                "blocked": True,
                "blocked_reason": "direction_regularization",
            }
        return {"blocked": False}

    def _movement_cost_terms(
        self,
        obs: _ShadowObservation,
        delta_quanta: float,
    ) -> Dict[str, float]:
        delta = float(delta_quanta)
        base_expand_cost = self._component_cost(
            obs,
            "expand_cost_per_quantum",
            self._default_expand_cost_per_quantum,
        )
        base_shrink_cost = self._component_cost(
            obs,
            "shrink_cost_per_quantum",
            self._default_shrink_cost_per_quantum,
        )
        quadratic_cost = self._component_cost(
            obs,
            "quadratic_cost_per_quantum_sq",
            self._default_quadratic_cost_per_quantum_sq,
        )
        feedback_terms = self._feedback_terms(obs) if self._feedback_enabled else {
            "expand_benefit_credit_per_quantum": 0.0,
            "expand_harm_penalty_per_quantum": 0.0,
            "shrink_harm_penalty_per_quantum": 0.0,
            "samples": 0.0,
            "shrink_cooldown": 0.0,
        }
        expand_cost = max(
            0.0,
            base_expand_cost
            + feedback_terms["expand_harm_penalty_per_quantum"]
            - feedback_terms["expand_benefit_credit_per_quantum"],
        )
        shrink_cost = max(
            0.0,
            base_shrink_cost
            + feedback_terms["shrink_harm_penalty_per_quantum"],
        )
        if delta > 0.0:
            linear_cost = delta * expand_cost
        else:
            linear_cost = (-delta) * shrink_cost
        quadratic = 0.5 * quadratic_cost * delta * delta
        return {
            "delta_quanta": delta,
            "base_expand_cost_per_quantum": base_expand_cost,
            "base_shrink_cost_per_quantum": base_shrink_cost,
            "expand_cost_per_quantum": expand_cost,
            "shrink_cost_per_quantum": shrink_cost,
            "quadratic_cost_per_quantum_sq": quadratic_cost,
            "feedback_expand_benefit_credit_per_quantum": feedback_terms[
                "expand_benefit_credit_per_quantum"
            ],
            "feedback_expand_harm_penalty_per_quantum": feedback_terms[
                "expand_harm_penalty_per_quantum"
            ],
            "feedback_shrink_harm_penalty_per_quantum": feedback_terms[
                "shrink_harm_penalty_per_quantum"
            ],
            "feedback_samples": feedback_terms["samples"],
            "feedback_shrink_cooldown": feedback_terms["shrink_cooldown"],
            "linear_cost": linear_cost,
            "quadratic_cost": quadratic,
            "total_cost": linear_cost + quadratic,
        }

    def _component_cost(
        self,
        obs: _ShadowObservation,
        suffix: str,
        default: float,
    ) -> float:
        component_type = getattr(
            obs.handle.component_type,
            "value",
            str(obs.handle.component_type),
        )
        for key in (
            f"{obs.handle.name}.{suffix}",
            f"{component_type}.{suffix}",
            suffix,
        ):
            if key in self._raw_cost_config:
                return self._nonnegative_float(self._raw_cost_config.get(key), default)
        return max(0.0, float(default))

    @staticmethod
    def _nonnegative_float(value: Any, default: float) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            parsed = float(default)
        if not math.isfinite(parsed):
            return max(0.0, float(default))
        return max(0.0, parsed)

    def _extra_decision_metadata(
        self,
        first: _ShadowObservation,
        second: _ShadowObservation,
        best_n: int,
    ) -> Dict[str, Any]:
        if best_n > 0:
            receiver = first
            donor = second
            receiver_delta = best_n
            donor_delta = -best_n
        else:
            receiver = second
            donor = first
            receiver_delta = -best_n
            donor_delta = best_n

        receiver_terms = self._movement_cost_terms(receiver, receiver_delta)
        donor_terms = self._movement_cost_terms(donor, donor_delta)
        transfer_quanta = abs(int(best_n))
        linear_deadband = (
            donor_terms["shrink_cost_per_quantum"]
            + receiver_terms["expand_cost_per_quantum"]
        )
        quadratic_deadband = 0.5 * float(transfer_quanta) * (
            donor_terms["quadratic_cost_per_quantum_sq"]
            + receiver_terms["quadratic_cost_per_quantum_sq"]
        )
        receiver_candidate_budget = (
            receiver.budget_bytes + receiver_delta * self._quantum_bytes
        )
        donor_candidate_budget = donor.budget_bytes + donor_delta * self._quantum_bytes
        receiver_tail_terms = self._tail_objective_terms(
            receiver, receiver_candidate_budget
        )
        donor_tail_terms = self._tail_objective_terms(
            donor, donor_candidate_budget
        )
        receiver_reserve_objective = (
            self._kvcached_receiver_reserve_objective_terms(
                receiver, receiver_candidate_budget
            )
        )
        donor_reserve_objective = self._kvcached_receiver_reserve_objective_terms(
            donor, donor_candidate_budget
        )
        return {
            "cost_model": {
                "type": "component_scaling_cost_with_online_feedback",
                "unit": "objective_cost_per_budget_quantum",
                "budget_quantum_bytes": self._quantum_bytes,
                "receiver_component": receiver.handle.name,
                "donor_component": donor.handle.name,
                "transfer_quanta": transfer_quanta,
                "receiver_terms": receiver_terms,
                "donor_terms": donor_terms,
                "movement_cost": (
                    receiver_terms["total_cost"] + donor_terms["total_cost"]
                ),
                "marginal_deadband_per_quantum": (
                    linear_deadband + quadratic_deadband
                ),
                "linear_deadband_per_quantum": linear_deadband,
                "quadratic_deadband_per_quantum": quadratic_deadband,
            },
            "directional_regularization_model": self._direction_regularization_terms(
                first, second, best_n
            ),
            "tail_latency_model": {
                "type": "rolling_quantile_cvar_excess",
                "target": "avg_plus_p90_latency_pressure",
                "tail_quantile": self._tail_latency_quantile,
                "tail_latency_weight": self._tail_latency_weight,
                "tail_min_relative_backlog": self._tail_min_relative_backlog,
                "tail_pressure_sensitivity_cap": (
                    self._tail_pressure_sensitivity_cap
                ),
                "aggressive_step_enabled": self._tail_aggressive_step_enabled,
                "aggressive_step_min_quanta": (
                    self._tail_aggressive_step_min_quanta
                ),
                "aggressive_step_max_quanta": (
                    self._tail_aggressive_step_max_quanta
                ),
                "receiver_terms": receiver_tail_terms,
                "donor_terms": donor_tail_terms,
                "tail_emergency": self._tail_emergency_terms(receiver, donor),
                "censored_service_guard": self._censored_service_guard_terms(
                    receiver, donor
                ),
                "donor_reserve": self._kvcached_donor_reserve_terms(donor),
                "kvcached_active_donor_floor": (
                    self._kvcached_active_donor_floor_terms(donor)
                ),
                "donor_floor": self._faiss_donor_floor_terms(donor, receiver),
            },
            "reserve_objective_model": {
                "type": "kvcached_safety_stock_shortage_penalty",
                "receiver_terms": receiver_reserve_objective,
                "donor_terms": donor_reserve_objective,
            },
            "online_feedback_model": {
                "enabled": self._feedback_enabled,
                "counterfactual_enabled": self._feedback_counterfactual_enabled,
                "last_update": self._last_feedback_update,
                "receiver_feedback": self._feedback_metadata(receiver.handle.name),
                "donor_feedback": self._feedback_metadata(donor.handle.name),
            },
        }


class RuntimeScalingExecutor:
    """Apply runtime scaling decisions through a safe paired budget move."""

    def __init__(
        self,
        event_recorder: Callable[[ScalingEvent], None],
        budget_applier: Callable[[ComponentHandle, int], bool],
        pending_shrink_processor: Optional[Callable[[], bool]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
        clock: Optional[Clock] = None,
    ):
        self._event_recorder = event_recorder
        self._budget_applier = budget_applier
        self._pending_shrink_processor = pending_shrink_processor
        self._should_stop = should_stop or (lambda: False)
        self._clock = clock or SystemClock()

    def has_pending_capacity_release(self) -> bool:
        if self._pending_shrink_processor is None:
            return False
        try:
            return bool(self._pending_shrink_processor())
        except Exception:
            logger.debug("Runtime scaling pending-shrink processing failed", exc_info=True)
            return False

    def execute(
        self,
        decision: RuntimeScalingDecision,
        strategy: RuntimeScalingStrategy,
    ) -> RuntimeScalingResult:
        if self.has_pending_capacity_release():
            return self._suppress(decision, "pending_shrink")

        if len(decision.transfers) > 1:
            return self._execute_transfer_plan(decision)

        shrink_target = decision.shrink_target
        expand_target = decision.expand_target
        try:
            shrink_current = self._desired_budget_for_decision(shrink_target)
            expand_current = self._desired_budget_for_decision(expand_target)
        except Exception as exc:
            return self._suppress(decision, "budget_read_failed", str(exc))

        requested = int(decision.requested_bytes)
        if isinstance(strategy, GradualRuntimeScalingStrategy):
            faiss_budget = (
                expand_current
                if expand_target.caps.migratable
                else shrink_current
            )
            llm_budget = (
                expand_current
                if (
                    expand_target.caps.participates_in_elastic_transfer
                    and not expand_target.caps.migratable
                )
                else shrink_current
            )
            requested = strategy.bounded_request_bytes(faiss_budget, llm_budget)

        shrink_room = shrink_current - int(shrink_target.memory_config.min_guarantee or 0)
        max_limit = int(expand_target.memory_config.max_limit)
        max_room = max_limit - expand_current
        try:
            ceiling = int(expand_target.connector.get_expand_ceiling())
        except Exception:
            ceiling = max_limit
        ceiling_room = ceiling - expand_current if ceiling > 0 else max_room
        move_bytes = min(requested, shrink_room, max_room, ceiling_room)

        metadata = {
            **decision.metadata,
            "strategy": decision.strategy,
            "requested_bytes": int(decision.requested_bytes),
            "bounded_requested_bytes": int(requested),
            "shrink_component": shrink_target.name,
            "expand_component": expand_target.name,
            "shrink_current_budget": int(shrink_current),
            "expand_current_budget": int(expand_current),
            "move_bytes": int(max(0, move_bytes)),
        }

        if move_bytes < _MIN_EFFECTIVE_ADJUSTMENT_BYTES:
            return self._suppress(
                decision,
                "move_too_small",
                metadata=metadata,
                applied_bytes=0,
            )

        return self._execute_move(
            decision=decision,
            shrink_current=shrink_current,
            expand_current=expand_current,
            move_bytes=int(move_bytes),
            metadata=metadata,
        )

    def _plan_event(
        self,
        handle: ComponentHandle,
        bytes_changed: int,
        reason: str,
        success: bool,
        metadata: Dict[str, Any],
        error_message: Optional[str] = None,
    ) -> None:
        self._record_event(
            component_name=handle.name,
            bytes_changed=bytes_changed,
            reason=reason,
            priority=handle.memory_config.priority_tier,
            success=success,
            error_message=error_message,
            metadata=metadata,
        )

    def _execute_transfer_plan(
        self,
        decision: RuntimeScalingDecision,
    ) -> RuntimeScalingResult:
        """Execute a multi-donor/multi-receiver plan with a release ledger.

        Shrinks all donors first, waits for each donor's actual budget to
        acknowledge the release, then grows each receiver only by debiting
        acknowledged, unspent donor bytes (release-before-grow; no
        double-claimed slack). Rolls back conservatively on failure.
        """
        q_min = _MIN_EFFECTIVE_ADJUSTMENT_BYTES
        donors: Dict[str, ComponentHandle] = {}
        receivers: Dict[str, ComponentHandle] = {}
        planned_release: Dict[str, int] = defaultdict(int)
        edges = []  # (donor_name, receiver_name, bytes) in plan order
        for t in decision.transfers:
            donors[t.shrink.name] = t.shrink
            receivers[t.expand.name] = t.expand
            planned_release[t.shrink.name] += int(t.bytes)
            edges.append((t.shrink.name, t.expand.name, int(t.bytes)))

        base_meta = {
            **decision.metadata,
            "strategy": decision.strategy,
            "plan_transfers": len(decision.transfers),
        }

        # Read current desired budgets; clamp planned release by donor floor.
        donor_current: Dict[str, int] = {}
        for name, handle in donors.items():
            try:
                cur = self._desired_budget_for_decision(handle)
            except Exception as exc:
                return self._suppress(decision, "budget_read_failed", str(exc))
            donor_current[name] = int(cur)
            floor = int(handle.memory_config.min_guarantee or 0)
            planned_release[name] = min(planned_release[name], max(0, int(cur) - floor))

        # --- Phase 1: shrink all donors first, then acknowledge each release. ---
        acknowledged: Dict[str, int] = {}
        for name, handle in donors.items():
            rel = planned_release[name]
            if rel < q_min:
                acknowledged[name] = 0
                continue
            target = donor_current[name] - rel
            try:
                converged = self._set_component_budget(handle, target)
            except Exception as exc:
                self._plan_event(handle, 0, "shrink_failed", False, base_meta, str(exc))
                acknowledged[name] = 0
                continue
            if not converged:
                self._plan_event(handle, -rel, "shrink_timeout", False, base_meta)
                acknowledged[name] = 0
                continue
            self._plan_event(handle, -rel, "shrink_success", True, base_meta)
            if self._wait_for_release(handle, target):
                acknowledged[name] = rel
            else:
                self._plan_event(
                    handle, -rel, "actual_budget_not_released", False, base_meta
                )
                acknowledged[name] = 0
                # Attempt rollback to the donor's previous budget.
                try:
                    self._set_component_budget(handle, int(donor_current[name]))
                except Exception:
                    pass

        # Re-check pending capacity release BEFORE any receiver grow (design
        # spec §5: "receiver grow prohibited while has_pending_capacity_release").
        if self.has_pending_capacity_release():
            return RuntimeScalingResult(
                True, False, 0, "pending_shrink_before_expand",
                "pending capacity release appeared after donor waits",
            )

        # --- Phase 2: grow receivers by debiting acknowledged, unspent bytes. ---
        spent: Dict[str, int] = defaultdict(int)
        receiver_grant: Dict[str, int] = defaultdict(int)
        receiver_funding: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for donor_name, recv_name, want in edges:
            avail = acknowledged.get(donor_name, 0) - spent[donor_name]
            debit = min(want, max(0, avail))
            if debit <= 0:
                continue
            spent[donor_name] += debit
            receiver_grant[recv_name] += debit
            receiver_funding[recv_name][donor_name] += debit

        def _rollback_entire_plan(
            successful_grows: "list[tuple[str, ComponentHandle, int]]",
        ) -> RuntimeScalingResult:
            """Roll back ALL successful receivers + ALL acknowledged donors.

            Donors are restored ONLY if every receiver rollback converged. If any
            receiver remains expanded/unknown (rollback returned False or raised),
            donors stay shrunk so total bytes cannot exceed the initial pool.
            """
            all_recv_ok = True
            for rn, rh, prev in successful_grows:
                try:
                    ok = self._set_component_budget(rh, prev)
                    if ok:
                        self._plan_event(rh, 0, "rollback_receiver", True, base_meta)
                    else:
                        self._plan_event(rh, 0, "rollback_receiver_failed", False, base_meta)
                        all_recv_ok = False
                except Exception:
                    self._plan_event(rh, 0, "rollback_receiver_failed", False, base_meta)
                    all_recv_ok = False
            if all_recv_ok:
                for dn, dh in donors.items():
                    if acknowledged.get(dn, 0) > 0:
                        try:
                            ok = self._set_component_budget(dh, int(donor_current[dn]))
                            if ok:
                                self._plan_event(dh, 0, "rollback_donor", True, base_meta)
                            else:
                                self._plan_event(dh, 0, "rollback_donor_failed", False, base_meta)
                        except Exception:
                            self._plan_event(dh, 0, "rollback_donor_failed", False, base_meta)
            reason = "plan_rollback" if all_recv_ok else "plan_rollback_conservative"
            return RuntimeScalingResult(True, False, 0, reason)

        applied_bytes = 0
        successful_grows: "list[tuple[str, ComponentHandle, int]]" = []
        plan_failed = False
        failed_receiver: "Optional[tuple[str, ComponentHandle, int]]" = None
        for recv_name, grant in receiver_grant.items():
            if grant < q_min:
                continue
            handle = receivers[recv_name]
            try:
                cur = int(self._desired_budget_for_decision(handle))
            except Exception:
                continue
            max_limit = int(handle.memory_config.max_limit)
            try:
                ceiling = int(handle.connector.get_expand_ceiling())
            except Exception:
                ceiling = max_limit
            cap = min(max_limit, ceiling if ceiling > 0 else max_limit)
            new_budget = min(cur + grant, cap)
            grow = new_budget - cur
            if grow < q_min:
                continue
            try:
                converged = self._set_component_budget(handle, new_budget)
            except Exception as exc:
                self._plan_event(handle, 0, "expand_failed", False, base_meta, str(exc))
                failed_receiver = (recv_name, handle, cur)
                plan_failed = True
                break
            if not converged:
                self._plan_event(handle, grow, "expand_timeout", False, base_meta)
                failed_receiver = (recv_name, handle, cur)
                plan_failed = True
                break
            self._plan_event(handle, grow, "expand_success", True, base_meta)
            applied_bytes += grow
            successful_grows.append((recv_name, handle, cur))

        if plan_failed:
            # Roll back the FAILED receiver first (its applier may have mutated
            # the budget before reporting non-convergence), then the rest.
            # If the failed receiver's rollback itself doesn't converge, the
            # plan rollback is conservative (donors stay shrunk).
            failed_recv_ok = True
            if failed_receiver is not None:
                fn, fh, fprev = failed_receiver
                try:
                    ok = self._set_component_budget(fh, fprev)
                    if ok:
                        self._plan_event(fh, 0, "rollback_failed_receiver", True, base_meta)
                    else:
                        self._plan_event(fh, 0, "rollback_failed_receiver_failed", False, base_meta)
                        failed_recv_ok = False
                except Exception:
                    self._plan_event(fh, 0, "rollback_failed_receiver_failed", False, base_meta)
                    failed_recv_ok = False
            if not failed_recv_ok:
                # Failed receiver couldn't be restored: leave donors shrunk
                # (conservative under-allocation) rather than over-allocating.
                return RuntimeScalingResult(True, False, 0, "plan_rollback_conservative")
            return _rollback_entire_plan(successful_grows)

        # Ledger invariant: 0 <= spent <= acknowledged <= planned (per donor).
        for name in donors:
            assert 0 <= spent[name] <= acknowledged.get(name, 0) <= planned_release[name]

        success = applied_bytes > 0
        return RuntimeScalingResult(
            True, success, applied_bytes,
            "plan_executed" if success else "plan_no_effect",
        )

    def _execute_move(
        self,
        decision: RuntimeScalingDecision,
        shrink_current: int,
        expand_current: int,
        move_bytes: int,
        metadata: Dict[str, Any],
    ) -> RuntimeScalingResult:
        shrink_target = decision.shrink_target
        expand_target = decision.expand_target
        new_shrink_budget = shrink_current - move_bytes

        def emit(
            handle: ComponentHandle,
            bytes_changed: int,
            reason: str,
            success: bool,
            error_message: Optional[str] = None,
        ) -> None:
            self._record_event(
                component_name=handle.name,
                bytes_changed=bytes_changed,
                reason=reason,
                priority=handle.memory_config.priority_tier,
                success=success,
                error_message=error_message,
                metadata=metadata,
            )

        def rollback(handle: ComponentHandle, old_budget: int, reason: str) -> None:
            try:
                ok = self._set_component_budget(handle, int(old_budget))
                emit(
                    handle,
                    0,
                    "rollback_success" if ok else "rollback_timeout",
                    bool(ok),
                    None if ok else reason,
                )
            except Exception as exc:
                emit(handle, 0, "rollback_failed", False, f"{reason}: {exc}")

        try:
            shrink_converged = self._set_component_budget(
                shrink_target, new_shrink_budget
            )
        except Exception as exc:
            emit(shrink_target, 0, "shrink_failed", False, str(exc))
            return RuntimeScalingResult(True, False, 0, "shrink_failed", str(exc))

        if not shrink_converged:
            emit(shrink_target, -move_bytes, "shrink_timeout", False)
            return RuntimeScalingResult(
                True, False, 0, "shrink_timeout", "shrink did not converge"
            )

        emit(shrink_target, -move_bytes, "shrink_success", True)

        if not self._wait_for_release(shrink_target, new_shrink_budget):
            emit(
                shrink_target,
                -move_bytes,
                "actual_budget_not_released",
                False,
                f"target={new_shrink_budget}",
            )
            return RuntimeScalingResult(
                True,
                False,
                0,
                "actual_budget_not_released",
                "actual capacity remained above target",
            )

        if self.has_pending_capacity_release():
            return RuntimeScalingResult(
                True,
                False,
                0,
                "pending_shrink_before_expand",
                "pending shrink remains before expand",
            )

        new_expand_budget = expand_current + move_bytes
        if new_expand_budget < int(expand_target.memory_config.min_guarantee or 0):
            emit(expand_target, 0, "expand_below_min_guarantee", False)
            rollback(shrink_target, shrink_current, "expand_below_min_guarantee")
            return RuntimeScalingResult(True, False, 0, "expand_below_min_guarantee")
        if new_expand_budget < expand_current:
            emit(expand_target, 0, "expand_regression_blocked", False)
            rollback(shrink_target, shrink_current, "expand_regression_blocked")
            return RuntimeScalingResult(True, False, 0, "expand_regression_blocked")

        try:
            expand_converged = self._set_component_budget(
                expand_target, new_expand_budget
            )
        except Exception as exc:
            emit(expand_target, 0, "expand_failed", False, str(exc))
            rollback(expand_target, expand_current, "expand_failed")
            rollback(shrink_target, shrink_current, "expand_failed")
            return RuntimeScalingResult(True, False, 0, "expand_failed", str(exc))

        if not expand_converged:
            rollback(expand_target, expand_current, "expand_did_not_converge")
            rollback(shrink_target, shrink_current, "expand_did_not_converge")

        emit(
            expand_target,
            move_bytes,
            "expand_success" if expand_converged else "expand_timeout",
            bool(expand_converged),
        )
        return RuntimeScalingResult(
            True,
            bool(expand_converged),
            move_bytes if expand_converged else 0,
            "expand_success" if expand_converged else "expand_timeout",
        )

    def _wait_for_release(self, handle: ComponentHandle, target_budget: int) -> bool:
        try:
            if self._should_stop():
                return False
            actual = self._actual_budget_for_capacity_check(handle)
            if actual <= target_budget + _ACTUAL_BUDGET_TOLERANCE_BYTES:
                return True
            deadline = self._clock.monotonic() + 5.0
            while self._clock.monotonic() < deadline and not self._should_stop():
                time.sleep(0.2)
                if self._should_stop():
                    return False
                actual = self._actual_budget_for_capacity_check(handle)
                if actual <= target_budget + _ACTUAL_BUDGET_TOLERANCE_BYTES:
                    return True
            return False
        except Exception:
            return True

    def _suppress(
        self,
        decision: RuntimeScalingDecision,
        reason: str,
        error_message: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        applied_bytes: int = 0,
    ) -> RuntimeScalingResult:
        self._record_event(
            component_name=decision.expand_target.name,
            bytes_changed=0,
            reason=reason,
            priority=decision.expand_target.memory_config.priority_tier,
            success=False,
            error_message=error_message,
            metadata=metadata
            or {
                **decision.metadata,
                "strategy": decision.strategy,
                "requested_bytes": int(decision.requested_bytes),
            },
        )
        return RuntimeScalingResult(False, False, applied_bytes, reason, error_message)

    def _set_component_budget(self, handle: ComponentHandle, budget_bytes: int) -> bool:
        return bool(self._budget_applier(handle, int(budget_bytes)))

    def _read_budget_snapshot(self, handle: ComponentHandle) -> Optional[BudgetSnapshot]:
        getter = getattr(handle.connector, "get_budget_snapshot", None)
        if not callable(getter):
            return None
        try:
            snapshot = getter()
        except Exception:
            logger.debug("get_budget_snapshot failed for %s", handle.name, exc_info=True)
            return None
        return snapshot if isinstance(snapshot, BudgetSnapshot) else None

    def _desired_budget_for_decision(self, handle: ComponentHandle) -> int:
        snapshot = self._read_budget_snapshot(handle)
        if snapshot is not None:
            if handle.caps.uses_per_device_budget and snapshot.per_device_desired:
                values = [
                    int(v) for v in snapshot.per_device_desired.values() if int(v) > 0
                ]
                if values:
                    return max(values)
            return int(snapshot.desired_budget_bytes)
        return int(handle.connector.get_current_budget())

    def _actual_budget_for_capacity_check(self, handle: ComponentHandle) -> int:
        snapshot = self._read_budget_snapshot(handle)
        if snapshot is not None:
            if handle.caps.uses_per_device_budget and snapshot.per_device_actual:
                return max(int(v) for v in snapshot.per_device_actual.values())
            return int(snapshot.actual_budget_bytes)
        info = handle.connector.get_memory_stats()
        return int(info.used_bytes) + int(info.prealloc_bytes)

    def _record_event(
        self,
        component_name: str,
        bytes_changed: int,
        reason: str,
        priority: Optional[PriorityTier],
        success: bool,
        error_message: Optional[str],
        metadata: Dict[str, Any],
    ) -> None:
        metadata = dict(metadata)
        metadata.setdefault("strategy", metadata.get("strategy"))
        event = ScalingEvent(
            timestamp=datetime.now(),
            event_type="runtime_adjust",
            component_name=component_name,
            bytes_changed=bytes_changed,
            reason=reason,
            priority=priority,
            success=success,
            error_message=error_message,
            decision_metadata=metadata,
        )
        try:
            self._event_recorder(event)
        except Exception:
            logger.debug("Failed to record runtime scaling event", exc_info=True)


def create_runtime_scaling_strategy(
    name: str,
    registry: ComponentRegistry,
    config: Optional[Dict[str, Any]] = None,
    resource_monitor: Optional[Any] = None,
    clock: Optional[Clock] = None,
) -> RuntimeScalingStrategy:
    normalized = (name or "none").strip().lower()
    if normalized == "gradual":
        return GradualRuntimeScalingStrategy(registry, config, clock=clock)
    if normalized in {"shadow-price", "shadow_price"}:
        return ShadowPriceRuntimeScalingStrategy(
            registry, config, resource_monitor=resource_monitor, clock=clock
        )
    if normalized in {"shadow-price-v1", "shadow_price_v1"}:
        return ShadowPriceV1RuntimeScalingStrategy(
            registry, config, resource_monitor=resource_monitor, clock=clock
        )
    if normalized in {
        "cost-aware-gmm",
        "cost_aware_gmm",
        "shadow-price-v2",
        "shadow_price_v2",
    }:
        return CostAwareGMMRuntimeScalingStrategy(
            registry, config, resource_monitor=resource_monitor, clock=clock
        )
    raise ValueError(f"Unknown runtime scaling strategy: {name}")


class RuntimeScalingService:
    """Owns the background runtime scaling loop for one strategy."""

    def __init__(
        self,
        registry: ComponentRegistry,
        strategy_name: str,
        config: Optional[Dict[str, Any]],
        event_recorder: Callable[[ScalingEvent], None],
        budget_applier: Callable[[ComponentHandle, int], bool],
        pending_shrink_processor: Optional[Callable[[], bool]] = None,
        resource_monitor: Optional[Any] = None,
        clock: Optional[Clock] = None,
    ):
        raw_config = dict(config or {})
        clock = clock or SystemClock()
        self._clock = clock
        trace_path = str(
            raw_config.get("decision_trace_path")
            or raw_config.get("runtime_scaling_trace_path")
            or ""
        ).strip()
        trace_enabled = _runtime_scaling_bool_config(
            raw_config.get("decision_trace_enabled"), bool(trace_path)
        )
        self._strategy = create_runtime_scaling_strategy(
            strategy_name, registry, raw_config, resource_monitor=resource_monitor,
            clock=clock,
        )
        self._stop_event = threading.Event()
        self._executor = RuntimeScalingExecutor(
            event_recorder=event_recorder,
            budget_applier=budget_applier,
            pending_shrink_processor=pending_shrink_processor,
            should_stop=self._stop_event.is_set,
            clock=clock,
        )
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        self._decision_trace_writer = (
            _RuntimeScalingDecisionTraceWriter(trace_path)
            if trace_enabled and trace_path
            else None
        )
        self._decision_trace_path = (
            self._decision_trace_writer.path
            if self._decision_trace_writer is not None
            else trace_path
        )
        self._tick_seq = 0

    @property
    def strategy_name(self) -> str:
        return self._strategy.name

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run,
                daemon=True,
                name=f"RuntimeScaling-{self._strategy.name}",
            )
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        with self._lock:
            self._stop_event.set()
            thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
        with self._lock:
            self._thread = None
        if self._decision_trace_writer is not None:
            self._decision_trace_writer.close()

    def tick_once(self) -> Optional[RuntimeScalingResult]:
        started = self._clock.monotonic()
        tick_seq = self._next_tick_seq()
        decision: Optional[RuntimeScalingDecision] = None
        result: Optional[RuntimeScalingResult] = None
        try:
            if self._executor.has_pending_capacity_release():
                self._write_decision_trace(
                    tick_seq=tick_seq,
                    reason="pending_capacity_release",
                    started_monotonic=started,
                    decision=None,
                    result=None,
                )
                return None
            decision = self._strategy.evaluate()
            if decision is None:
                self._write_decision_trace(
                    tick_seq=tick_seq,
                    reason="no_decision",
                    started_monotonic=started,
                    decision=None,
                    result=None,
                )
                return None
            result = self._executor.execute(decision, self._strategy)
            self._strategy.on_action_result(decision, result)
            self._write_decision_trace(
                tick_seq=tick_seq,
                reason=result.reason or "decision_executed",
                started_monotonic=started,
                decision=decision,
                result=result,
            )
            return result
        except Exception as exc:
            self._write_decision_trace(
                tick_seq=tick_seq,
                reason="tick_exception",
                started_monotonic=started,
                decision=decision,
                result=result,
                error_message=str(exc),
            )
            raise

    def get_state(self) -> Dict[str, Any]:
        thread_alive = self._thread is not None and self._thread.is_alive()
        return {
            "enabled": True,
            "strategy": self._strategy.name,
            "running": thread_alive,
            "config": self._strategy.get_config(),
            "state": self._strategy.get_state(),
            "decision_trace": {
                "enabled": self._decision_trace_writer is not None,
                "path": self._decision_trace_path or None,
                "tick_count": self._tick_seq,
            },
        }

    def _run(self) -> None:
        interval_s = max(0.001, self._strategy.tick_interval_ms / 1000.0)
        while not self._stop_event.is_set():
            try:
                self.tick_once()
            except Exception:
                logger.debug("Runtime scaling tick failed", exc_info=True)
            self._stop_event.wait(interval_s)

    def _next_tick_seq(self) -> int:
        with self._lock:
            self._tick_seq += 1
            return self._tick_seq

    def _write_decision_trace(
        self,
        tick_seq: int,
        reason: str,
        started_monotonic: float,
        decision: Optional[RuntimeScalingDecision],
        result: Optional[RuntimeScalingResult],
        error_message: Optional[str] = None,
    ) -> None:
        writer = self._decision_trace_writer
        if writer is None:
            return
        record = {
            "record_type": "runtime_scaling_tick",
            "timestamp_utc": datetime.utcnow().isoformat(timespec="milliseconds") + "Z",
            "tick": int(tick_seq),
            "strategy": self._strategy.name,
            "reason": reason,
            "decision_present": decision is not None,
            "decision": self._decision_to_trace(decision),
            "result": self._result_to_trace(result),
            "state": self._safe_strategy_state(),
            "elapsed_ms": (self._clock.monotonic() - started_monotonic) * 1000.0,
        }
        if error_message is not None:
            record["error_message"] = error_message
        try:
            writer.write(record)
        except Exception:
            logger.debug("Failed to write runtime scaling decision trace", exc_info=True)

    def _safe_strategy_state(self) -> Dict[str, Any]:
        try:
            return self._strategy.get_state()
        except Exception as exc:
            return {"state_error": str(exc)}

    @staticmethod
    def _decision_to_trace(
        decision: Optional[RuntimeScalingDecision],
    ) -> Optional[Dict[str, Any]]:
        if decision is None:
            return None
        return {
            "strategy": decision.strategy,
            "shrink_target": decision.shrink_target.name,
            "expand_target": decision.expand_target.name,
            "requested_bytes": int(decision.requested_bytes),
            "direction": decision.direction,
            "reason": decision.reason,
            "metadata": decision.metadata,
        }

    @staticmethod
    def _result_to_trace(
        result: Optional[RuntimeScalingResult],
    ) -> Optional[Dict[str, Any]]:
        if result is None:
            return None
        return {
            "attempted": bool(result.attempted),
            "success": bool(result.success),
            "applied_bytes": int(result.applied_bytes),
            "reason": result.reason,
            "error_message": result.error_message,
        }
