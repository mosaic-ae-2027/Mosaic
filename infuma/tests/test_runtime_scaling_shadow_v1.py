"""Deterministic smoke coverage for the shadow-price-v1 runtime strategy."""

from datetime import datetime

from infuma.registry import ComponentHandle, ComponentRegistry
from infuma.runtime_scaling import RuntimeScalingResult, create_runtime_scaling_strategy
from infuma.types import (
    ComponentType,
    MemoryConfig,
    MemoryInfo,
    PriorityTier,
    ServingInfo,
    ShmIpcConfig,
)


_GIB = 1024 ** 3


class _RuntimeConnector:
    def __init__(self, memory: MemoryInfo, snapshots: list[ServingInfo]):
        self._memory = memory
        self._snapshots = snapshots
        self._index = 0

    def get_memory_stats(self):
        return self._memory

    def get_serving_info(self):
        idx = min(self._index, len(self._snapshots) - 1)
        self._index += 1
        return self._snapshots[idx]

    def get_expand_ceiling(self):
        return 8 * _GIB


class _HistoryMonitor:
    """Force the strategy to use connector-local ServingInfo diffs."""

    def get_serving_history(self, name, since=None):
        return []


def _serving(arrival: int, completion: int, pending: int, ts_s: int) -> ServingInfo:
    return ServingInfo(
        serving_enabled=1,
        sample_interval_ms=1000,
        arrival_count=arrival,
        completion_count=completion,
        pending_count=pending,
        batch_count=completion,
        last_batch_latency_us=100_000,
        last_update_ts_us=ts_s * 1_000_000,
    )


def _register(registry, name, component_type, budget_gib, snapshots):
    memory_config = MemoryConfig(
        min_guarantee=1 * _GIB,
        max_limit=8 * _GIB,
        priority_tier=PriorityTier.NORMAL,
    )
    handle = ComponentHandle(
        name=name,
        component_type=component_type,
        connector=_RuntimeConnector(
            MemoryInfo(
                total_bytes=budget_gib * _GIB,
                used_bytes=max(1, budget_gib // 2) * _GIB,
                prealloc_bytes=0,
            ),
            snapshots,
        ),
        memory_config=memory_config,
        ipc_config=ShmIpcConfig(),
        registered_at=datetime.now(),
        metadata={},
    )
    registry._components[name] = handle
    return handle


def test_shadow_price_v1_moves_budget_to_high_clear_time_pressure_component():
    registry = ComponentRegistry()
    _register(
        registry,
        "faiss",
        ComponentType.FAISS,
        budget_gib=2,
        snapshots=[
            _serving(0, 0, 0, 1),
            _serving(30, 10, 20, 2),
            _serving(60, 20, 40, 3),
        ],
    )
    _register(
        registry,
        "kvcached",
        ComponentType.KVCACHED,
        budget_gib=7,
        snapshots=[
            _serving(0, 0, 0, 1),
            _serving(10, 10, 0, 2),
            _serving(20, 20, 0, 3),
        ],
    )

    strategy = create_runtime_scaling_strategy(
        "shadow-price-v1",
        registry,
        config={"check_interval_ms": 1000},
        resource_monitor=_HistoryMonitor(),
    )

    assert strategy.evaluate(now=0.0) is None
    assert strategy.evaluate(now=1.0) is None
    decision = strategy.evaluate(now=4.0)

    assert decision is not None
    assert decision.strategy == "shadow-price-v1"
    assert decision.expand_target.name == "faiss"
    assert decision.shrink_target.name == "kvcached"
    assert decision.requested_bytes >= 256 * 1024 ** 2
    assert decision.reason == "shadow_price_v1_objective"
    assert decision.metadata["objective"] == "min_expected_clear_time_pressure_square"
    faiss_pressure = decision.metadata["component_scores"]["faiss"]["queue_pressure"]
    kv_pressure = decision.metadata["component_scores"]["kvcached"]["queue_pressure"]
    assert faiss_pressure > kv_pressure


def test_runtime_scaling_factory_accepts_shadow_price_v1_alias():
    strategy = create_runtime_scaling_strategy(
        "shadow_price_v1",
        ComponentRegistry(),
        config={"check_interval_ms": 1000},
    )

    assert strategy.name == "shadow-price-v1"


def _make_faiss_pressure_registry():
    registry = ComponentRegistry()
    _register(
        registry,
        "faiss",
        ComponentType.FAISS,
        budget_gib=2,
        snapshots=[
            _serving(0, 0, 0, 1),
            _serving(30, 10, 20, 2),
            _serving(60, 20, 40, 3),
        ],
    )
    _register(
        registry,
        "kvcached",
        ComponentType.KVCACHED,
        budget_gib=7,
        snapshots=[
            _serving(0, 0, 0, 1),
            _serving(10, 10, 0, 2),
            _serving(20, 20, 0, 3),
        ],
    )
    return registry


def _advance_until_decision(strategy):
    assert strategy.evaluate(now=0.0) is None
    assert strategy.evaluate(now=1.0) is None
    return strategy.evaluate(now=4.0)


def test_cost_aware_gmm_zero_cost_matches_shadow_price_v1_direction():
    strategy = create_runtime_scaling_strategy(
        "cost-aware-gmm",
        _make_faiss_pressure_registry(),
        config={
            "check_interval_ms": 1000,
            "expand_cost_per_quantum": 0.0,
            "shrink_cost_per_quantum": 0.0,
            "quadratic_cost_per_quantum_sq": 0.0,
        },
        resource_monitor=_HistoryMonitor(),
    )

    decision = _advance_until_decision(strategy)

    assert decision is not None
    assert decision.strategy == "cost-aware-gmm"
    assert decision.reason == "cost_aware_gmm_objective"
    assert decision.expand_target.name == "faiss"
    assert decision.shrink_target.name == "kvcached"
    assert (
        decision.metadata["objective"]
        == "min_avg_and_p90_pressure_plus_online_feedback_scaling_cost"
    )
    assert decision.metadata["cost_model"]["movement_cost"] == 0.0


def test_cost_aware_gmm_high_cost_creates_movement_deadband():
    strategy = create_runtime_scaling_strategy(
        "cost-aware-gmm",
        _make_faiss_pressure_registry(),
        config={
            "check_interval_ms": 1000,
            "expand_cost_per_quantum": 1_000_000.0,
            "shrink_cost_per_quantum": 1_000_000.0,
            "quadratic_cost_per_quantum_sq": 1_000_000.0,
        },
        resource_monitor=_HistoryMonitor(),
    )

    decision = _advance_until_decision(strategy)

    assert decision is None
    state = strategy.get_state()
    assert state["last_decision"]["reason"] == "no_objective_gain"


def _make_harmful_faiss_shrink_registry():
    registry = ComponentRegistry()
    _register(
        registry,
        "faiss",
        ComponentType.FAISS,
        budget_gib=5,
        snapshots=[
            _serving(0, 0, 0, 1),
            _serving(10, 10, 0, 2),
            _serving(20, 20, 0, 3),
            _serving(80, 20, 60, 4),
            _serving(140, 20, 120, 5),
        ],
    )
    _register(
        registry,
        "kvcached",
        ComponentType.KVCACHED,
        budget_gib=4,
        snapshots=[
            _serving(0, 0, 0, 1),
            _serving(30, 10, 20, 2),
            _serving(60, 20, 40, 3),
            _serving(70, 60, 10, 4),
            _serving(110, 70, 40, 5),
        ],
    )
    return registry


def test_cost_aware_gmm_learns_harmful_donor_shrink_from_component_feedback():
    strategy = create_runtime_scaling_strategy(
        "cost-aware-gmm",
        _make_harmful_faiss_shrink_registry(),
        config={
            "check_interval_ms": 1000,
            "expand_cost_per_quantum": 0.0,
            "shrink_cost_per_quantum": 0.0,
            "quadratic_cost_per_quantum_sq": 0.0,
            "feedback_alpha": 1.0,
            "feedback_harm_cooldown_ticks": 3,
            "feedback_harm_deadband_per_quantum": 0.0,
        },
        resource_monitor=_HistoryMonitor(),
    )

    assert strategy.evaluate(now=0.0) is None
    assert strategy.evaluate(now=1.0) is None
    decision = strategy.evaluate(now=4.0)

    assert decision is not None
    assert decision.expand_target.name == "kvcached"
    assert decision.shrink_target.name == "faiss"

    strategy.on_action_result(
        decision,
        RuntimeScalingResult(
            attempted=True,
            success=True,
            applied_bytes=decision.requested_bytes,
            reason="expand_success",
        ),
        now=4.5,
    )

    # The next observation is the stochastic post-action sample. It is still in
    # the settle window, but the GMM feedback estimator should consume it.
    assert strategy.evaluate(now=5.0) is None
    state = strategy.get_state()
    feedback = state["feedback_model"]["components"]["faiss"]
    assert feedback["shrink_harm_per_quantum"] > 0.0
    assert feedback["shrink_cooldown"] > 0

    followup = strategy.evaluate(now=6.0)
    assert followup is None or followup.shrink_target.name != "faiss"


def test_runtime_scaling_factory_accepts_cost_aware_gmm_aliases():
    for name in ["cost-aware-gmm", "cost_aware_gmm", "shadow-price-v2"]:
        strategy = create_runtime_scaling_strategy(
            name,
            ComponentRegistry(),
            config={"check_interval_ms": 1000},
        )
        assert strategy.name == "cost-aware-gmm"
