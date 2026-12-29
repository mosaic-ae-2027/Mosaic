from datetime import datetime

import pytest

from gmm.registry import ComponentHandle, ComponentRegistry
from gmm.runtime_scaling import (
    CostAwareGMMRuntimeScalingStrategy,
    RuntimeBudgetVector,
)
from gmm.types import (
    CapabilityProfile,
    ComponentType,
    MemoryConfig,
    MemoryInfo,
    PriorityTier,
    ServingInfo,
    ShmIpcConfig,
)


MIB = 1024 * 1024
GIB = 1024 * MIB


class _Connector:
    def __init__(self, budget, used, pending=8):
        self.memory = MemoryInfo(
            total_bytes=budget,
            used_bytes=used,
            prealloc_bytes=0,
        )
        self.serving = ServingInfo(
            serving_enabled=1,
            sample_interval_ms=1000,
            arrival_count=10,
            completion_count=2,
            pending_count=pending,
            batch_count=2,
            last_batch_latency_us=250_000,
            last_update_ts_us=1_000_000,
        )

    def get_memory_stats(self):
        return self.memory

    def get_serving_info(self):
        return self.serving

    def get_expand_ceiling(self):
        return 64 * GIB


def _register(registry, name, budget, exchange, *, pending=8):
    handle = ComponentHandle(
        name=name,
        component_type=ComponentType.CUSTOM,
        connector=_Connector(budget, budget - 2 * exchange, pending=pending),
        memory_config=MemoryConfig(
            min_guarantee=budget - exchange,
            max_limit=budget + exchange,
            priority_tier=PriorityTier.NORMAL,
        ),
        ipc_config=ShmIpcConfig(),
        registered_at=datetime.now(),
        metadata={},
        capabilities=CapabilityProfile(),
    )
    registry._components[name] = handle
    return handle


def _strategy(registry, **overrides):
    config = {
        "check_interval_ms": 1000,
        "online_feedback_enabled": True,
        "expand_cost_per_quantum": 1.0,
        "shrink_cost_per_quantum": 1.0,
        "quadratic_cost_per_quantum_sq": 0.0,
        "finite_horizon_gate_enabled": False,
        "censored_service_guard_enabled": False,
        "kvcached_receiver_reserve_enabled": False,
        "kvcached_donor_reserve_enabled": False,
        "kvcached_active_donor_floor_enabled": False,
        "faiss_donor_floor_enabled": False,
    }
    config.update(overrides)
    return CostAwareGMMRuntimeScalingStrategy(
        registry,
        config,
    )


def test_qwen_exact_vector_projection_preserves_1008_mib_delta() -> None:
    exchange = 1008 * MIB
    parent = 192 * 144 * MIB
    child = 192 * 112 * MIB
    registry = ComponentRegistry()
    _register(registry, "parent", parent, exchange)
    _register(registry, "child", child, exchange)
    strategy = _strategy(registry)
    vectors = (
        RuntimeBudgetVector.create("control", {"parent": parent, "child": child}),
        RuntimeBudgetVector.create(
            "parent_up", {"parent": parent + exchange, "child": child - exchange}
        ),
        RuntimeBudgetVector.create(
            "child_up", {"parent": parent - exchange, "child": child + exchange}
        ),
    )

    projections = strategy.project_budget_vectors(vectors, now=1.0)
    by_id = {item.candidate_id: item for item in projections}

    assert set(by_id) == {"control", "parent_up", "child_up"}
    assert by_id["control"].os_utility == pytest.approx(0.0)
    assert by_id["parent_up"].transfers == (("child", "parent", exchange),)
    assert by_id["child_up"].transfers == (("parent", "child", exchange),)
    assert by_id["parent_up"].movement_debt == pytest.approx(7.875)
    assert by_id["child_up"].movement_debt == pytest.approx(7.875)
    assert by_id["parent_up"].guard["transfers"][0][
        "transfer_quanta"
    ] == pytest.approx(3.9375)
    assert strategy._feedback == {}
    for projection in projections:
        assert projection.os_utility == pytest.approx(
            sum(item.objective_improvement for item in projection.opportunities)
            - projection.transition_debt
        )
        assert projection.to_mapping()["actuation"] is None
        assert projection.to_mapping()["side_effects"] is False
        assert projection.recovery_objective_horizon_seconds == 2.0
        assert len(projection.recovery_objective_horizon_digest or "") == 64
        assert all(
            item.service_rate_work_units_per_second is not None
            and item.service_rate_work_units_per_second > 0.0
            and item.tail_amplification >= 1.0
            for item in projection.opportunities
        )


def test_projection_supports_nonuniform_n_component_vector() -> None:
    registry = ComponentRegistry()
    base = 4 * GIB
    exchange = 512 * MIB
    for name in ("donor", "receiver-a", "receiver-b"):
        _register(registry, name, base, exchange)
    strategy = _strategy(registry)
    vector = RuntimeBudgetVector.create(
        "split",
        {
            "donor": base - 384 * MIB,
            "receiver-a": base + 128 * MIB,
            "receiver-b": base + 256 * MIB,
        },
    )

    projection = strategy.project_budget_vectors((vector,), now=1.0)[0]

    assert projection.transfers == (
        ("donor", "receiver-a", 128 * MIB),
        ("donor", "receiver-b", 256 * MIB),
    )
    assert projection.movement_debt == pytest.approx(3.0)
    assert {item.component_id for item in projection.opportunities} == {
        "donor",
        "receiver-a",
        "receiver-b",
    }


def test_projection_rejects_nonconserved_vector_without_actuation() -> None:
    registry = ComponentRegistry()
    base = 4 * GIB
    exchange = 512 * MIB
    _register(registry, "a", base, exchange)
    _register(registry, "b", base, exchange)
    strategy = _strategy(registry)
    vector = RuntimeBudgetVector.create(
        "invalid", {"a": base + 1, "b": base}
    )

    projection = strategy.project_budget_vectors((vector,), now=1.0)[0]

    assert projection.admitted is False
    assert projection.reason == "ELASTIC_BYTES_NOT_CONSERVED"
    assert projection.opportunities == ()
    assert projection.to_mapping()["actuation"] is None


def test_projection_admits_heterogeneous_page_moves_with_global_reserve() -> None:
    parent = 192 * 144 * MIB
    child = 192 * 112 * MIB
    pool = parent + child
    exchange = 1008 * MIB
    registry = ComponentRegistry()
    _register(registry, "parent", parent, exchange)
    _register(registry, "child", child, exchange)
    strategy = _strategy(registry, elastic_pool_budget_bytes=pool)
    vectors = (
        RuntimeBudgetVector.create(
            "parentward",
            {"parent": parent + 144 * MIB, "child": child - 224 * MIB},
        ),
        RuntimeBudgetVector.create(
            "childward",
            {"parent": parent - 144 * MIB, "child": child + 112 * MIB},
        ),
    )

    by_id = {
        item.candidate_id: item
        for item in strategy.project_budget_vectors(vectors, now=1.0)
    }

    parentward = by_id["parentward"]
    assert parentward.admitted is True
    assert parentward.current_reserve_bytes == 0
    assert parentward.candidate_reserve_bytes == 80 * MIB
    assert parentward.transfers == (("child", "parent", 144 * MIB),)
    assert parentward.allocation_ledger == (
        ("child", "parent", 144 * MIB),
        ("child", "__reserve__", 80 * MIB),
    )
    assert parentward.movement_debt == pytest.approx(1.4375)

    childward = by_id["childward"]
    assert childward.admitted is True
    assert childward.candidate_reserve_bytes == 32 * MIB
    assert childward.transfers == (("parent", "child", 112 * MIB),)
    assert childward.allocation_ledger == (
        ("parent", "child", 112 * MIB),
        ("parent", "__reserve__", 32 * MIB),
    )
    assert childward.movement_debt == pytest.approx(1.0)
    assert childward.to_mapping()["reserve_delta_bytes"] == 32 * MIB


def test_projection_uses_existing_reserve_to_fund_exact_reversal() -> None:
    control_parent = 192 * 144 * MIB
    control_child = 192 * 112 * MIB
    current_parent = control_parent + 144 * MIB
    current_child = control_child - 224 * MIB
    pool = control_parent + control_child
    exchange = 1008 * MIB
    registry = ComponentRegistry()
    _register(registry, "parent", current_parent, exchange)
    _register(registry, "child", current_child, exchange)
    strategy = _strategy(registry, elastic_pool_budget_bytes=pool)
    control = RuntimeBudgetVector.create(
        "control", {"parent": control_parent, "child": control_child}
    )

    projection = strategy.project_budget_vectors((control,), now=1.0)[0]

    assert projection.admitted is True
    assert projection.current_reserve_bytes == 80 * MIB
    assert projection.candidate_reserve_bytes == 0
    assert projection.allocation_ledger == (
        ("parent", "child", 144 * MIB),
        ("__reserve__", "child", 80 * MIB),
    )


def test_projection_rejects_candidate_that_overcommits_configured_pool() -> None:
    registry = ComponentRegistry()
    base = 4 * GIB
    exchange = 512 * MIB
    _register(registry, "a", base, exchange)
    _register(registry, "b", base, exchange)
    strategy = _strategy(
        registry, elastic_pool_budget_bytes=2 * base + 128 * MIB
    )
    vector = RuntimeBudgetVector.create(
        "overcommitted", {"a": base + 256 * MIB, "b": base}
    )

    projection = strategy.project_budget_vectors((vector,), now=1.0)[0]

    assert projection.admitted is False
    assert projection.reason == "ELASTIC_POOL_OVERCOMMITTED"
    assert projection.current_reserve_bytes == 128 * MIB
    assert projection.candidate_reserve_bytes is None


def test_legacy_action_guard_is_diagnostic_not_candidate_admission() -> None:
    exchange = 1008 * MIB
    parent = 192 * 144 * MIB
    child = 192 * 112 * MIB
    registry = ComponentRegistry()
    _register(registry, "parent", parent, exchange, pending=8)
    _register(registry, "child", child, exchange, pending=8)
    strategy = CostAwareGMMRuntimeScalingStrategy(
        registry,
        {
            "check_interval_ms": 1000,
            "online_feedback_enabled": False,
            # The legacy active-donor policy admits at most one 256-MiB
            # quantum.  The exact Qwen transfer is 3.9375 such quanta.
            "kvcached_active_donor_floor_enabled": True,
            "kvcached_active_donor_max_step_quanta": 1,
            "finite_horizon_gate_enabled": False,
            "censored_service_guard_enabled": False,
            "kvcached_receiver_reserve_enabled": False,
            "kvcached_donor_reserve_enabled": False,
            "faiss_donor_floor_enabled": False,
        },
    )
    vector = RuntimeBudgetVector.create(
        "parent_up",
        {"parent": parent + exchange, "child": child - exchange},
    )

    projection = strategy.project_budget_vectors((vector,), now=1.0)[0]

    assert projection.admitted is True
    assert projection.reason == "ADMITTED"
    assert projection.policy_guard_passed is False
    assert projection.policy_guard_reason in {
        "donor_protected",
        "candidate_exceeds_donor_safe_shrink",
    }
    assert projection.guard["blocked"] is True


def test_preconvergence_out_of_bounds_epoch_is_unavailable_not_exception() -> None:
    registry = ComponentRegistry()
    first = _register(registry, "a", 10 * GIB, GIB)
    second = _register(registry, "b", 10 * GIB, GIB)
    first.memory_config.max_limit = 9 * GIB
    second.memory_config.max_limit = 9 * GIB
    strategy = _strategy(registry)
    vectors = (
        RuntimeBudgetVector.create("control", {"a": 10 * GIB, "b": 10 * GIB}),
    )

    projection = strategy.project_budget_vectors(vectors, now=1.0)[0]

    assert projection.admitted is False
    assert projection.reason == "NONFINITE_CURRENT_OBJECTIVE"
