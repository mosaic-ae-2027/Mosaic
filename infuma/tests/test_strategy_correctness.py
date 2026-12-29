"""
Allocation strategy correctness tests for InfUMA.

Verifies PriorityBasedStrategy, ProportionalStrategy, CooperativeStrategy
with realistic multi-component scenarios. Pure Python — no GPU required.
"""

from datetime import datetime

import pytest

from infuma.connectors.base import ComponentConnector
from infuma.policy.strategies import (
    AllocationStrategy,
    CooperativeStrategy,
    PriorityBasedStrategy,
    ProportionalStrategy,
)
from infuma.registry import ComponentHandle
from infuma.types import (
    ComponentStatus,
    ComponentType,
    MemoryConfig,
    MemoryInfo,
    PriorityTier,
    ShmIpcConfig,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_GB = 1024 ** 3
_MB = 1024 ** 2


class _MockConnector(ComponentConnector):
    """Minimal connector for strategy tests."""

    def __init__(self, name, memory_config):
        super().__init__(name, ComponentType.FAISS, memory_config, None)
        self.budget_history = []

    def initialize(self):
        self._initialized = True

    def shutdown(self):
        self._initialized = False

    def get_status(self):
        return ComponentStatus(
            name=self._component_name,
            component_type=ComponentType.FAISS,
            state="healthy",
            last_heartbeat=datetime.now(),
            memory_used_bytes=0,
            memory_total_bytes=0,
        )

    def get_memory_stats(self):
        return MemoryInfo(total_bytes=0, used_bytes=0, prealloc_bytes=0)

    def set_memory_budget(self, new_total_bytes):
        self.budget_history.append(new_total_bytes)
        return True


def _make_handle(name, priority, min_bytes, max_bytes):
    mc = MemoryConfig(
        min_guarantee=min_bytes,
        max_limit=max_bytes,
        priority_tier=priority,
    )
    conn = _MockConnector(name, mc)
    return ComponentHandle(
        name=name,
        component_type=ComponentType.FAISS,
        connector=conn,
        memory_config=mc,
        ipc_config=ShmIpcConfig(),
        registered_at=datetime.now(),
        metadata={},
    )


# ---------------------------------------------------------------------------
# PriorityBasedStrategy
# ---------------------------------------------------------------------------

class TestPriorityBased:

    def test_high_gets_full_before_low(self):
        h_high = _make_handle("faiss", PriorityTier.HIGH, 2 * _GB, 8 * _GB)
        h_low = _make_handle("kvcached", PriorityTier.LOW, 1 * _GB, 4 * _GB)

        alloc = PriorityBasedStrategy().compute_allocation(
            [h_high, h_low], 10 * _GB
        )

        assert alloc["faiss"] == 8 * _GB  # full max
        assert alloc["kvcached"] == 2 * _GB  # remaining

    def test_all_get_min_when_scarce(self):
        h1 = _make_handle("a", PriorityTier.HIGH, 3 * _GB, 8 * _GB)
        h2 = _make_handle("b", PriorityTier.HIGH, 3 * _GB, 8 * _GB)

        alloc = PriorityBasedStrategy().compute_allocation([h1, h2], 5 * _GB)

        # First component gets 5GB (capped by remaining), second gets min
        assert alloc["a"] >= 3 * _GB
        assert alloc["b"] >= 3 * _GB


# ---------------------------------------------------------------------------
# ProportionalStrategy
# ---------------------------------------------------------------------------

class TestProportional:

    def test_distributes_by_weight(self):
        # CRITICAL weight = 4/(0+1)=4.0, NORMAL weight = 4/(2+1)≈1.33
        h_crit = _make_handle("crit", PriorityTier.CRITICAL, 1 * _GB, 10 * _GB)
        h_norm = _make_handle("norm", PriorityTier.NORMAL, 1 * _GB, 10 * _GB)

        alloc = ProportionalStrategy().compute_allocation(
            [h_crit, h_norm], 12 * _GB
        )

        # CRITICAL should get ~3x NORMAL
        ratio = alloc["crit"] / max(alloc["norm"], 1)
        assert ratio > 2.0, f"CRITICAL/NORMAL ratio {ratio:.1f} should be > 2"

    def test_respects_max_limit(self):
        h = _make_handle("x", PriorityTier.CRITICAL, 1 * _GB, 5 * _GB)

        alloc = ProportionalStrategy().compute_allocation([h], 20 * _GB)
        assert alloc["x"] <= 5 * _GB


# ---------------------------------------------------------------------------
# CooperativeStrategy
# ---------------------------------------------------------------------------

class TestCooperative:

    def test_guarantees_then_distributes(self):
        h1 = _make_handle("a", PriorityTier.HIGH, 2 * _GB, 10 * _GB)
        h2 = _make_handle("b", PriorityTier.NORMAL, 1 * _GB, 10 * _GB)
        h3 = _make_handle("c", PriorityTier.LOW, 1 * _GB, 10 * _GB)

        alloc = CooperativeStrategy().compute_allocation(
            [h1, h2, h3], 20 * _GB
        )

        # Phase 1: all get min
        assert alloc["a"] >= 2 * _GB
        assert alloc["b"] >= 1 * _GB
        assert alloc["c"] >= 1 * _GB

        # Phase 2: higher priority gets more of the remaining 16GB
        assert alloc["a"] > alloc["b"], "HIGH should get more than NORMAL"
        assert alloc["b"] > alloc["c"], "NORMAL should get more than LOW"

    def test_no_component_exceeds_max(self):
        h = _make_handle("x", PriorityTier.CRITICAL, 1 * _GB, 5 * _GB)

        alloc = CooperativeStrategy().compute_allocation([h], 20 * _GB)
        assert alloc["x"] <= 5 * _GB

    def test_scarce_budget_gives_minimums(self):
        h1 = _make_handle("a", PriorityTier.HIGH, 3 * _GB, 10 * _GB)
        h2 = _make_handle("b", PriorityTier.LOW, 2 * _GB, 10 * _GB)

        alloc = CooperativeStrategy().compute_allocation([h1, h2], 5 * _GB)

        assert alloc["a"] == 3 * _GB
        assert alloc["b"] == 2 * _GB


# ---------------------------------------------------------------------------
# Cross-strategy parametrized
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "StrategyClass",
    [PriorityBasedStrategy, ProportionalStrategy, CooperativeStrategy],
)
class TestCrossStrategy:

    def test_single_component(self, StrategyClass):
        h = _make_handle("only", PriorityTier.NORMAL, 1 * _GB, 8 * _GB)

        alloc = StrategyClass().compute_allocation([h], 10 * _GB)
        assert alloc["only"] <= 8 * _GB  # capped at max
        assert alloc["only"] >= 1 * _GB  # at least min

    def test_empty_components(self, StrategyClass):
        alloc = StrategyClass().compute_allocation([], 10 * _GB)
        assert alloc == {}

    def test_zero_budget(self, StrategyClass):
        h = _make_handle("x", PriorityTier.NORMAL, 1 * _GB, 8 * _GB)
        alloc = StrategyClass().compute_allocation([h], 0)
        assert alloc == {}

    def test_total_allocation_bounded(self, StrategyClass):
        """Sum of allocations should not exceed sum of max_limits."""
        handles = [
            _make_handle(f"c{i}", PriorityTier.NORMAL, 1 * _GB, 5 * _GB)
            for i in range(4)
        ]
        total = 10 * _GB
        alloc = StrategyClass().compute_allocation(handles, total)

        total_alloc = sum(alloc.values())
        max_possible = sum(h.memory_config.max_limit for h in handles)
        # Each component is capped at max_limit, so total <= sum(max_limits)
        assert total_alloc <= max_possible
        # Each component gets at least min_guarantee
        for h in handles:
            assert alloc[h.name] >= h.memory_config.min_guarantee
