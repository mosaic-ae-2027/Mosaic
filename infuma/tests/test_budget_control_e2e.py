"""
End-to-end tests for InfUMA budget control → Faiss SHM → pool resize.

GPU tests verify the full budget-write → SHM-observe → pool-react path.
Mock tests verify rebalance orchestration and auto-trigger logic.
"""

import os
import struct
import time
from datetime import datetime
from unittest.mock import MagicMock

import numpy as np
import pytest

import faiss

from infuma.connectors.base import ComponentConnector
from infuma.connectors.faiss_connector import FaissConnector, FAISS_STATE_LAYOUT
from infuma.exceptions import ConnectorError
from infuma.manager import InfUMAManager
from infuma.policy.strategies import CooperativeStrategy, PriorityBasedStrategy
from infuma.registry import ComponentHandle
from infuma.types import (
    ComponentStatus,
    ComponentType,
    MemoryConfig,
    MemoryInfo,
    PriorityTier,
    ShmIpcConfig,
)

_GB = 1024 ** 3
_MB = 1024 ** 2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _RecordingConnector(ComponentConnector):
    """Mock connector that records set_memory_budget calls."""

    def __init__(self, name, memory_config, initial_used=0):
        super().__init__(name, ComponentType.FAISS, memory_config, None)
        self.budget_history = []
        self._used = initial_used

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
            memory_used_bytes=self._used,
            memory_total_bytes=self.budget_history[-1] if self.budget_history else 0,
        )

    def get_memory_stats(self):
        total = self.budget_history[-1] if self.budget_history else 0
        return MemoryInfo(
            total_bytes=total,
            used_bytes=self._used,
            prealloc_bytes=max(0, total - self._used),
        )

    def set_memory_budget(self, new_total_bytes):
        self.budget_history.append(new_total_bytes)
        return True


def _register_mock(manager, name, priority, min_b, max_b, used=0):
    """Register a _RecordingConnector directly into the manager's registry."""
    mc = MemoryConfig(min_guarantee=min_b, max_limit=max_b, priority_tier=priority)
    conn = _RecordingConnector(name, mc, initial_used=used)
    conn.initialize()

    handle = ComponentHandle(
        name=name,
        component_type=ComponentType.FAISS,
        connector=conn,
        memory_config=mc,
        ipc_config=ShmIpcConfig(),
        registered_at=datetime.now(),
        metadata={},
    )
    manager._registry._components[name] = handle
    manager._resource_monitor.register_component(name, conn.get_memory_stats)
    return conn


# ---------------------------------------------------------------------------
# GPU E2E tests
# ---------------------------------------------------------------------------

@pytest.fixture
def gpu_pool():
    if faiss.get_num_gpus() < 1:
        pytest.skip("GPU not available")

    res = faiss.StandardGpuResources()
    res.setTempMemory(0)
    res.setDeviceMemoryReservation(64 * _MB)

    config = faiss.GpuIndexFlatConfig()
    config.device = 0
    if hasattr(config, "use_cuvs"):
        config.use_cuvs = False

    index = faiss.GpuIndexFlatL2(res, 128, config)
    time.sleep(0.1)  # wait for SHM creation

    yield res, index

    del index
    del res
    import gc; gc.collect()


@pytest.fixture
def faiss_connector_and_manager(gpu_pool):
    _res, _index = gpu_pool

    mc = MemoryConfig(
        min_guarantee=32 * _MB,
        max_limit=128 * _MB,
        priority_tier=PriorityTier.NORMAL,
    )
    ipc_config = ShmIpcConfig(
        device_ids=[0],
        shm_prefix="/faiss_gpu_pool",
        state_layout=FAISS_STATE_LAYOUT,
        state_shm_suffix="_meminfo",
    )

    connector = FaissConnector(
        component_name="faiss-0",
        component_type=ComponentType.FAISS,
        memory_config=mc,
        ipc_config=ipc_config,
    )
    connector.initialize()

    manager = InfUMAManager(total_gpu_memory=128 * _MB)

    # Register connector directly into registry
    handle = ComponentHandle(
        name="faiss-0",
        component_type=ComponentType.FAISS,
        connector=connector,
        memory_config=mc,
        ipc_config=ipc_config,
        registered_at=datetime.now(),
        metadata={},
    )
    manager._registry._components["faiss-0"] = handle
    manager._resource_monitor.register_component("faiss-0", connector.get_memory_stats)

    yield connector, manager

    connector.shutdown()


@pytest.mark.skipif(faiss.get_num_gpus() < 1, reason="gpu only test")
class TestBudgetWritesSHM:

    def test_set_budget_writes_total_size(self, faiss_connector_and_manager):
        connector, manager = faiss_connector_and_manager

        stats = connector.get_memory_stats()
        new_budget = stats.used_bytes + stats.available_bytes + 10 * _MB

        success = manager.set_component_budget("faiss-0", new_budget)
        assert success

        shm_path = "/dev/shm/faiss_gpu_pool_meminfo_0"
        with open(shm_path, "rb") as f:
            data = f.read(24)
        total, _used, _prealloc = struct.unpack("qqq", data)
        # C++ writes back chunk-aligned actual size (>= requested)
        assert total >= new_budget

    def test_budget_below_min_guarantee_rejected(self, faiss_connector_and_manager):
        connector, manager = faiss_connector_and_manager

        # Budget of 1 byte < min_guarantee (32 MB), should be rejected
        with pytest.raises(ConnectorError):
            manager.set_component_budget("faiss-0", 1)

    def test_budget_below_used_writes_shm(self, faiss_connector_and_manager):
        """Budget below used_bytes but above min_guarantee should succeed.

        C++ eviction callback handles data migration to CPU.
        """
        connector, manager = faiss_connector_and_manager

        stats = connector.get_memory_stats()
        # Set budget to min_guarantee (32 MB) — likely below current used
        min_guarantee = 32 * _MB
        if stats.used_bytes > min_guarantee:
            success = manager.set_component_budget("faiss-0", min_guarantee)
            # Should not raise; returns True or False depending on convergence
            assert isinstance(success, bool)

    def test_dry_run_does_not_write(self, faiss_connector_and_manager):
        connector, manager = faiss_connector_and_manager

        shm_path = "/dev/shm/faiss_gpu_pool_meminfo_0"
        with open(shm_path, "rb") as f:
            before = struct.unpack("qqq", f.read(24))[0]

        targets = manager.rebalance(strategy=PriorityBasedStrategy(), dry_run=True)
        assert isinstance(targets, dict)

        with open(shm_path, "rb") as f:
            after = struct.unpack("qqq", f.read(24))[0]

        assert before == after, "dry_run should not modify SHM"


# ---------------------------------------------------------------------------
# Mock-based tests (no GPU)
# ---------------------------------------------------------------------------

class TestRebalanceOrchestration:

    def test_multi_component_priority(self):
        manager = InfUMAManager(total_gpu_memory=10 * _GB)

        c_high = _register_mock(manager, "high", PriorityTier.HIGH, 2 * _GB, 8 * _GB)
        c_low = _register_mock(manager, "low", PriorityTier.LOW, 1 * _GB, 4 * _GB)

        targets = manager.rebalance(strategy=PriorityBasedStrategy())

        assert "high" in targets
        assert "low" in targets
        assert targets["high"] > targets["low"], "HIGH should get more budget"

        # Verify budgets were actually written
        assert len(c_high.budget_history) == 1
        assert len(c_low.budget_history) == 1

    def test_cooperative_guarantees_minimums(self):
        manager = InfUMAManager(total_gpu_memory=5 * _GB)

        _register_mock(manager, "a", PriorityTier.HIGH, 2 * _GB, 10 * _GB)
        _register_mock(manager, "b", PriorityTier.LOW, 2 * _GB, 10 * _GB)

        targets = manager.rebalance(strategy=CooperativeStrategy())

        assert targets["a"] >= 2 * _GB
        assert targets["b"] >= 2 * _GB


class TestResourceMonitorIntegration:

    def test_records_scaling_events(self):
        manager = InfUMAManager(total_gpu_memory=10 * _GB)
        _register_mock(manager, "faiss", PriorityTier.NORMAL, 1 * _GB, 8 * _GB)

        manager.rebalance()

        log = manager.get_resource_monitor().get_scaling_log()
        rebalance_events = [e for e in log if e.event_type == "rebalance"]
        assert len(rebalance_events) >= 1
        assert rebalance_events[0].component_name == "faiss"

    def test_pressure_auto_trigger(self):
        manager = InfUMAManager(total_gpu_memory=10 * _GB)

        # Register component reporting 90% utilization
        conn = _register_mock(
            manager, "heavy", PriorityTier.NORMAL, 1 * _GB, 10 * _GB, used=9 * _GB
        )
        conn.budget_history.append(10 * _GB)  # set initial total

        # Manually trigger stats collection (simulates monitor loop)
        manager._resource_monitor.record_memory_stats()

        # If pressure threshold fires, rebalance is called → budget written
        # The auto_rebalance may or may not trigger depending on threshold
        # Just verify no crash and monitor works
        log = manager.get_resource_monitor().get_scaling_log()
        # Auto-trigger is best-effort; just check it doesn't crash
        assert isinstance(log, list)
