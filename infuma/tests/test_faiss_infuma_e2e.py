"""
End-to-end tests for Faiss with InfUMA MemInfoStruct integration.

Tests the complete flow:
1. Faiss GPU pool creates MemInfoStruct SHM
2. InfUMA registers faiss component
3. Memory statistics flow through state channel
4. Control plane can set total_size limits
5. Pool operations update meminfo correctly
"""

import gc
import os
import struct
import time

import numpy as np
import pytest

import faiss

from infuma.connectors.faiss_connector import FaissConnector, FAISS_STATE_LAYOUT
from infuma.types import (
    ComponentType,
    MemoryConfig,
    PriorityTier,
    ShmIpcConfig,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def gpu_available():
    """Check if GPU is available."""
    return faiss.get_num_gpus() > 0


@pytest.fixture
def faiss_pool(gpu_available):
    """Create a Faiss GPU pool for e2e testing."""
    if not gpu_available:
        pytest.skip("GPU not available")

    # Create pool with 64MB reservation
    reserved_bytes = 64 * 1024 * 1024
    res = faiss.StandardGpuResources()
    res.setTempMemory(0)
    res.setDeviceMemoryReservation(reserved_bytes)

    config = faiss.GpuIndexFlatConfig()
    config.device = 0
    if hasattr(config, "use_cuvs"):
        config.use_cuvs = False

    # Create a small index
    index = faiss.GpuIndexFlatL2(res, 128, config)

    # Give pool time to initialize SHM
    time.sleep(0.1)

    yield res, index, reserved_bytes

    # Cleanup
    del index
    del res
    gc.collect()


@pytest.fixture
def faiss_connector(gpu_available, faiss_pool):
    """Create a FaissConnector with state channel enabled."""
    if not gpu_available:
        pytest.skip("GPU not available")

    # Ensure a faiss pool exists and keeps running for the connector lifetime.
    # Some tests only use the connector fixture (no direct faiss_pool dependency),
    # but still require /dev/shm/faiss_gpu_pool_meminfo_0 to exist.
    _res, _index, _reserved_bytes = faiss_pool

    memory_config = MemoryConfig(
        min_guarantee=32 * 1024 * 1024,
        max_limit=128 * 1024 * 1024,
        priority_tier=PriorityTier.NORMAL,
    )

    ipc_config = ShmIpcConfig(
        device_ids=[0],
        shm_prefix="/faiss_gpu_pool",
        state_layout=FAISS_STATE_LAYOUT,
        state_shm_suffix="_meminfo",
    )

    connector = FaissConnector(
        component_name="faiss_e2e_test",
        component_type=ComponentType.FAISS,
        memory_config=memory_config,
        ipc_config=ipc_config,
    )

    connector.initialize()

    yield connector

    connector.shutdown()


# ---------------------------------------------------------------------------
# E2E Tests
# ---------------------------------------------------------------------------

def test_e2e_pool_creation_with_meminfo(faiss_pool):
    """E2E: Faiss pool creates MemInfoStruct SHM on initialization."""
    res, index, reserved_bytes = faiss_pool

    # Verify SHM exists
    shm_path = "/dev/shm/faiss_gpu_pool_meminfo_0"
    assert os.path.exists(shm_path), "MemInfoStruct SHM should be created"

    # Read meminfo
    with open(shm_path, "rb") as f:
        data = f.read(24)
    total, used, prealloc = struct.unpack("qqq", data)

    # Verify structure
    assert total > 0  # Pool writes actual size on init via updateMemInfoUsage
    assert used >= 0
    assert prealloc >= 0
    assert used + prealloc > 0  # Pool has some capacity

    print(f"Pool stats: total={total}, used={used}, prealloc={prealloc}")
    print(f"Pool capacity: {used + prealloc} bytes")


def test_e2e_connector_reads_meminfo(faiss_connector):
    """E2E: FaissConnector reads memory stats from state channel."""
    connector = faiss_connector

    # Get memory stats
    stats = connector.get_memory_stats()

    # Verify we got valid stats
    assert stats.total_bytes >= 0
    assert stats.used_bytes >= 0
    assert stats.available_bytes >= 0

    # With initial state (total_size=0), total_bytes comes from control channel
    print(f"Memory stats: total={stats.total_bytes}, used={stats.used_bytes}, "
          f"available={stats.available_bytes}")


def test_e2e_control_plane_sets_limit(faiss_connector):
    """E2E: Control plane sets total_size limit via connector."""
    connector = faiss_connector

    # Get current stats
    stats = connector.get_memory_stats()
    current_capacity = stats.used_bytes + stats.available_bytes

    # Set limit above current capacity
    new_limit = current_capacity + 32 * 1024 * 1024  # +32MB
    success = connector.set_total_size(0, new_limit)
    assert success, "Should succeed setting limit above current capacity"

    # Verify via direct SHM read
    shm_path = "/dev/shm/faiss_gpu_pool_meminfo_0"
    with open(shm_path, "rb") as f:
        data = f.read(24)
    total, used, prealloc = struct.unpack("qqq", data)

    # C++ writes back chunk-aligned actual size (>= requested)
    assert total >= new_limit, f"total_size should be >= {new_limit}, got {total}"

    # Verify invariant holds
    assert used + prealloc <= total, "Invariant violated after setting limit"


def test_e2e_pool_usage_updates_meminfo(faiss_pool, faiss_connector):
    """E2E: Pool allocations update MemInfoStruct used/prealloc."""
    res, index, reserved_bytes = faiss_pool
    connector = faiss_connector

    # Get initial meminfo
    shm_path = "/dev/shm/faiss_gpu_pool_meminfo_0"
    with open(shm_path, "rb") as f:
        data = f.read(24)
    total1, used1, prealloc1 = struct.unpack("qqq", data)

    print(f"Before adding vectors: used={used1}, prealloc={prealloc1}")

    # Add vectors to increase pool usage
    np.random.seed(42)
    xb = np.random.rand(10000, 128).astype("float32")
    index.add(xb)

    # Give time for meminfo update
    time.sleep(0.05)

    # Get updated meminfo
    with open(shm_path, "rb") as f:
        data = f.read(24)
    total2, used2, prealloc2 = struct.unpack("qqq", data)

    print(f"After adding vectors: used={used2}, prealloc={prealloc2}")

    # Capacity should remain same (used + prealloc constant)
    capacity1 = used1 + prealloc1
    capacity2 = used2 + prealloc2

    # Allow for some variance due to alignment
    assert abs(capacity1 - capacity2) < 1024, f"Capacity changed: {capacity1} -> {capacity2}"

    # Used should have increased or stayed same (new allocations)
    assert used2 >= used1, f"Used should not decrease: {used1} -> {used2}"


def test_e2e_status_reporting(faiss_connector):
    """E2E: Connector correctly reports component status."""
    connector = faiss_connector

    # Get status
    status = connector.get_status()

    # Verify status structure
    assert status.name == "faiss_e2e_test"
    assert status.component_type == ComponentType.FAISS
    assert status.state in ["healthy", "degraded", "error"]
    assert status.memory_used_bytes >= 0
    assert status.memory_total_bytes >= 0

    print(f"Component status: {status.state}")
    print(f"Memory: used={status.memory_used_bytes}, total={status.memory_total_bytes}")


def test_e2e_invariant_enforcement(faiss_connector):
    """E2E: Attempting to set total_size below min_guarantee fails."""
    connector = faiss_connector

    # Setting budget below min_guarantee should raise
    with pytest.raises(Exception) as exc_info:
        connector.set_memory_budget(0)  # below any min_guarantee

    assert "min_guarantee" in str(exc_info.value) or "Cannot set" in str(exc_info.value)

    # Verify SHM unchanged
    shm_path = "/dev/shm/faiss_gpu_pool_meminfo_0"
    with open(shm_path, "rb") as f:
        data = f.read(24)
    total, used, prealloc = struct.unpack("qqq", data)

    # Should not have changed (or if it was 0, still valid)
    if total > 0:
        assert used + prealloc <= total, "Invariant violated after failed operation"


def test_e2e_multiple_devices(gpu_available):
    """E2E: Multiple GPU devices each have separate MemInfoStruct SHM."""
    if faiss.get_num_gpus() < 2:
        pytest.skip("Need at least 2 GPUs for this test")

    # Create pools on multiple devices
    pools = []
    for device_id in range(min(2, faiss.get_num_gpus())):
        res = faiss.StandardGpuResources()
        res.setTempMemory(0)
        res.setDeviceMemoryReservation(32 * 1024 * 1024)

        config = faiss.GpuIndexFlatConfig()
        config.device = device_id
        if hasattr(config, "use_cuvs"):
            config.use_cuvs = False

        index = faiss.GpuIndexFlatL2(res, 64, config)
        pools.append((res, index, device_id))

    # Give time for SHM creation
    time.sleep(0.1)

    try:
        # Verify each device has its own meminfo SHM
        for _, _, device_id in pools:
            shm_path = f"/dev/shm/faiss_gpu_pool_meminfo_{device_id}"
            assert os.path.exists(shm_path), f"SHM not found for device {device_id}"

            with open(shm_path, "rb") as f:
                data = f.read(24)
            total, used, prealloc = struct.unpack("qqq", data)

            print(f"Device {device_id}: total={total}, used={used}, prealloc={prealloc}")
            assert total > 0  # Pool writes actual size on init
            assert used + prealloc > 0

    finally:
        for res, index, _ in pools:
            del index
            del res
        gc.collect()


def test_e2e_lifecycle_cleanup(gpu_available):
    """E2E: Pool destruction cleans up MemInfoStruct SHM."""
    if not gpu_available:
        pytest.skip("GPU not available")

    # Create pool
    res = faiss.StandardGpuResources()
    res.setTempMemory(0)
    res.setDeviceMemoryReservation(32 * 1024 * 1024)

    config = faiss.GpuIndexFlatConfig()
    config.device = 0
    if hasattr(config, "use_cuvs"):
        config.use_cuvs = False

    index = faiss.GpuIndexFlatL2(res, 64, config)

    time.sleep(0.1)

    # Verify SHM exists
    shm_path = "/dev/shm/faiss_gpu_pool_meminfo_0"
    assert os.path.exists(shm_path), "SHM should exist while pool is alive"

    # Destroy pool
    del index
    del res
    gc.collect()

    # SHM should be cleaned up by C++ destructor (shm_unlink)
    time.sleep(0.3)  # allow destructor to run
    ctrl_path = "/dev/shm/faiss_gpu_pool_ctrl_0"
    meminfo_path = "/dev/shm/faiss_gpu_pool_meminfo_0"
    assert not os.path.exists(meminfo_path), \
        "MemInfo SHM should be unlinked after pool destruction"
    assert not os.path.exists(ctrl_path), \
        "Ctrl SHM should be unlinked after pool destruction"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
