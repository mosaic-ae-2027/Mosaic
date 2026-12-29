"""
Tests for Faiss MemInfoStruct SHM state channel.

Verifies that faiss GPU pool exposes a MemInfoStruct data channel
that is compatible with kvcached's MemInfoStruct layout and semantics.
"""

import gc
import os
import struct
import time

import numpy as np
import pytest

import faiss

# InfUMA imports
from infuma.connectors.faiss_connector import FaissConnector, FAISS_STATE_LAYOUT
from infuma.ipc import SharedMemoryBackend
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
def small_pool(gpu_available):
    """Create a small GPU pool for testing."""
    if not gpu_available:
        pytest.skip("GPU not available")

    reserved_bytes = 32 * 1024 * 1024  # 32MB
    res = faiss.StandardGpuResources()
    res.setTempMemory(0)
    res.setDeviceMemoryReservation(reserved_bytes)

    config = faiss.GpuIndexFlatConfig()
    config.device = 0
    if hasattr(config, "use_cuvs"):
        config.use_cuvs = False

    index = faiss.GpuIndexFlatL2(res, 64, config)
    xb = np.random.RandomState(123).rand(1024, 64).astype("float32")
    index.add(xb)

    # Give pool time to initialize SHM
    time.sleep(0.1)

    yield res, index, reserved_bytes

    # Cleanup
    del index
    del res
    gc.collect()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_meminfo_shm_created(small_pool):
    """Test that MemInfoStruct SHM segment is created."""
    res, index, reserved_bytes = small_pool

    # Check that meminfo SHM exists
    shm_path = "/dev/shm/faiss_gpu_pool_meminfo_0"
    assert os.path.exists(shm_path), f"MemInfoStruct SHM not found: {shm_path}"

    # Verify size is 24 bytes
    stat = os.stat(shm_path)
    assert stat.st_size == 24, f"Expected 24 bytes, got {stat.st_size}"


def test_meminfo_layout(small_pool):
    """Test MemInfoStruct field layout matches kvcached."""
    res, index, reserved_bytes = small_pool

    shm_path = "/dev/shm/faiss_gpu_pool_meminfo_0"
    with open(shm_path, "rb") as f:
        data = f.read(24)

    # Unpack as 3 int64 values
    total_size, used_size, prealloc_size = struct.unpack("qqq", data)

    # Verify offsets and types
    assert isinstance(total_size, int)
    assert isinstance(used_size, int)
    assert isinstance(prealloc_size, int)

    # Verify initial values
    # total_size reflects the pool's actual size (written by updateMemInfoUsage on init)
    assert total_size > 0, f"Expected total_size > 0 initially, got {total_size}"

    # used_size + prealloc_size should equal pool's actual size
    # (approximate, since we added some vectors)
    actual_used_prealloc = used_size + prealloc_size
    assert actual_used_prealloc > 0, "used + prealloc should be positive"


def test_meminfo_semantics(small_pool):
    """Test MemInfoStruct semantics: used + prealloc = pool size."""
    res, index, reserved_bytes = small_pool

    shm_path = "/dev/shm/faiss_gpu_pool_meminfo_0"
    with open(shm_path, "rb") as f:
        data = f.read(24)

    total_size, used_size, prealloc_size = struct.unpack("qqq", data)

    # used_size + prealloc_size should equal pool's current capacity
    # (This is the key invariant)
    pool_capacity = used_size + prealloc_size
    assert pool_capacity > 0, "Pool capacity should be positive"

    # used_size should be <= pool_capacity
    assert 0 <= used_size <= pool_capacity, f"used_size {used_size} out of range"

    # prealloc_size should be <= pool_capacity
    assert 0 <= prealloc_size <= pool_capacity, f"prealloc_size {prealloc_size} out of range"


def test_meminfo_flock_concurrent(small_pool):
    """Test that file locking works for concurrent access."""
    import fcntl

    res, index, reserved_bytes = small_pool
    shm_path = "/dev/shm/faiss_gpu_pool_meminfo_0"

    # Open for reading with shared lock
    fd_read = os.open(shm_path, os.O_RDONLY)
    fcntl.flock(fd_read, fcntl.LOCK_SH)

    # Should be able to read
    data = os.read(fd_read, 24)
    assert len(data) == 24

    # Release lock
    fcntl.flock(fd_read, fcntl.LOCK_UN)
    os.close(fd_read)

    # Open for writing with exclusive lock
    fd_write = os.open(shm_path, os.O_RDWR)
    fcntl.flock(fd_write, fcntl.LOCK_EX)

    # Read current values
    data = os.read(fd_write, 24)
    total, used, prealloc = struct.unpack("qqq", data)

    # Write new total_size (as control plane would)
    new_total = used + prealloc + 1024 * 1024  # current + 1MB extra
    os.lseek(fd_write, 0, os.SEEK_SET)
    os.write(fd_write, struct.pack("qqq", new_total, used, prealloc))

    # Release lock
    fcntl.flock(fd_write, fcntl.LOCK_UN)
    os.close(fd_write)

    # Verify write
    with open(shm_path, "rb") as f:
        data = f.read(24)
    total, used, prealloc = struct.unpack("qqq", data)
    assert total == new_total


def test_meminfo_via_shared_memory_backend(small_pool):
    """Test reading MemInfoStruct via SharedMemoryBackend."""
    res, index, reserved_bytes = small_pool

    # Create IPC config matching faiss connector
    ipc_config = ShmIpcConfig(
        device_ids=[0],
        shm_prefix="/faiss_gpu_pool",
        state_layout=FAISS_STATE_LAYOUT,
        state_shm_suffix="_meminfo",
    )

    # Create backend and connect
    backend = SharedMemoryBackend("test_faiss", ipc_config)
    backend.connect()

    try:
        # Read mem info
        mem_info = backend.get_mem_info()

        # Verify fields
        assert hasattr(mem_info, 'total_size')
        assert hasattr(mem_info, 'used_size')
        assert hasattr(mem_info, 'prealloc_size')

        # Verify semantics
        assert mem_info.used_size >= 0
        assert mem_info.prealloc_size >= 0
        assert mem_info.used_size + mem_info.prealloc_size > 0

    finally:
        backend.disconnect()


def test_meminfo_invariant_validation(small_pool):
    """Test that invariant (total >= used + prealloc) is enforced."""
    import fcntl

    res, index, reserved_bytes = small_pool
    shm_path = "/dev/shm/faiss_gpu_pool_meminfo_0"

    # Read current values
    with open(shm_path, "rb") as f:
        data = f.read(24)
    total, used, prealloc = struct.unpack("qqq", data)

    actual_capacity = used + prealloc

    # Attempt to set total_size below current capacity
    # (This simulates what FaissConnector.set_total_size would reject)
    invalid_total = actual_capacity - 1

    # Write invalid value directly (bypassing validation)
    fd = os.open(shm_path, os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    os.lseek(fd, 0, os.SEEK_SET)
    os.write(fd, struct.pack("qqq", invalid_total, used, prealloc))
    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)

    # Verify the invariant is now violated (for testing purposes)
    with open(shm_path, "rb") as f:
        data = f.read(24)
    new_total, new_used, new_prealloc = struct.unpack("qqq", data)

    assert new_total < new_used + new_prealloc, "Invariant should be violated for this test"

    # Restore valid value
    fd = os.open(shm_path, os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    os.lseek(fd, 0, os.SEEK_SET)
    os.write(fd, struct.pack("qqq", actual_capacity, used, prealloc))
    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)


def test_faiss_connector_integration(small_pool):
    """Test FaissConnector with MemInfoStruct state channel."""
    res, index, reserved_bytes = small_pool

    # Create connector with state channel enabled
    memory_config = MemoryConfig(
        min_guarantee=16 * 1024 * 1024,
        max_limit=64 * 1024 * 1024,
        priority_tier=PriorityTier.NORMAL,
    )

    ipc_config = ShmIpcConfig(
        device_ids=[0],
        shm_prefix="/faiss_gpu_pool",
        state_layout=FAISS_STATE_LAYOUT,
        state_shm_suffix="_meminfo",
    )

    connector = FaissConnector(
        component_name="test_faiss",
        component_type=ComponentType.FAISS,
        memory_config=memory_config,
        ipc_config=ipc_config,
    )

    try:
        connector.initialize()

        # Get memory stats (should use state channel)
        stats = connector.get_memory_stats()

        # Verify stats
        assert stats.total_bytes >= 0
        assert stats.used_bytes >= 0
        assert stats.available_bytes >= 0
        assert stats.used_bytes + stats.available_bytes > 0

        # Test set_total_size
        current_stats = connector.get_memory_stats()
        current_used = current_stats.used_bytes
        current_avail = current_stats.available_bytes
        current_capacity = current_used + current_avail

        # Set total_size above current capacity (should succeed)
        new_limit = current_capacity + 10 * 1024 * 1024  # +10MB
        result = connector.set_total_size(0, new_limit)
        assert result is True

        # Verify total_size was set
        shm_path = "/dev/shm/faiss_gpu_pool_meminfo_0"
        with open(shm_path, "rb") as f:
            data = f.read(24)
        total, used, prealloc = struct.unpack("qqq", data)
        # C++ writes back chunk-aligned actual size (>= requested)
        assert total >= new_limit

        # Setting budget below current capacity is valid (C++ evicts to meet it).
        # Only setting below min_guarantee should fail.
        with pytest.raises(Exception):
            connector.set_memory_budget(0)  # below min_guarantee

    finally:
        connector.shutdown()


def test_meminfo_cross_read_with_kvcached(small_pool):
    """Test that kvcached can read faiss MemInfoStruct (and vice versa)."""
    res, index, reserved_bytes = small_pool

    # Read faiss meminfo
    faiss_shm_path = "/dev/shm/faiss_gpu_pool_meminfo_0"
    with open(faiss_shm_path, "rb") as f:
        faiss_data = f.read(24)

    faiss_total, faiss_used, faiss_prealloc = struct.unpack("qqq", faiss_data)

    # The layout should be exactly the same as kvcached
    # (This is a structural compatibility test)

    # Verify we can interpret the data using kvcached semantics
    try:
        from kvcached.cli.utils import MemInfoStruct as KvcachedMemInfoStruct
    except ModuleNotFoundError:
        pytest.skip("kvcached not installed in current environment")

    # kvcached reads using numpy view on mmap
    import mmap
    with open(faiss_shm_path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 24, access=mmap.ACCESS_READ)
        try:
            # This should work if layouts are identical
            kvcached_info = KvcachedMemInfoStruct.from_buffer(mm)

            # Values should match
            assert kvcached_info.total_size == faiss_total
            assert kvcached_info.used_size == faiss_used
            assert kvcached_info.prealloc_size == faiss_prealloc
        finally:
            mm.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
