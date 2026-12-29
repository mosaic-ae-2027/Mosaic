"""
Pytest configuration and fixtures.
"""

import pytest

from infuma.types import (
    ComponentType,
    CompositeIpcConfig,
    MemoryConfig,
    PriorityTier,
    ShmIpcConfig,
    SocketIpcConfig,
    LLMBackendType,
)


@pytest.fixture
def sample_memory_config():
    """Sample memory configuration for testing."""
    return MemoryConfig(
        min_guarantee=1024**3,  # 1GB
        max_limit=4 * 1024**3,  # 4GB
        priority_tier=PriorityTier.NORMAL,
        preemption_enabled=True
    )


@pytest.fixture
def critical_memory_config():
    """Critical priority memory configuration."""
    return MemoryConfig(
        min_guarantee=2 * 1024**3,  # 2GB
        max_limit=8 * 1024**3,  # 8GB
        priority_tier=PriorityTier.CRITICAL,
        preemption_enabled=False
    )


@pytest.fixture
def low_priority_memory_config():
    """Low priority memory configuration."""
    return MemoryConfig(
        min_guarantee=512 * 1024**2,  # 512MB
        max_limit=2 * 1024**3,  # 2GB
        priority_tier=PriorityTier.LOW,
        preemption_enabled=True
    )


@pytest.fixture
def shm_ipc_config():
    """Shared memory IPC configuration."""
    return ShmIpcConfig(
        device_ids=[0],
        shm_prefix="/infuma_test",
        command_struct_size=32
    )


@pytest.fixture
def socket_ipc_config():
    """Socket IPC configuration."""
    return SocketIpcConfig(
        socket_dir="/tmp/infuma_test",
        tp_size=1,
        timeout_ms=1000
    )


@pytest.fixture
def composite_ipc_config():
    """Composite IPC configuration."""
    return CompositeIpcConfig(
        backend=LLMBackendType.SGLANG,
        device_ids=[0],
        tp_size=1,
        socket_dir="/tmp/infuma_test",
        timeout_ms=1000,
        ipc_name="test_SGLang_default"
    )
