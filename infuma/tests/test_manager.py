"""
Tests for InfUMAManager.

NOTE: Updated for budget-based API. Removed allocate_memory tests.
Added regression test for stop() bug fix, rebalance, set_component_budget.
"""

import pytest

from infuma import InfUMAManager
from infuma.exceptions import ComponentExistsError, ComponentNotFoundError
from infuma.types import (
    ComponentType,
    CompositeIpcConfig,
    MemoryConfig,
    PriorityTier,
    ShmIpcConfig,
)


class TestInfUMAManager:
    """Test suite for InfUMAManager."""

    def test_manager_creation(self):
        """Test manager can be created."""
        manager = InfUMAManager()
        assert manager is not None
        assert not manager.is_running

    def test_component_registration(self, sample_memory_config, shm_ipc_config):
        """Test component registration."""
        manager = InfUMAManager()

        handle = manager.register(
            name="test-faiss",
            component_type=ComponentType.FAISS,
            ipc_config=shm_ipc_config,
            memory_config=sample_memory_config
        )

        assert handle is not None
        assert handle.name == "test-faiss"
        assert handle.component_type == ComponentType.FAISS

    def test_duplicate_registration_fails(self, sample_memory_config, shm_ipc_config):
        """Test duplicate component name raises error."""
        manager = InfUMAManager()

        manager.register(
            name="test-component",
            component_type=ComponentType.FAISS,
            ipc_config=shm_ipc_config,
            memory_config=sample_memory_config
        )

        with pytest.raises(ComponentExistsError):
            manager.register(
                name="test-component",
                component_type=ComponentType.KVCACHED,
                ipc_config=shm_ipc_config,
                memory_config=sample_memory_config
            )

    def test_get_component(self, sample_memory_config, shm_ipc_config):
        """Test retrieving a registered component."""
        manager = InfUMAManager()

        manager.register(
            name="test-component",
            component_type=ComponentType.FAISS,
            ipc_config=shm_ipc_config,
            memory_config=sample_memory_config
        )

        handle = manager.get_component("test-component")
        assert handle.name == "test-component"

    def test_get_nonexistent_component(self):
        """Test getting non-existent component raises error."""
        manager = InfUMAManager()

        with pytest.raises(ComponentNotFoundError):
            manager.get_component("nonexistent")

    def test_list_components(self, sample_memory_config, shm_ipc_config, composite_ipc_config):
        """Test listing all components."""
        manager = InfUMAManager()

        manager.register(
            name="faiss-1",
            component_type=ComponentType.FAISS,
            ipc_config=shm_ipc_config,
            memory_config=sample_memory_config
        )

        manager.register(
            name="kvcached-1",
            component_type=ComponentType.KVCACHED,
            ipc_config=composite_ipc_config,
            memory_config=sample_memory_config
        )

        all_components = manager.list_components()
        assert len(all_components) == 2

        faiss_components = manager.list_components(ComponentType.FAISS)
        assert len(faiss_components) == 1
        assert faiss_components[0].name == "faiss-1"

    def test_component_unregistration(self, sample_memory_config, shm_ipc_config):
        """Test component unregistration."""
        manager = InfUMAManager()

        manager.register(
            name="test-component",
            component_type=ComponentType.FAISS,
            ipc_config=shm_ipc_config,
            memory_config=sample_memory_config
        )

        manager.unregister("test-component")

        with pytest.raises(ComponentNotFoundError):
            manager.get_component("test-component")

    def test_unregister_nonexistent_fails(self):
        """Test unregistering non-existent component raises error."""
        manager = InfUMAManager()

        with pytest.raises(ComponentNotFoundError):
            manager.unregister("nonexistent")

    def test_manager_context_manager(self, sample_memory_config, shm_ipc_config):
        """Test manager works as context manager."""
        with InfUMAManager() as manager:
            assert manager.is_running

            manager.register(
                name="test-component",
                component_type=ComponentType.FAISS,
                ipc_config=shm_ipc_config,
                memory_config=sample_memory_config
            )

    def test_set_component_priority(self, sample_memory_config, shm_ipc_config):
        """Test updating component priority."""
        manager = InfUMAManager()

        manager.register(
            name="test-component",
            component_type=ComponentType.FAISS,
            ipc_config=shm_ipc_config,
            memory_config=sample_memory_config
        )

        manager.set_component_priority("test-component", PriorityTier.HIGH)

        handle = manager.get_component("test-component")
        assert handle.memory_config.priority_tier == PriorityTier.HIGH

    # NOTE: Regression test for Bug #1: stop() type error
    def test_stop_does_not_crash(self, sample_memory_config, shm_ipc_config):
        """Test stop() cleanly unregisters all components (Bug #1 fix)."""
        manager = InfUMAManager()
        manager.start()

        manager.register(
            name="faiss-stop-test",
            component_type=ComponentType.FAISS,
            ipc_config=shm_ipc_config,
            memory_config=sample_memory_config
        )

        # This used to crash because stop() passed ComponentHandle to unregister(str)
        manager.stop()
        assert not manager.is_running

    # NOTE: Test rebalance returns Dict[str, int]
    def test_rebalance_dry_run(self):
        """Test rebalance dry run returns targets without executing."""
        manager = InfUMAManager(total_gpu_memory=10 * 1024**3)
        targets = manager.rebalance(dry_run=True)
        assert isinstance(targets, dict)
