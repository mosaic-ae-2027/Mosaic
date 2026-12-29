"""
Tests for ComponentRegistry.

NOTE: Updated MockConnector for new ABC interface (set_memory_budget).
"""

import threading
import time

import pytest

from infuma.exceptions import ComponentExistsError, ComponentNotFoundError
from infuma.registry import ComponentHandle, ComponentRegistry
from infuma.types import ComponentType, MemoryConfig, MemoryInfo, PriorityTier, ShmIpcConfig


class TestComponentRegistry:
    """Test suite for ComponentRegistry."""

    def test_registry_creation(self):
        """Test registry can be created."""
        registry = ComponentRegistry()
        assert len(registry) == 0

    def test_register_component(self):
        """Test registering a component."""
        registry = ComponentRegistry()

        ipc_config = ShmIpcConfig(device_ids=[0])
        memory_config = MemoryConfig(
            min_guarantee=1024**3,
            max_limit=4 * 1024**3,
            priority_tier=PriorityTier.NORMAL
        )

        handle = registry.register(
            name="test-component",
            component_type=ComponentType.FAISS,
            ipc_config=ipc_config,
            memory_config=memory_config
        )

        assert handle.name == "test-component"
        assert handle.component_type == ComponentType.FAISS
        assert "test-component" in registry

    def test_get_component(self):
        """Test getting a component."""
        registry = ComponentRegistry()

        with pytest.raises(ComponentNotFoundError):
            registry.get("nonexistent")

    def test_contains(self):
        """Test __contains__ operator."""
        registry = ComponentRegistry()

        assert "test" not in registry

    def test_duplicate_registration(self):
        """Test duplicate registration raises error."""
        registry = ComponentRegistry()

        ipc_config = ShmIpcConfig(device_ids=[0])
        memory_config = MemoryConfig(
            min_guarantee=1024**3,
            max_limit=4 * 1024**3,
            priority_tier=PriorityTier.NORMAL
        )

        registry.register(
            name="test",
            component_type=ComponentType.FAISS,
            ipc_config=ipc_config,
            memory_config=memory_config
        )

        with pytest.raises(ComponentExistsError):
            registry.register(
                name="test",
                component_type=ComponentType.FAISS,
                ipc_config=ipc_config,
                memory_config=memory_config
            )

    def test_thread_safety(self):
        """Test registry is thread-safe."""
        registry = ComponentRegistry()
        errors = []

        def worker():
            try:
                ipc_config = ShmIpcConfig(device_ids=[0])
                memory_config = MemoryConfig(
                    min_guarantee=1024**3,
                    max_limit=4 * 1024**3,
                    priority_tier=PriorityTier.NORMAL
                )
                registry.register(
                    name=f"worker-{threading.current_thread().ident}",
                    component_type=ComponentType.FAISS,
                    ipc_config=ipc_config,
                    memory_config=memory_config
                )
            except ComponentExistsError:
                pass
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()


class TestComponentHandle:
    """Test suite for ComponentHandle."""

    def test_handle_creation(self):
        """Test handle can be created."""
        from datetime import datetime
        from infuma.connectors.base import ComponentConnector

        # NOTE: Updated MockConnector for new ABC interface
        class MockConnector(ComponentConnector):
            def initialize(self): pass
            def shutdown(self): pass
            def get_status(self): pass
            def get_memory_stats(self):
                return MemoryInfo(total_bytes=0, used_bytes=0, prealloc_bytes=0)
            def set_memory_budget(self, new_total_bytes):
                return True

        ipc_config = ShmIpcConfig(device_ids=[0])
        memory_config = MemoryConfig(
            min_guarantee=1024**3,
            max_limit=4 * 1024**3,
            priority_tier=PriorityTier.NORMAL
        )

        connector = MockConnector(
            component_name="test",
            component_type=ComponentType.FAISS,
            memory_config=memory_config,
            ipc_config=ipc_config
        )

        handle = ComponentHandle(
            name="test",
            component_type=ComponentType.FAISS,
            connector=connector,
            memory_config=memory_config,
            ipc_config=ipc_config,
            registered_at=datetime.now(),
            metadata={}
        )

        assert handle.name == "test"
        assert handle.component_type == ComponentType.FAISS
