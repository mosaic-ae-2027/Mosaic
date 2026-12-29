"""
Component Registry for managing component lifecycle.

Provides thread-safe registration, lookup, and lifecycle management
for all components managed by InfUMA.
"""

import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Type

from .connectors.base import ComponentConnector
from .exceptions import ComponentExistsError, ComponentNotFoundError
from .types import ComponentType, IpcConfig, MemoryConfig


@dataclass
class ComponentHandle:
    """Handle to a registered component."""
    name: str
    component_type: ComponentType
    connector: ComponentConnector
    memory_config: MemoryConfig
    ipc_config: IpcConfig
    registered_at: datetime
    metadata: Dict[str, Any]


class ComponentRegistry:
    """Thread-safe registry for managing component lifecycle.

    This registry maintains a mapping of component names to their
    handles and provides lifecycle management operations.

    Thread-safety: All public methods are thread-safe.
    """

    def __init__(self):
        self._components: Dict[str, ComponentHandle] = {}
        self._lock = threading.RLock()
        self._connector_factory: Dict[ComponentType, Type[ComponentConnector]] = {}

    def register_connector_factory(
        self,
        component_type: ComponentType,
        factory: Type[ComponentConnector]
    ) -> None:
        """Register a connector factory for a component type.

        Args:
            component_type: The component type to register for
            factory: The connector class to instantiate

        Raises:
            ValueError: If factory is not a ComponentConnector subclass
        """
        if not issubclass(factory, ComponentConnector):
            raise ValueError(f"Factory must be a ComponentConnector subclass, got {factory}")
        self._connector_factory[component_type] = factory

    def register(
        self,
        name: str,
        component_type: ComponentType,
        ipc_config: IpcConfig,
        memory_config: MemoryConfig,
        metadata: Optional[Dict[str, Any]] = None
    ) -> ComponentHandle:
        """Register a new component.

        Args:
            name: Unique component name
            component_type: Type of component
            ipc_config: IPC configuration
            memory_config: Memory configuration
            metadata: Optional metadata dictionary

        Returns:
            ComponentHandle for the registered component

        Raises:
            ComponentExistsError: If component name already exists
            ConfigurationError: If connector factory not registered for type
        """
        with self._lock:
            if name in self._components:
                raise ComponentExistsError(name)

            # Get connector factory for this component type
            factory = self._connector_factory.get(component_type)
            if factory is None:
                from .connectors import FaissConnector, KVCachedConnector
                # Auto-register default factories
                if component_type == ComponentType.FAISS:
                    factory = FaissConnector
                elif component_type == ComponentType.KVCACHED:
                    factory = KVCachedConnector
                else:
                    raise ConfigurationError(
                        f"No connector factory registered for component type {component_type}"
                    )

            # Create connector instance
            connector = factory(
                component_name=name,
                component_type=component_type,
                memory_config=memory_config,
                ipc_config=ipc_config
            )

            # Initialize connector
            try:
                connector.initialize()
            except Exception as e:
                raise ConnectorError(
                    f"Failed to initialize connector for '{name}': {e}"
                ) from e

            handle = ComponentHandle(
                name=name,
                component_type=component_type,
                connector=connector,
                memory_config=memory_config,
                ipc_config=ipc_config,
                registered_at=datetime.now(),
                metadata=metadata or {}
            )

            self._components[name] = handle
            return handle

    def unregister(self, name: str, force: bool = False) -> None:
        """Deregister a component and cleanup resources.

        Args:
            name: Component name to unregister
            force: If True, unregister even if connector shutdown fails

        Raises:
            ComponentNotFoundError: If component not found
            ConnectorError: If connector shutdown fails and force=False
        """
        with self._lock:
            if name not in self._components:
                raise ComponentNotFoundError(name)

            handle = self._components.pop(name)

            try:
                handle.connector.shutdown()
            except Exception as e:
                if not force:
                    # Restore handle if shutdown failed
                    self._components[name] = handle
                    raise ConnectorError(
                        f"Failed to shutdown connector for '{name}': {e}"
                    ) from e
                # Otherwise, log and continue

    def get(self, name: str) -> ComponentHandle:
        """Get component handle by name.

        Args:
            name: Component name

        Returns:
            ComponentHandle for the component

        Raises:
            ComponentNotFoundError: If component not found
        """
        with self._lock:
            if name not in self._components:
                raise ComponentNotFoundError(name)
            return self._components[name]

    def list_components(
        self,
        filter_type: Optional[ComponentType] = None
    ) -> List[ComponentHandle]:
        """List all registered components.

        Args:
            filter_type: Optional filter by component type

        Returns:
            List of ComponentHandle objects
        """
        with self._lock:
            handles = list(self._components.values())
            if filter_type:
                handles = [h for h in handles if h.component_type == filter_type]
            return handles

    def get_all_memory_usage(self) -> Dict[str, int]:
        """Get memory usage for all components.

        Returns:
            Dictionary mapping component name to bytes used
        """
        with self._lock:
            result = {}
            for name, handle in self._components.items():
                try:
                    stats = handle.connector.get_memory_stats()
                    result[name] = stats.used_bytes
                except Exception:
                    result[name] = 0
            return result

    def get_total_memory_usage(self) -> int:
        """Get total memory usage across all components.

        Returns:
            Total bytes used by all components
        """
        return sum(self.get_all_memory_usage().values())

    def __contains__(self, name: str) -> bool:
        """Check if component is registered."""
        with self._lock:
            return name in self._components

    def __len__(self) -> int:
        """Get number of registered components."""
        with self._lock:
            return len(self._components)


# Import at end to avoid circular imports
from .exceptions import ConnectorError, ConfigurationError
