"""
Component Registry for managing component lifecycle.

Provides thread-safe registration, lookup, and lifecycle management
for all components managed by GMM.
"""

import logging
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Type

from .conformance import check_connector_conformance, check_factory_conformance
from .connectors.base import ComponentConnector
from .exceptions import (
    ComponentExistsError,
    ComponentNotFoundError,
    ConfigurationError,
    ConnectorError,
)
from .types import (
    CapabilityProfile,
    ComponentType,
    IpcConfig,
    MemoryConfig,
    default_capabilities_for,
)

logger = logging.getLogger(__name__)

# Packaging entry-point group through which trusted in-process connectors are
# discovered. Third-party connectors advertise a ``kind = module:Class`` entry.
CONNECTOR_ENTRY_POINT_GROUP = "gmm.connectors"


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
    capabilities: Optional[CapabilityProfile] = None
    component_kind: Optional[str] = None

    @property
    def caps(self) -> CapabilityProfile:
        """Effective capability profile for policy dispatch.

        Prefers the profile recorded at registration, then the connector's
        declared profile, and finally a data-driven default for the component
        type. Policy code dispatches from this, never from ``component_type``.
        """
        if self.capabilities is not None:
            return self.capabilities
        declared = getattr(self.connector, "capabilities", None)
        if isinstance(declared, CapabilityProfile):
            return declared
        return default_capabilities_for(self.component_type)


class ComponentRegistry:
    """Thread-safe registry for managing component lifecycle.

    This registry maintains a mapping of component names to their
    handles and provides lifecycle management operations.

    Thread-safety: All public methods are thread-safe.
    """

    def __init__(self):
        self._components: Dict[str, ComponentHandle] = {}
        self._lock = threading.RLock()
        # Connector factories keyed by string ``component_kind``. Policy is
        # capability-typed; the registry is kind-typed and open (any kind may be
        # registered explicitly or discovered via entry points).
        self._kind_factories: Dict[str, Type[ComponentConnector]] = {}
        self._disabled_kinds: set = set()
        self._entry_points_loaded = False
        self._install_default_kinds()

    def _install_default_kinds(self) -> None:
        """Register the built-in connector kinds (imported lazily)."""
        from .connectors import (
            EmbeddingModelConnector,
            FaissConnector,
            KVCachedConnector,
            LLMEngineConnector,
        )
        defaults = {
            "faiss": FaissConnector,
            "kvcached": KVCachedConnector,
            "llm_engine": LLMEngineConnector,
            "embedding": EmbeddingModelConnector,
        }
        for kind, factory in defaults.items():
            self._kind_factories.setdefault(kind, factory)

    def register_connector_kind(
        self,
        kind: str,
        factory: Type[ComponentConnector],
    ) -> None:
        """Register a connector factory under a string ``component_kind``.

        Raises:
            ConformanceError: If factory is not a ComponentConnector subclass.
        """
        check_factory_conformance(kind, factory)
        with self._lock:
            self._kind_factories[kind] = factory

    def register_connector_factory(
        self,
        component_type: ComponentType,
        factory: Type[ComponentConnector]
    ) -> None:
        """Register a connector factory for a legacy component type.

        Convenience wrapper over :meth:`register_connector_kind` keyed by the
        type's string value.
        """
        self.register_connector_kind(component_type.value, factory)

    def disable_connector_kind(self, kind: str) -> None:
        """Disable a connector kind for ablation.

        New ``register_component`` / ``register`` calls for a disabled kind are
        rejected with ``ConfigurationError``; already-registered components are
        untouched. Idempotent.
        """
        with self._lock:
            self._disabled_kinds.add(kind)

    def enable_connector_kind(self, kind: str) -> None:
        """Re-enable a previously disabled connector kind. Idempotent."""
        with self._lock:
            self._disabled_kinds.discard(kind)

    def list_connector_kinds(self, include_disabled: bool = False) -> List[str]:
        """List registered connector kinds (enabled only, unless requested)."""
        with self._lock:
            kinds = set(self._kind_factories)
            if not include_disabled:
                kinds -= self._disabled_kinds
            return sorted(kinds)

    def discover_connectors(
        self,
        group: str = CONNECTOR_ENTRY_POINT_GROUP,
    ) -> Dict[str, Type[ComponentConnector]]:
        """Discover connector kinds advertised via packaging entry points.

        Loads every ``group`` entry point and registers it as a connector kind.
        A malformed entry point is logged and skipped rather than aborting
        discovery of the rest.

        Returns:
            The newly discovered ``{kind: factory}`` mapping.
        """
        import importlib.metadata as importlib_metadata

        discovered: Dict[str, Type[ComponentConnector]] = {}
        try:
            all_eps = importlib_metadata.entry_points()
        except Exception as exc:  # pragma: no cover - environment dependent
            logger.debug("entry_points() lookup failed: %s", exc)
            return discovered

        if hasattr(all_eps, "select"):
            eps = list(all_eps.select(group=group))
        else:  # pragma: no cover - Python < 3.10 mapping API
            eps = list(all_eps.get(group, []))

        for ep in eps:
            try:
                factory = ep.load()
                self.register_connector_kind(ep.name, factory)
                discovered[ep.name] = factory
            except Exception as exc:
                logger.warning(
                    "Skipping connector entry point '%s': %s", ep.name, exc
                )
        with self._lock:
            self._entry_points_loaded = True
        return discovered

    def _resolve_factory(self, kind: str) -> Type[ComponentConnector]:
        """Resolve a connector factory by kind, discovering entry points once."""
        with self._lock:
            if kind in self._disabled_kinds:
                raise ConfigurationError(
                    f"connector kind '{kind}' is disabled"
                )
            factory = self._kind_factories.get(kind)
        if factory is not None:
            return factory
        # Lazily discover third-party connectors the first time a kind is missing.
        if not self._entry_points_loaded:
            self.discover_connectors()
            with self._lock:
                factory = self._kind_factories.get(kind)
        if factory is None:
            raise ConfigurationError(
                f"No connector factory registered for kind '{kind}'"
            )
        return factory

    def register_component(
        self,
        name: str,
        kind: str,
        ipc_config: IpcConfig,
        memory_config: MemoryConfig,
        metadata: Optional[Dict[str, Any]] = None,
        component_type: ComponentType = ComponentType.CUSTOM,
    ) -> ComponentHandle:
        """Register a component by its string ``component_kind``.

        The kind may be a built-in, an explicitly registered kind, or one
        discovered from a ``gmm.connectors`` entry point.

        Raises:
            ComponentExistsError: If the name is already registered.
            ConformanceError: If the connector fails the conformance check.
            ConfigurationError: If no factory is registered for the kind.
        """
        factory = self._resolve_factory(kind)
        return self._instantiate_and_store(
            name=name,
            kind=kind,
            component_type=component_type,
            factory=factory,
            ipc_config=ipc_config,
            memory_config=memory_config,
            metadata=metadata,
        )

    def register(
        self,
        name: str,
        component_type: ComponentType,
        ipc_config: IpcConfig,
        memory_config: MemoryConfig,
        metadata: Optional[Dict[str, Any]] = None
    ) -> ComponentHandle:
        """Register a new component by legacy ``ComponentType``.

        Resolves the connector factory from the type's string value (``faiss``,
        ``kvcached``, ``custom``) — no per-type branching.

        Raises:
            ComponentExistsError: If component name already exists
            ConformanceError: If the connector fails the conformance check
            ConfigurationError: If no factory is registered for the kind
        """
        kind = component_type.value
        factory = self._resolve_factory(kind)
        return self._instantiate_and_store(
            name=name,
            kind=kind,
            component_type=component_type,
            factory=factory,
            ipc_config=ipc_config,
            memory_config=memory_config,
            metadata=metadata,
        )

    def _instantiate_and_store(
        self,
        name: str,
        kind: str,
        component_type: ComponentType,
        factory: Type[ComponentConnector],
        ipc_config: IpcConfig,
        memory_config: MemoryConfig,
        metadata: Optional[Dict[str, Any]],
    ) -> ComponentHandle:
        with self._lock:
            if name in self._components:
                raise ComponentExistsError(name)

            # Registration-time conformance: factory must be a real connector.
            check_factory_conformance(kind, factory)

            connector = factory(
                component_name=name,
                component_type=component_type,
                memory_config=memory_config,
                ipc_config=ipc_config
            )

            # Conformance: the declared capability profile must be well-formed
            # (rejects contradictory/undeclared capabilities before init).
            check_connector_conformance(kind, connector)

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
                metadata=metadata or {},
                capabilities=getattr(connector, "capabilities", None),
                component_kind=kind,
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
        filter_type: Optional[ComponentType] = None,
        where: Optional[Callable[["ComponentHandle"], bool]] = None,
    ) -> List[ComponentHandle]:
        """List all registered components.

        Args:
            filter_type: Optional filter by component type (legacy convenience).
            where: Optional capability/predicate filter over handles. Preferred
                over ``filter_type`` for policy code so selection is driven by
                declared capabilities rather than component identity.

        Returns:
            List of ComponentHandle objects
        """
        with self._lock:
            handles = list(self._components.values())
            if filter_type:
                handles = [h for h in handles if h.component_type == filter_type]
            if where is not None:
                handles = [h for h in handles if where(h)]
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
