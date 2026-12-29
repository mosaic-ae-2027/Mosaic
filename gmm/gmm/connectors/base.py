"""
Abstract base class for component connectors.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, Optional

from ..types import (
    BudgetDomain,
    BudgetSnapshot,
    CapabilityProfile,
    ComponentStatus,
    ComponentType,
    MemoryConfig,
    MemoryInfo,
    ServingInfo,
    default_capabilities_for,
)


class ComponentConnector(ABC):
    """Abstract base for component connectors.

    Connectors translate between the Manager's unified API and
    component-specific operations.

    Implementations must be thread-safe and handle all errors explicitly.
    """

    # Declared SHM state layouts for conformance checking. Concrete connectors
    # override these with the field lists they read/write (MemInfo superset and,
    # if they publish serving stats, the ServingInfo layout). ``None`` means the
    # connector does not declare/verify that layout.
    mem_info_layout = None
    serving_info_layout = None

    def __init__(
        self,
        component_name: str,
        component_type: ComponentType,
        memory_config: MemoryConfig,
        ipc_config: Any
    ):
        self._component_name = component_name
        self._component_type = component_type
        self._memory_config = memory_config
        self._ipc_config = ipc_config
        self._initialized = False

    @property
    def component_name(self) -> str:
        """Get component name."""
        return self._component_name

    @property
    def component_type(self) -> ComponentType:
        """Get component type."""
        return self._component_type

    @property
    def capabilities(self) -> CapabilityProfile:
        """Declared capability profile for this component.

        All memory-management policy dispatches from these traits rather than
        from the component-type identity. The base implementation supplies the
        default profile for the connector's type; concrete connectors override
        this to declare their own capabilities explicitly.
        """
        return default_capabilities_for(self._component_type)

    @property
    def memory_config(self) -> MemoryConfig:
        """Get memory configuration."""
        return self._memory_config

    @property
    def is_initialized(self) -> bool:
        """Check if connector is initialized."""
        return self._initialized

    @abstractmethod
    def initialize(self) -> None:
        """Initialize the connector and establish IPC connection.

        Raises:
            ConnectorError: If initialization fails
        """
        raise NotImplementedError("Subclasses must implement initialize()")

    @abstractmethod
    def shutdown(self) -> None:
        """Shutdown the connector and cleanup resources."""
        raise NotImplementedError("Subclasses must implement shutdown()")

    @abstractmethod
    def get_status(self) -> ComponentStatus:
        """Get current component status.

        Returns:
            ComponentStatus with health information

        Raises:
            ConnectorError: If status query fails
        """
        raise NotImplementedError("Subclasses must implement get_status()")

    @abstractmethod
    def get_memory_stats(self) -> MemoryInfo:
        """Get memory statistics.

        Returns:
            MemoryInfo with current memory usage

        Raises:
            ConnectorError: If stats query fails
        """
        raise NotImplementedError("Subclasses must implement get_memory_stats()")

    # NOTE: Single control-plane method replacing allocate_memory/free_memory/evict_memory.
    # GMM sets budgets; components self-manage their internal data.
    @abstractmethod
    def set_memory_budget(self, new_total_bytes: int) -> bool:
        """Set the memory budget (total_size) for this component.

        GMM writes new_total_bytes to the component's MemInfoStruct total_size
        field. The component autonomously adjusts its internal allocation when it
        observes the change (e.g., Faiss evicts IVF lists, KVCached unmaps pages).

        Budget can be set below current used_bytes; the component is responsible
        for evicting data to meet the new budget. The hard floor is
        MemoryConfig.min_guarantee.

        Args:
            new_total_bytes: New memory budget in bytes (must be >= min_guarantee)

        Returns:
            True if the budget was written and the component converged.
            False if the budget was written but resize is still in progress
            (not an error — the component will eventually converge).

        Raises:
            ConnectorError: If new_total_bytes < min_guarantee or write fails
        """
        raise NotImplementedError("Subclasses must implement set_memory_budget()")

    # NOTE: Read the current SHM `total_size` (the budget),
    # explicitly distinct from `get_memory_stats().total_bytes`, since
    # FaissConnector overloads the latter with `used + prealloc`. Callers
    # that need the real budget (e.g., respect_bounds guard) must use this.
    def get_current_budget(self) -> int:
        """Return the current budget (SHM total_size) for this component.

        Default implementation returns get_memory_stats().total_bytes, which
        is correct for connectors whose get_memory_stats returns total_size
        in total_bytes (e.g., KVCachedConnector). Connectors that overload
        total_bytes with used+prealloc (e.g., FaissConnector) MUST override.

        Returns:
            Current budget in bytes, or 0 if unavailable / not initialized.
        """
        try:
            return int(self.get_memory_stats().total_bytes)
        except Exception:
            return 0

    def get_budget_snapshot(self) -> BudgetSnapshot:
        """Return desired and actual budget accounting for this component.

        Default behavior treats ``total_size`` as desired and
        ``max(total_size, used_size + prealloc_size)`` as actual. Connectors
        with stronger telemetry, such as Faiss per-GPU control blocks, should
        override this method.
        """
        info = self.get_memory_stats()
        desired = int(info.total_bytes)
        actual = max(desired, int(info.used_bytes) + int(info.prealloc_bytes))
        return BudgetSnapshot(
            component_name=self._component_name,
            component_type=self._component_type,
            desired_budget_bytes=desired,
            actual_budget_bytes=actual,
            per_device_desired={0: desired},
            per_device_actual={0: actual},
            timestamp=info.timestamp or datetime.now(),
            source="memory_stats",
        )

    # Expand ceiling for runtime scaling pre-check.
    # Returns the effective maximum budget this component can use.
    # FaissConnector overrides with min(max_limit, MUB).
    def get_expand_ceiling(self) -> int:
        """Return the effective maximum budget this component can absorb.

        The gradual controller calls this before committing to a
        shrink-expand cycle. If the expand target is already at its
        ceiling, the entire adjustment is suppressed (no shrink either).

        Default: ``max_limit`` from ``memory_config``.
        Connectors with tighter ceilings (e.g., Faiss MUB) should override.

        Returns:
            Ceiling in bytes, or 0 if unknown (caller skips the check).
        """
        return self._memory_config.max_limit

    def get_budget_domain(self) -> BudgetDomain:
        """Return the CMM's component-neutral feasible public budget set.

        Most existing components expose a byte interval.  Atomic connectors
        override this method with their measured discrete residency points.
        Keeping this at the connector boundary prevents the allocator from
        branching on component identity or inspecting local memory objects.
        """
        return BudgetDomain(
            minimum_bytes=int(self._memory_config.min_guarantee),
            maximum_bytes=int(self.get_expand_ceiling()),
        )

    # NOTE: ServingInfo SHM support. Default returns empty ServingInfo
    # for components that do not expose serving stats (e.g., KVCached).
    # Override in connectors that support it (e.g., FaissConnector).
    def get_serving_info(self) -> ServingInfo:
        """Get serving performance info from the component.

        Returns a default (zeroed) ServingInfo for components that do
        not expose serving stats.

        Returns:
            ServingInfo with current serving statistics
        """
        return ServingInfo(component_name=self._component_name)

    def __enter__(self):
        """Context manager entry."""
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.shutdown()
        return False
