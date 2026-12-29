"""
GMMManager - Priority-aware Manager for multi-component memory orchestration.

NOTE: Refactored for budget-based control. GMM sets memory budgets
via strategies; components self-manage internal data. Removed: allocate_memory,
free_memory, emergency_reclaim. Added: set_component_budget, rebalance with
strategy pattern. Fixed: stop() type bug (ComponentHandle vs str).
"""

import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .memory.orchestrator import MemoryOrchestrator
from .monitoring.health import HealthMonitor
from .monitoring.resource_monitor import ResourceMonitor
from .policy.engine import PolicyEngine
from .policy.strategies import AllocationStrategy, CooperativeStrategy
from .registry import ComponentHandle, ComponentRegistry
from .runtime_scaling import RuntimeScalingService
from .types import (
    BudgetSnapshot,
    ComponentStatus,
    ComponentType,
    IpcConfig,
    MemoryConfig,
    MemoryInfo,
    PolicyViolation,
    PriorityTier,
    ServingInfo,
    ServingSnapshot,
)


class GMMManager:
    """
    Priority-aware Manager for multi-component memory orchestration.

    This is the main entry point for the GMM system, providing:
    - Component registration and lifecycle management
    - Budget-based memory allocation via strategies
    - Cross-component memory rebalancing
    - Policy enforcement and violation monitoring

    Thread-safety: All public methods are thread-safe.

    Example:
        manager = GMMManager()

        # Register Faiss component (single GPU: SHM only)
        faiss_handle = manager.register(
            name="faiss-index-0",
            component_type=ComponentType.FAISS,
            ipc_config=ShmIpcConfig(device_ids=[0]),
            memory_config=MemoryConfig(
                min_guarantee=4*1024**3,  # 4GB
                max_limit=16*1024**3,     # 16GB
                priority_tier=PriorityTier.HIGH
            )
        )

        # Multi-GPU: pass all device IDs in ShmIpcConfig
        # ipc_config=ShmIpcConfig(device_ids=[0, 1], shm_prefix="/faiss_gpu_pool")
        # set_memory_budget writes total_size to ALL per-device SHMs.

        # Set budget for a single component
        manager.set_component_budget("faiss-index-0", 8*1024**3)

        # Rebalance all components using priority-aware strategy
        targets = manager.rebalance()
    """

    def __init__(self, total_gpu_memory: Optional[int] = None):
        """Initialize the GMM Manager.

        Args:
            total_gpu_memory: Total GPU memory available (auto-detected if None)
        """
        self._registry = ComponentRegistry()

        self._resource_monitor = ResourceMonitor()
        self._health_monitor = HealthMonitor(self._registry)

        self._orchestrator = MemoryOrchestrator(
            self._registry,
            event_recorder=self._resource_monitor.record_scaling_event
        )

        self._policy_engine = PolicyEngine(self._registry)
        self._total_gpu_memory = total_gpu_memory or self._detect_gpu_memory()

        self._lock = threading.RLock()
        self._resource_monitor_thread: Optional[threading.Thread] = None
        self._serving_monitor_thread: Optional[threading.Thread] = None
        self._runtime_scaling_service: Optional[RuntimeScalingService] = None
        self._running = False

    def _detect_gpu_memory(self) -> int:
        """Auto-detect available GPU memory."""
        try:
            import torch
            if torch.cuda.is_available():
                return sum(
                    torch.cuda.get_device_properties(i).total_memory
                    for i in range(torch.cuda.device_count())
                )
        except ImportError:
            pass
        return 0

    def register(
        self,
        name: str,
        component_type: ComponentType,
        ipc_config: IpcConfig,
        memory_config: MemoryConfig,
        metadata: Optional[Dict[str, Any]] = None,
        component_kind: Optional[str] = None,
    ) -> ComponentHandle:
        """Register a new component with the Manager.

        Args:
            name: Unique component name
            component_type: Type of component (faiss, kvcached, custom)
            ipc_config: IPC configuration for component communication
            memory_config: Memory configuration with priority tier
            metadata: Optional metadata dictionary

        Returns:
            ComponentHandle for the registered component

        Raises:
            ComponentExistsError: If component name already exists
            ConfigurationError: If configuration is invalid
            ConnectorError: If connector initialization fails
        """
        with self._lock:
            if component_kind is None:
                handle = self._registry.register(
                    name=name,
                    component_type=component_type,
                    ipc_config=ipc_config,
                    memory_config=memory_config,
                    metadata=metadata,
                )
            else:
                handle = self._registry.register_component(
                    name=name,
                    kind=component_kind,
                    component_type=component_type,
                    ipc_config=ipc_config,
                    memory_config=memory_config,
                    metadata=metadata,
                )

            # Start monitoring this component
            self._health_monitor.add_component(name)
            self._resource_monitor.register_component(
                name,
                lambda h=handle: self._get_actual_memory_info(h),
            )
            self._resource_monitor.register_serving_getter(
                name,
                handle.connector.get_serving_info
            )

            return handle

    def _get_actual_memory_info(self, handle: ComponentHandle) -> MemoryInfo:
        """MemoryInfo view whose capacity is actual budget, not desired."""
        try:
            snapshot = handle.connector.get_budget_snapshot()
        except Exception:
            snapshot = None
        stats = handle.connector.get_memory_stats()
        if isinstance(snapshot, BudgetSnapshot):
            actual = int(snapshot.actual_budget_bytes)
            # Budget unification: actual IS elastic budget (pool-only).
            # No subtraction needed — fixed overhead is constant, not in budget.
            fixed = max(0, int(getattr(stats, "fixed_bytes", 0)))
            pinned = max(0, int(getattr(stats, "pinned_bytes", 0)))
            return MemoryInfo(
                total_bytes=actual,
                used_bytes=int(stats.used_bytes),
                prealloc_bytes=max(0, actual - int(stats.used_bytes)),
                fixed_bytes=fixed,
                pinned_bytes=pinned,
                timestamp=snapshot.timestamp,
                component_name=handle.name,
            )
        stats.component_name = handle.name
        return stats

    def unregister(self, name: str, force: bool = False) -> None:
        """Unregister a component and cleanup resources.

        Args:
            name: Component name to unregister
            force: If True, unregister even if cleanup fails

        Raises:
            ComponentNotFoundError: If component not found
        """
        with self._lock:
            self._health_monitor.remove_component(name)
            self._resource_monitor.unregister_component(name)
            self._resource_monitor.unregister_serving_getter(name)
            self._policy_engine.clear_latency_tracker(name)
            self._registry.unregister(name, force=force)

    def get_component(self, name: str) -> ComponentHandle:
        """Get component handle by name.

        Args:
            name: Component name

        Returns:
            ComponentHandle for the component

        Raises:
            ComponentNotFoundError: If component not found
        """
        return self._registry.get(name)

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
        return self._registry.list_components(filter_type)

    # NOTE: Direct budget control for a single component
    def set_component_budget(self, component: str, budget_bytes: int) -> bool:
        """Set the memory budget for a single component.

        Writes budget_bytes to the component's SHM total_size field.
        The component autonomously adjusts when it observes the change.

        Args:
            component: Component name
            budget_bytes: New budget in bytes

        Returns:
            True if budget was successfully set

        Raises:
            ComponentNotFoundError: If component not found
            ConnectorError: If budget write fails
        """
        converged, _receipt = self.set_component_budget_with_effect_receipt(
            component, budget_bytes
        )
        return converged

    # NOTE: Strategy-based rebalance replacing old allocate/evict flow
    def rebalance(
        self,
        strategy: Optional[AllocationStrategy] = None,
        dry_run: bool = False,
        respect_bounds: bool = False,
    ) -> Dict[str, int]:
        """Rebalance memory budgets across all components.

        Uses the given strategy (default: CooperativeStrategy) to compute
        target allocation for each component, then writes budgets.

        Args:
            strategy: Allocation strategy (default: CooperativeStrategy)
            dry_run: If True, return plan without executing
            respect_bounds: If True, components whose current SHM budget is
                already within ``[min_guarantee, max_limit]`` are left
                untouched (no SHM write). See
                :py:meth:`MemoryOrchestrator.rebalance` for details.

        Returns:
            Dict mapping component name to allocated bytes
        """
        if strategy is None:
            strategy = CooperativeStrategy()
        with self._lock:
            return self._orchestrator.rebalance(
                strategy=strategy,
                total_budget=self._total_gpu_memory,
                dry_run=dry_run,
                respect_bounds=respect_bounds,
            )

    def get_memory_stats(self, component: Optional[str] = None) -> MemoryInfo:
        """Get memory statistics.

        Args:
            component: Component name (None for system-wide stats)

        Returns:
            MemoryInfo with memory usage information
        """
        with self._lock:
            if component:
                handle = self._registry.get(component)
                return handle.connector.get_memory_stats()
            return self._orchestrator.get_system_memory_stats()

    # NOTE: ServingInfo support for monitoring component serving performance.
    def get_serving_info(self, component: str) -> ServingInfo:
        """Get serving performance info for a component.

        Args:
            component: Component name

        Returns:
            ServingInfo with current serving statistics

        Raises:
            ComponentNotFoundError: If component not found
        """
        handle = self._registry.get(component)
        return handle.connector.get_serving_info()

    def get_budget_domain(self, component: str):
        """Return the component-published byte domain without native state."""

        handle = self._registry.get(component)
        return handle.connector.get_budget_domain()

    def get_all_serving_info(self) -> Dict[str, ServingInfo]:
        """Get serving performance info for all registered components.

        Returns:
            Dict mapping component name to ServingInfo
        """
        result = {}
        for handle in self._registry.list_components():
            try:
                result[handle.name] = handle.connector.get_serving_info()
            except Exception:
                result[handle.name] = ServingInfo(component_name=handle.name)
        return result

    def set_serving_control(
        self, component: str, enabled: bool = True, sample_interval_ms: int = 0
    ) -> bool:
        """Set serving stats collection control for a component.

        Args:
            component: Component name
            enabled: Whether to enable serving stats collection
            sample_interval_ms: Min interval between SHM updates (0=every loop)

        Returns:
            True if successfully set

        Raises:
            ComponentNotFoundError: If component not found
            ConnectorError: If SHM write fails
        """
        handle = self._registry.get(component)
        return handle.connector.set_serving_control(enabled, sample_interval_ms)

    def get_serving_history(
        self,
        component: str,
        since: Optional[Any] = None,
        limit: Optional[int] = None,
    ) -> List[ServingSnapshot]:
        """Get serving stats history for a component.

        Args:
            component: Component name
            since: Only return snapshots after this datetime
            limit: Maximum number of snapshots (newest first)

        Returns:
            List of ServingSnapshot objects
        """
        return self._resource_monitor.get_serving_history(component, since, limit)

    def get_component_status(self, component: str) -> ComponentStatus:
        """Get status of a component.

        Args:
            component: Component name

        Returns:
            ComponentStatus with health information
        """
        handle = self._registry.get(component)
        return handle.connector.get_status()

    def check_policy_violations(
        self,
        component: Optional[str] = None
    ) -> List[PolicyViolation]:
        """Check for policy violations.

        Args:
            component: Component name (None for all components)

        Returns:
            List of PolicyViolation objects
        """
        violations = []

        if component:
            v = self._policy_engine.check_violation(component)
            if v:
                violations.append(v)
        else:
            for handle in self._registry.list_components():
                v = self._policy_engine.check_violation(handle.name)
                if v:
                    violations.append(v)

        return violations

    def set_component_priority(
        self,
        component: str,
        priority_tier: PriorityTier
    ) -> None:
        """Update the priority tier of a component.

        Args:
            component: Component name
            priority_tier: New priority tier

        Raises:
            ComponentNotFoundError: If component not found
        """
        with self._lock:
            handle = self._registry.get(component)
            handle.memory_config.priority_tier = priority_tier

    def start(self) -> None:
        """Start the Manager and all background tasks."""
        with self._lock:
            if self._running:
                return
            self._health_monitor.start()
            self._running = True

    def start_resource_monitoring(self, interval_seconds: float = 5.0) -> None:
        """Start background thread for resource monitoring.

        Args:
            interval_seconds: Polling interval for memory stats collection
        """
        with self._lock:
            if not self._running:
                self.start()
            if self._resource_monitor_thread and self._resource_monitor_thread.is_alive():
                return

        def monitor_loop():
            while self._running:
                try:
                    self._resource_monitor.record_memory_stats()
                except Exception:
                    pass
                time.sleep(interval_seconds)

        self._resource_monitor_thread = threading.Thread(
            target=monitor_loop,
            daemon=True,
            name="ResourceMonitor"
        )
        self._resource_monitor_thread.start()

    def start_serving_monitoring(self, interval_seconds: float = 1.0) -> None:
        """Start background thread for serving stats collection.

        Uses an independent thread from memory monitoring so that serving
        metrics can be sampled at higher frequency (e.g., 1s vs 5s).

        Args:
            interval_seconds: Polling interval for serving stats collection
        """
        with self._lock:
            if not self._running:
                self.start()
            if self._serving_monitor_thread and self._serving_monitor_thread.is_alive():
                return

        def serving_loop():
            while self._running:
                try:
                    self._resource_monitor.record_serving_stats()
                except Exception:
                    pass
                time.sleep(interval_seconds)

        self._serving_monitor_thread = threading.Thread(
            target=serving_loop,
            daemon=True,
            name="ServingMonitor"
        )
        self._serving_monitor_thread.start()

    def redirect_observability_logs(
        self,
        memory_log_path: Optional[str] = None,
        serving_log_path: Optional[str] = None,
        memory_log_interval: float = 5.0,
        serving_sample_interval: float = 1.0,
    ) -> Dict[str, str]:
        """Redirect memory and serving JSONL loggers at runtime.

        Existing logger file handles are closed after the new loggers are
        installed. Monitoring loops are started if they are not already active.
        """
        result: Dict[str, str] = {}
        monitor = self._resource_monitor

        if memory_log_path:
            from .monitoring.memory_logger import MemoryStatsLogger

            old_logger = monitor.get_memory_logger()
            new_logger = MemoryStatsLogger(log_path=memory_log_path)
            monitor.set_memory_logger(new_logger)
            if old_logger is not None and old_logger is not new_logger:
                try:
                    old_logger.close()
                except Exception:
                    pass
            self.start_resource_monitoring(memory_log_interval)
            result["memory_log_path"] = memory_log_path

        if serving_log_path:
            from .monitoring.serving_logger import ServingStatsLogger

            old_logger = monitor.get_serving_logger()
            new_logger = ServingStatsLogger(log_path=serving_log_path)
            monitor.set_serving_logger(new_logger)
            if old_logger is not None and old_logger is not new_logger:
                try:
                    old_logger.close()
                except Exception:
                    pass
            self.start_serving_monitoring(serving_sample_interval)
            result["serving_log_path"] = serving_log_path

        return result

    def start_runtime_scaling(
        self,
        strategy_name: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Start one runtime scaling strategy in a background service."""
        with self._lock:
            if not self._running:
                self.start()
            normalized = (strategy_name or "none").strip().lower()
            if normalized == "none":
                self.stop_runtime_scaling()
                return
            if self._runtime_scaling_service is not None:
                self._runtime_scaling_service.stop()
            service = RuntimeScalingService(
                registry=self._registry,
                strategy_name=normalized,
                config={
                    **(config or {}),
                    "global_budget_bytes": (config or {}).get(
                        "global_budget_bytes", self._total_gpu_memory
                    ),
                },
                event_recorder=self._resource_monitor.record_scaling_event,
                budget_applier=lambda handle, budget: self._orchestrator.apply_component_target(
                    handle,
                    handle.name,
                    int(budget),
                    record_events=False,
                ),
                pending_shrink_processor=self._orchestrator.process_pending_shrink_intents,
                resource_monitor=self._resource_monitor,
            )
            service.start()
            self._runtime_scaling_service = service

    def stop_runtime_scaling(self) -> None:
        """Stop the runtime scaling service if it is active."""
        with self._lock:
            service = self._runtime_scaling_service
            self._runtime_scaling_service = None
        if service is not None:
            service.stop()

    def get_runtime_scaling_state(self) -> Dict[str, Any]:
        """Return runtime scaling service state."""
        service = self._runtime_scaling_service
        if service is None:
            return {"enabled": False}
        return service.get_state()

    def get_resource_monitor(self) -> ResourceMonitor:
        """Get the resource monitor instance."""
        return self._resource_monitor

    def stop(self) -> None:
        """Stop the Manager and cleanup resources."""
        with self._lock:
            if not self._running:
                return
            self._health_monitor.stop()

            # Stop resource monitor threads
            self._running = False
            if self._resource_monitor_thread:
                self._resource_monitor_thread.join(timeout=5.0)
                self._resource_monitor_thread = None
            if self._serving_monitor_thread:
                self._serving_monitor_thread.join(timeout=5.0)
                self._serving_monitor_thread = None
            memory_logger = self._resource_monitor.get_memory_logger()
            if memory_logger is not None:
                try:
                    memory_logger.close()
                except Exception:
                    pass
                self._resource_monitor.set_memory_logger(None)
            serving_logger = self._resource_monitor.get_serving_logger()
            if serving_logger is not None:
                try:
                    serving_logger.close()
                except Exception:
                    pass
                self._resource_monitor.set_serving_logger(None)
            service = self._runtime_scaling_service
            self._runtime_scaling_service = None
            if service is not None:
                service.stop()

            # NOTE: Bug fix: list_components returns ComponentHandle, not str
            for handle in list(self._registry.list_components()):
                try:
                    self.unregister(handle.name, force=True)
                except Exception:
                    pass

    @property
    def is_running(self) -> bool:
        """Check if Manager is running."""
        return self._running

    @property
    def total_gpu_memory(self) -> int:
        """Get total GPU memory."""
        return self._total_gpu_memory

    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()
        return False

    def set_component_budget_with_effect_receipt(
        self, component: str, budget_bytes: int
    ) -> Tuple[bool, Optional[Mapping[str, Any]]]:
        """Apply one target and atomically read its connector-owned receipt."""

        with self._lock:
            handle = self._registry.get(component)
            converged = self._orchestrator.apply_component_target(
                handle,
                component,
                int(budget_bytes),
                record_events=False,
            )
            receipt = (
                getattr(handle.connector, "get_last_budget_effect_receipt", lambda: None)()
                if converged
                else None
            )
            return bool(converged), receipt
