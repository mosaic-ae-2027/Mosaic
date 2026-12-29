"""
KVCached Connector for GMM Manager.

Provides integration with KVCached components using existing IPC from:
- kvcached/mem_info_tracker.py for shared memory (MemInfoStruct layout)
- kvcached/tp_ipc_util.py for Unix sockets

NOTE: Refactored to budget-only control. GMM sets memory budgets
via SHM total_size; kvcached autonomously manages KV page eviction/mapping.
Removed: allocate_memory, free_memory, evict_memory, resize_memory,
broadcast_map, broadcast_unmap, kv_tensors_created, _mem_info_tracker.
"""

import logging
from datetime import datetime
from typing import Any, Optional
from dataclasses import replace

logger = logging.getLogger(__name__)

from ..exceptions import ConnectorError
from ..ipc import CompositeBackend
from ..ipc.serving_shm import ServingInfoShmChannel
from ..types import (
    BudgetDomain,
    BudgetSnapshot,
    CapabilityProfile,
    ComponentStatus,
    ComponentType,
    KVCACHED_CAPABILITIES,
    LLMBackendType,
    IpcCommand,
    CompositeIpcConfig,
    MemoryConfig,
    MemoryInfo,
    ServingInfo,
    ShmIpcConfig,
    ShmStateLayout,
    MEM_INFO_FIELDS,
    SERVING_INFO_FIELDS,
)
from .base import ComponentConnector


# kvcached MemInfoStruct.SHM_SIZE == 24; must match external segment exactly.
KVCACHED_MEMINFO_STATE_LAYOUT = ShmStateLayout(mem_info_fields=MEM_INFO_FIELDS)


class KVCachedConnector(ComponentConnector):
    """Connector for KVCached components.

    Uses existing IPC from:
    - kvcached SHM: MemInfo only (same layout as MEM_INFO_FIELDS / MemInfoStruct)
    - kvcached/tp_ipc_util.py: Unix sockets (for status queries)

    SHM naming:
    - MemInfo: /dev/shm/{ipc_name} when ipc_name is set, else kvcached_{backend}_{id}
    """

    mem_info_layout = MEM_INFO_FIELDS
    serving_info_layout = SERVING_INFO_FIELDS

    def __init__(
        self,
        component_name: str,
        component_type: ComponentType,
        memory_config: MemoryConfig,
        ipc_config: CompositeIpcConfig
    ):
        super().__init__(component_name, component_type, memory_config, ipc_config)
        self._backend = ipc_config.backend
        self._device_ids = ipc_config.device_ids
        self._tp_size = ipc_config.tp_size
        self._ipc_config = ipc_config
        self._ipc_backend: Optional[CompositeBackend] = None
        # NOTE: ServingInfo SHM channel (separate segment, lazy-opened)
        self._serving_channel = ServingInfoShmChannel(
            f"/dev/shm/kvcached_serving_info_{ipc_config.ipc_name}"
        )

    @property
    def capabilities(self) -> CapabilityProfile:
        """Declared capabilities: divisible KV-cache pool, non-migratable, with a
        synchronous lossy-evict shrink effect and donor/receiver reserve
        obligations."""
        return KVCACHED_CAPABILITIES

    def _get_kvcached_meminfo_shm_name(self) -> str:
        """Get the kvcached MemInfo SHM name.

        Returns:
            SHM name without leading '/', e.g., 'kvcached_SGLang_12345'
        """
        return self._ipc_config.ipc_name

    def initialize(self) -> None:
        """Initialize the connector and establish IPC connections."""
        if self._initialized:
            return

        try:
            shm_name = self._get_kvcached_meminfo_shm_name()
            shm_prefix = f"/{shm_name}"

            # NOTE: Changed to read-write. GMM owns total_size field,
            # kvcached owns used_size/prealloc_size. Field-level ownership split is
            # safe since processes never write the same field.
            shm_config = ShmIpcConfig(
                shm_prefix=shm_prefix,
                device_ids=[],  # Empty to prevent _{device_id} suffix
                state_layout=KVCACHED_MEMINFO_STATE_LAYOUT,
                state_shm_suffix="",  # No suffix, name is already complete
                state_shm_readonly=False,  # Read-write for budget control
                command_struct_size=32,
                opcode_map={},
            )

            ipc_config_with_shm = replace(
                self._ipc_config,
                shm_config=shm_config
            )

            self._ipc_backend = CompositeBackend(
                self._component_name,
                ipc_config_with_shm
            )
            self._ipc_backend.connect()

            if not self._ipc_backend.is_state_connected():
                raise ConnectorError(
                    f"KVCached state channel not connected for '{self._component_name}'. "
                    f"Ensure kvcached MemInfo SHM exists at /dev/shm/{shm_name} "
                    f"(24 bytes). Engine may not be running."
                )

        except Exception as e:
            raise ConnectorError(
                f"Failed to initialize KVCachedConnector for '{self._component_name}': {e}"
            ) from e

        self._initialized = True

    def shutdown(self) -> None:
        """Shutdown the connector and cleanup resources."""
        if self._ipc_backend:
            try:
                self._ipc_backend.disconnect()
            except Exception:
                pass
            self._ipc_backend = None

        # NOTE: Cleanup ServingInfo SHM channel (reader side; do NOT unlink)
        self._serving_channel.close()

        self._initialized = False

    def get_status(self) -> ComponentStatus:
        """Get current component status."""
        if not self._initialized:
            return ComponentStatus(
                name=self._component_name,
                component_type=ComponentType.KVCACHED,
                state="uninitialized",
                last_heartbeat=datetime.now(),
                memory_used_bytes=0,
                memory_total_bytes=0
            )

        try:
            status = self._ipc_backend.query_status()
            status.component_type = ComponentType.KVCACHED
            return status
        except Exception as e:
            return ComponentStatus(
                name=self._component_name,
                component_type=ComponentType.KVCACHED,
                state="error",
                last_heartbeat=datetime.now(),
                memory_used_bytes=0,
                memory_total_bytes=0,
                error_message=str(e)
            )

    def get_memory_stats(self) -> MemoryInfo:
        """Get memory statistics from MemInfoStruct via SHM."""
        if not self._initialized or not self._ipc_backend:
            return MemoryInfo(total_bytes=0, used_bytes=0, prealloc_bytes=0)
        try:
            return self._ipc_backend.get_memory_stats()
        except Exception as e:
            logger.warning(
                "get_memory_stats failed for '%s': %s", self._component_name, e,
            )
            return MemoryInfo(total_bytes=0, used_bytes=0, prealloc_bytes=0)

    def get_budget_domain(self) -> BudgetDomain:
        """Return the CMM-published byte lattice, with no KV geometry."""

        return BudgetDomain(
            minimum_bytes=int(self._memory_config.min_guarantee),
            maximum_bytes=int(self._memory_config.max_limit),
            quantum_bytes=int(self._ipc_config.budget_quantum_bytes),
        )

    # NOTE: Single control-plane method. Writes total_size to SHM.
    # KVCached autonomously evicts/maps KV pages when it observes the budget change.
    def set_memory_budget(self, new_total_bytes: int) -> bool:
        """Set the memory budget by writing total_size to kvcached's SHM.

        Args:
            new_total_bytes: New memory budget in bytes

        Returns:
            True if successfully set

        Raises:
            ConnectorError: If IPC backend not initialized or write fails
        """
        if new_total_bytes < 0:
            raise ConnectorError("new_total_bytes must be non-negative")

        if not self._ipc_backend:
            raise ConnectorError("IPC backend not initialized")

        try:
            self._ipc_backend.set_mem_info_field("total_size", new_total_bytes)
            return True
        except ConnectorError:
            raise
        except Exception as e:
            raise ConnectorError(f"Failed to set memory budget: {e}") from e

    def get_budget_snapshot(self) -> BudgetSnapshot:
        """Read desired and actual budget from KVCached MemInfo.

        KVCached applies budget changes asynchronously, so ``total_size`` can
        already show the desired value while the process still owns
        ``used_size + prealloc_size``. GMM must account by the larger value.
        """
        info = self.get_memory_stats()
        desired = int(info.total_bytes)
        actual = max(desired, int(info.used_bytes) + int(info.prealloc_bytes))
        device_id = int(self._device_ids[0]) if self._device_ids else 0
        return BudgetSnapshot(
            component_name=self._component_name,
            component_type=ComponentType.KVCACHED,
            desired_budget_bytes=desired,
            actual_budget_bytes=actual,
            per_device_desired={device_id: desired},
            per_device_actual={device_id: actual},
            timestamp=info.timestamp or datetime.now(),
            source="kvcached_meminfo",
        )

    # =========================================================================
    # ServingInfo SHM support (delegated to ServingInfoShmChannel)
    # =========================================================================

    def get_serving_info(self) -> ServingInfo:
        """Read serving stats from kvcached's ServingInfo SHM.

        Lazy-opens the SHM on first call. Returns default (zeroed)
        ServingInfo if the SHM does not exist or cannot be read.
        """
        return self._serving_channel.read(self._component_name)

    def set_serving_control(
        self, enabled: bool = True, sample_interval_ms: int = 0
    ) -> bool:
        """Write control fields to kvcached's ServingInfo SHM.

        Args:
            enabled: Whether to enable serving stats collection
            sample_interval_ms: Min interval between SHM updates (0=every loop)

        Returns:
            True if successfully written

        Raises:
            ConnectorError: If SHM does not exist (engine not started)
        """
        try:
            self._serving_channel.write_control(
                enabled=enabled, sample_interval_ms=sample_interval_ms,
            )
            return True
        except Exception as e:
            raise ConnectorError(
                f"ServingInfo SHM not found: {self._serving_channel.shm_path}. "
                f"Engine may not be running. ({e})"
            ) from e
