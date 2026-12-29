"""EmbedderConnector — InfUMA connector for the whole-unit embedder offload.

The embedder (inside the Faiss server process) self-creates two SHM segments:
  /dev/shm/embedder_meminfo_{dev}       24 B  (MEM_INFO_FIELDS)
  /dev/shm/embedder_serving_info_{dev}  64 B  (SERVING_INFO_FIELDS)

This connector is a pure CLIENT (modeled on KVCachedConnector, SHM-only, no
socket): it OPENS the existing MemInfo segment read/write and drives residency by
writing ``total_size`` (the byte budget). Convergence is observed asynchronously
via ``used_size`` (the embedder is a binary whole-unit component — resident R or
offloaded O — so it needs no ShmControlBlock). Serving metrics come from the
64-byte ServingInfo segment via the shared ServingInfoShmChannel.

Register with ComponentType.CUSTOM:
    registry.register_connector_factory(ComponentType.CUSTOM, EmbedderConnector)
    manager.register(name="embedder", component_type=ComponentType.CUSTOM,
                     ipc_config=ShmIpcConfig(shm_prefix="/embedder_meminfo",
                         device_ids=[dev], state_shm_suffix="",
                         state_shm_readonly=False,
                         state_layout=ShmStateLayout(mem_info_fields=MEM_INFO_FIELDS)),
                     memory_config=MemoryConfig(min_guarantee=O, max_limit=R,
                         priority_tier=PriorityTier.LOW, preemption_enabled=True))
"""

import logging
from datetime import datetime
from typing import Optional

from ..exceptions import ConnectorError
from ..ipc.serving_shm import ServingInfoShmChannel
from ..ipc.shm import SharedMemoryBackend
from ..types import (
    BudgetSnapshot,
    ComponentStatus,
    ComponentType,
    MemoryConfig,
    MemoryInfo,
    ServingInfo,
    ShmIpcConfig,
)
from .base import ComponentConnector

logger = logging.getLogger(__name__)


class EmbedderConnector(ComponentConnector):
    """Connector for the binary whole-unit embedder offload component."""

    def __init__(self, component_name, component_type, memory_config, ipc_config):
        super().__init__(component_name, component_type, memory_config, ipc_config)
        if not isinstance(ipc_config, ShmIpcConfig):
            raise ConnectorError(
                "EmbedderConnector requires a ShmIpcConfig ipc_config "
                f"(got {type(ipc_config).__name__})"
            )
        self._device_ids = list(ipc_config.device_ids) or [0]
        self._backend: Optional[SharedMemoryBackend] = None
        dev = self._device_ids[0]
        self._serving = ServingInfoShmChannel(
            f"/dev/shm/embedder_serving_info_{dev}"
        )

    def initialize(self) -> None:
        if self._initialized:
            return
        try:
            self._backend = SharedMemoryBackend(self._component_name, self._ipc_config)
            self._backend.connect()  # opens the existing MemInfo segment (never creates it)
            if not self._backend.is_state_connected():
                raise ConnectorError(
                    "Embedder MemInfo SHM not connected; ensure the embedder "
                    "created /dev/shm/embedder_meminfo_* before registering."
                )
        except Exception as e:
            raise ConnectorError(
                f"Failed to initialize EmbedderConnector '{self._component_name}': {e}"
            ) from e
        self._initialized = True

    def shutdown(self) -> None:
        if self._backend is not None:
            try:
                self._backend.disconnect()
            except Exception:
                pass
            self._backend = None
        self._serving.close()  # reader side; never unlink (component owns it)
        self._initialized = False

    def get_status(self) -> ComponentStatus:
        state = "healthy" if self._initialized else "uninitialized"
        used = total = 0
        try:
            info = self.get_memory_stats()
            used, total = int(info.used_bytes), int(info.total_bytes)
        except Exception as e:
            state = "error"
            return ComponentStatus(
                name=self._component_name, component_type=self._component_type,
                state=state, last_heartbeat=datetime.now(),
                memory_used_bytes=0, memory_total_bytes=0, error_message=str(e),
            )
        return ComponentStatus(
            name=self._component_name, component_type=self._component_type,
            state=state, last_heartbeat=datetime.now(),
            memory_used_bytes=used, memory_total_bytes=total,
        )

    def get_memory_stats(self) -> MemoryInfo:
        if not self._initialized or self._backend is None:
            return MemoryInfo()
        try:
            return self._backend.get_memory_stats()
        except Exception as e:
            logger.warning("embedder get_memory_stats failed: %s", e)
            return MemoryInfo()

    def set_memory_budget(self, new_total_bytes: int) -> bool:
        """Write the byte budget (total_size). The embedder's poll thread maps it
        to offload (budget < R) / onload (budget >= R) and converges async;
        InfUMA observes convergence via used_size (kvcached-style).
        """
        if new_total_bytes < 0:
            raise ConnectorError("new_total_bytes must be non-negative")
        floor = self._memory_config.min_guarantee
        if new_total_bytes < floor:
            raise ConnectorError(
                f"budget {new_total_bytes} < min_guarantee {floor}"
            )
        if self._backend is None:
            raise ConnectorError("IPC backend not initialized")
        try:
            self._backend.set_mem_info_field("total_size", int(new_total_bytes))
        except Exception as e:
            raise ConnectorError(f"Failed to set embedder budget: {e}") from e
        # Async convergence is exact for this two-point CMM.  ``<=`` would
        # acknowledge a grow while the component was still offloaded.
        try:
            info = self.get_memory_stats()
            actual = int(info.used_bytes) + int(info.prealloc_bytes)
            return actual == int(new_total_bytes)
        except Exception:
            return False

    def get_budget_snapshot(self) -> BudgetSnapshot:
        info = self.get_memory_stats()
        desired = int(info.total_bytes)
        actual = int(info.used_bytes) + int(info.prealloc_bytes)
        dev = self._device_ids[0]
        return BudgetSnapshot(
            component_name=self._component_name,
            component_type=self._component_type,
            desired_budget_bytes=desired,
            actual_budget_bytes=actual,
            per_device_desired={dev: desired},
            per_device_actual={dev: actual},
            timestamp=info.timestamp or datetime.now(),
            source="embedder_meminfo",
        )

    def get_expand_ceiling(self) -> int:
        # Binary component: never useful to grant more than the resident footprint.
        return self._memory_config.max_limit

    def get_serving_info(self) -> ServingInfo:
        return self._serving.read(self._component_name)
