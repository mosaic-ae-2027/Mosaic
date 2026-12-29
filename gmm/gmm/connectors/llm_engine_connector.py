"""Connector for a second elastic LLM inference engine.

This is an additional LLM-serving engine kind (distinct from kvcached) whose KV
pool is an elastic byte budget. It manages the budget in process; a production
variant wires the same control plane over SHM as the other elastic connectors.
Registered as a trusted in-process Python connector via the ``gmm.connectors``
entry-point group.
"""

from datetime import datetime
from typing import Any

from ..exceptions import ConnectorError
from ..types import (
    CapabilityProfile,
    ComponentStatus,
    ComponentType,
    LLM_ENGINE_CAPABILITIES,
    MEM_INFO_FIELDS,
    MemoryConfig,
    MemoryInfo,
)
from .base import ComponentConnector


class LLMEngineConnector(ComponentConnector):
    """Elastic-block connector for a generic LLM inference engine's KV pool."""

    mem_info_layout = MEM_INFO_FIELDS

    def __init__(
        self,
        component_name: str,
        component_type: ComponentType,
        memory_config: MemoryConfig,
        ipc_config: Any,
    ):
        super().__init__(component_name, component_type, memory_config, ipc_config)
        self._budget = int(memory_config.min_guarantee)
        self._used = 0

    @property
    def capabilities(self) -> CapabilityProfile:
        """Divisible KV pool, non-migratable, asynchronous lossy shrink."""
        return LLM_ENGINE_CAPABILITIES

    def initialize(self) -> None:
        self._initialized = True

    def shutdown(self) -> None:
        self._initialized = False

    def get_status(self) -> ComponentStatus:
        return ComponentStatus(
            name=self._component_name,
            component_type=self._component_type,
            state="healthy" if self._initialized else "degraded",
            last_heartbeat=datetime.now(),
            memory_used_bytes=self._used,
            memory_total_bytes=self._budget,
        )

    def get_memory_stats(self) -> MemoryInfo:
        return MemoryInfo(
            total_bytes=self._budget,
            used_bytes=self._used,
            prealloc_bytes=0,
            timestamp=datetime.now(),
        )

    def set_memory_budget(self, new_total_bytes: int) -> bool:
        floor = int(self._memory_config.min_guarantee)
        if int(new_total_bytes) < floor:
            raise ConnectorError(
                f"budget {new_total_bytes} below min_guarantee {floor} for "
                f"'{self._component_name}'"
            )
        self._budget = int(new_total_bytes)
        return True
