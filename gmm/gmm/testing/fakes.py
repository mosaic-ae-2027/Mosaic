"""Shared fake connectors for tests.

In-process ``ComponentConnector`` doubles that replace ad-hoc inline fakes:

- ``FakeElasticConnector`` — a divisible elastic-block component.
- ``FakeAtomicConnector`` — a whole-weight atomic-monolith component whose
  feasible budget is ``{min_guarantee, max_limit}``.

Both initialise without any hardware/SHM and carry well-formed capability
profiles, so they can be registered in a real ``ComponentRegistry`` and driven
through the conformance kit.
"""

from datetime import datetime
from typing import Any, Optional

from ..connectors.base import ComponentConnector
from ..exceptions import ConnectorError
from ..types import (
    BudgetDomain,
    CapabilityProfile,
    ComponentStatus,
    ComponentType,
    Granularity,
    MEM_INFO_FIELDS,
    MemoryConfig,
    MemoryEffect,
    MemoryInfo,
)

FAKE_ELASTIC_CAPABILITIES = CapabilityProfile(
    granularity=Granularity.ELASTIC_BLOCK,
    effects=frozenset({MemoryEffect.SYNC_SHRINK, MemoryEffect.LOSSY_EVICT}),
    migratable=False,
)
FAKE_ATOMIC_CAPABILITIES = CapabilityProfile(
    granularity=Granularity.ATOMIC_MONOLITH,
    effects=frozenset({MemoryEffect.PINNED_NONEVICTABLE}),
    migratable=False,
)


class FakeElasticConnector(ComponentConnector):
    """Divisible elastic-block connector double (in-process)."""

    profile: CapabilityProfile = FAKE_ELASTIC_CAPABILITIES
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
        self.used_bytes = 0

    @property
    def capabilities(self) -> CapabilityProfile:
        return self.profile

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
            memory_used_bytes=int(self.used_bytes),
            memory_total_bytes=self._budget,
        )

    def get_memory_stats(self) -> MemoryInfo:
        return MemoryInfo(
            total_bytes=self._budget,
            used_bytes=int(self.used_bytes),
            prealloc_bytes=0,
            timestamp=datetime.now(),
        )

    def get_current_budget(self) -> int:
        return self._budget

    def set_memory_budget(self, new_total_bytes: int) -> bool:
        floor = int(self._memory_config.min_guarantee)
        if int(new_total_bytes) < floor:
            raise ConnectorError(
                f"budget {new_total_bytes} below min_guarantee {floor} for "
                f"'{self._component_name}'"
            )
        self._budget = int(new_total_bytes)
        return True


class FakeAtomicConnector(ComponentConnector):
    """Whole-weight atomic-monolith connector double (in-process).

    Feasible budget is ``{min_guarantee, max_limit}``, representing two opaque
    physical residency states without assuming that the lower state uses zero
    GPU memory.
    """

    profile: CapabilityProfile = FAKE_ATOMIC_CAPABILITIES
    mem_info_layout = MEM_INFO_FIELDS

    def __init__(
        self,
        component_name: str,
        component_type: ComponentType,
        memory_config: MemoryConfig,
        ipc_config: Any,
    ):
        super().__init__(component_name, component_type, memory_config, ipc_config)
        self._offloaded_size = int(memory_config.min_guarantee)
        self._full_size = int(memory_config.max_limit)
        self._resident = True

    @property
    def capabilities(self) -> CapabilityProfile:
        return self.profile

    @property
    def _budget(self) -> int:
        return self._full_size if self._resident else self._offloaded_size

    def get_budget_domain(self) -> BudgetDomain:
        points = (
            (self._offloaded_size,)
            if self._offloaded_size == self._full_size
            else (self._offloaded_size, self._full_size)
        )
        return BudgetDomain(
            minimum_bytes=self._offloaded_size,
            maximum_bytes=self._full_size,
            discrete_points_bytes=points,
        )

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
            memory_used_bytes=self._budget,
            memory_total_bytes=self._full_size,
        )

    def get_memory_stats(self) -> MemoryInfo:
        return MemoryInfo(
            total_bytes=self._budget,
            used_bytes=self._budget,
            prealloc_bytes=0,
            fixed_bytes=self._full_size,
            pinned_bytes=self._budget,
            timestamp=datetime.now(),
        )

    def get_current_budget(self) -> int:
        return self._budget

    def set_memory_budget(self, new_total_bytes: int) -> bool:
        """Accept only the two public residency points."""
        target = int(new_total_bytes)
        if not self.get_budget_domain().contains(target):
            raise ValueError("infeasible atomic budget")
        self._resident = target == self._full_size
        return True
