"""GMM connector for a whole-weight CMM with discrete GPU residency.

The connector consumes only the portable MOCI control plane published by the
standalone embedder: MemInfo, a two-point budget domain, and ServingInfo. The
GMM never imports the model implementation or learns what offload means.
"""

from dataclasses import replace
from datetime import datetime
from typing import Any

from ..exceptions import ConnectorError
from ..ipc.serving_shm import ServingInfoShmChannel
from ..ipc.shm import SharedMemoryBackend
from ..types import (
    BudgetDomain,
    BudgetSnapshot,
    CapabilityProfile,
    ComponentStatus,
    ComponentType,
    EMBEDDING_CAPABILITIES,
    MEM_INFO_FIELDS,
    SERVING_INFO_FIELDS,
    MemoryConfig,
    MemoryInfo,
    ServingInfo,
    ShmIpcConfig,
    ShmStateField,
    ShmStateLayout,
)
from .base import ComponentConnector


_DOMAIN_FIELDS = [
    ShmStateField("domain_min_size", 24, 8, "int64"),
    ShmStateField("domain_max_size", 32, 8, "int64"),
]
EMBEDDING_STATE_LAYOUT = ShmStateLayout(
    mem_info_fields=MEM_INFO_FIELDS,
    custom_fields=_DOMAIN_FIELDS,
)


class EmbeddingModelConnector(ComponentConnector):
    """Connector for an asynchronous two-residency whole-weight CMM."""

    mem_info_layout = MEM_INFO_FIELDS + _DOMAIN_FIELDS
    serving_info_layout = SERVING_INFO_FIELDS

    def __init__(
        self,
        component_name: str,
        component_type: ComponentType,
        memory_config: MemoryConfig,
        ipc_config: Any,
    ):
        super().__init__(component_name, component_type, memory_config, ipc_config)
        if not isinstance(ipc_config, ShmIpcConfig):
            raise ConnectorError("whole-weight connector requires ShmIpcConfig")
        self._device_ids = tuple(
            int(value) for value in (ipc_config.device_ids or [0])
        )
        self._backends = {
            device_id: SharedMemoryBackend(
                component_name,
                replace(
                    ipc_config,
                    device_ids=[device_id],
                    state_layout=EMBEDDING_STATE_LAYOUT,
                    state_shm_suffix="",
                    state_shm_readonly=False,
                ),
            )
            for device_id in self._device_ids
        }
        self._serving = {
            device_id: ServingInfoShmChannel(
                f"/dev/shm/embedder_serving_info_{device_id}"
            )
            for device_id in self._device_ids
        }
        self._domain: BudgetDomain | None = None
        self._local_domains: dict[int, tuple[int, int]] = {}

    @property
    def capabilities(self) -> CapabilityProfile:
        return EMBEDDING_CAPABILITIES

    def initialize(self) -> None:
        if self._initialized:
            return
        try:
            for device_id, backend in self._backends.items():
                backend.connect()
                if not backend.is_state_connected():
                    raise ConnectorError(
                        "component MemInfo state channel is unavailable on "
                        f"device {device_id}"
                    )
            self._domain = self._read_budget_domain()
            configured = (
                int(self._memory_config.min_guarantee),
                int(self._memory_config.max_limit),
            )
            observed = (self._domain.minimum_bytes, self._domain.maximum_bytes)
            if configured != observed:
                raise ConnectorError(
                    "configured memory bounds do not match the CMM-published "
                    f"budget domain: configured={configured}, observed={observed}"
                )
        except Exception:
            for backend in self._backends.values():
                backend.disconnect()
            raise
        self._initialized = True

    def shutdown(self) -> None:
        for channel in self._serving.values():
            channel.close()
        for backend in self._backends.values():
            backend.disconnect()
        self._initialized = False

    def _read_budget_domain(self) -> BudgetDomain:
        rows = []
        for device_id, backend in self._backends.items():
            state = backend.get_custom_state()
            lower = int(state.get("domain_min_size", -1))
            upper = int(state.get("domain_max_size", -1))
            if lower < 0 or upper < lower:
                raise ConnectorError(
                    "invalid CMM-published budget domain on device "
                    f"{device_id}: min={lower}, max={upper}"
                )
            rows.append((lower, upper))
            self._local_domains[device_id] = (lower, upper)
        # One scalar is granted on every managed device.  Account the largest
        # observed footprint so the common budget is safe for every replica.
        lower = max(item[0] for item in rows)
        upper = max(item[1] for item in rows)
        points = (lower,) if lower == upper else (lower, upper)
        return BudgetDomain(
            minimum_bytes=lower,
            maximum_bytes=upper,
            discrete_points_bytes=points,
        )

    def get_budget_domain(self) -> BudgetDomain:
        if self._domain is None:
            raise ConnectorError("connector is not initialized")
        return self._domain

    def get_status(self) -> ComponentStatus:
        try:
            info = self.get_memory_stats()
            return ComponentStatus(
                name=self._component_name,
                component_type=self._component_type,
                state="healthy" if self._initialized else "degraded",
                last_heartbeat=datetime.now(),
                memory_used_bytes=int(info.used_bytes),
                memory_total_bytes=int(info.total_bytes),
            )
        except Exception as exc:
            return ComponentStatus(
                name=self._component_name,
                component_type=self._component_type,
                state="error",
                last_heartbeat=datetime.now(),
                memory_used_bytes=0,
                memory_total_bytes=0,
                error_message=str(exc),
            )

    def get_memory_stats(self) -> MemoryInfo:
        if not self._initialized:
            raise ConnectorError("connector is not initialized")
        rows = [backend.get_mem_info() for backend in self._backends.values()]
        # MOCI's scalar allocation is symmetric per device.  Publish the
        # worst per-device ownership, not a cross-device sum.
        return MemoryInfo(
            total_bytes=max(int(item.total_bytes) for item in rows),
            used_bytes=max(int(item.used_bytes) for item in rows),
            prealloc_bytes=max(int(item.prealloc_bytes) for item in rows),
            timestamp=max(
                (item.timestamp for item in rows if item.timestamp is not None),
                default=datetime.now(),
            ),
            component_name=self._component_name,
        )

    def get_current_budget(self) -> int:
        return int(self.get_memory_stats().total_bytes)

    def get_budget_snapshot(self) -> BudgetSnapshot:
        """Separate requested capacity from committed physical residency.

        ``total_size`` is the controller's requested budget, while
        ``used_size + prealloc_size`` is published by the CMM only after the
        asynchronous whole-weight transition commits.  Treating the request
        itself as actual would acknowledge a grow before its H2D recovery and
        under-measure both transition time and readiness.
        """

        rows = {
            device_id: backend.get_mem_info()
            for device_id, backend in self._backends.items()
        }
        desired = {
            device_id: int(info.total_bytes) for device_id, info in rows.items()
        }
        actual = {}
        for device_id, info in rows.items():
            physical = int(info.used_bytes) + int(info.prealloc_bytes)
            target = int(info.total_bytes)
            local_lower, local_upper = self._local_domains[device_id]
            # Replica allocator footprints can differ slightly.  A common
            # per-device allocation is nevertheless converged once every CMM
            # reaches the local residency endpoint represented by that common
            # point.  Preserve physical bytes in get_memory_stats(); normalize
            # only the public committed allocation here.
            if (
                self._domain is not None
                and target == self._domain.minimum_bytes
                and physical == local_lower
            ) or (
                self._domain is not None
                and target == self._domain.maximum_bytes
                and physical == local_upper
            ):
                actual[device_id] = target
            else:
                actual[device_id] = physical
        return BudgetSnapshot(
            component_name=self._component_name,
            component_type=self._component_type,
            desired_budget_bytes=sum(desired.values()),
            actual_budget_bytes=sum(actual.values()),
            per_device_desired=desired,
            per_device_actual=actual,
            timestamp=datetime.now(),
            source="whole_weight_committed_state",
        )

    def set_memory_budget(self, new_total_bytes: int) -> bool:
        domain = self.get_budget_domain()
        target = int(new_total_bytes)
        if not domain.contains(target):
            raise ConnectorError(
                f"budget {target} is outside the CMM feasible domain "
                f"{domain.discrete_points_bytes}"
            )
        for backend in self._backends.values():
            backend.set_mem_info_field("total_size", target)
        # Used bytes are committed physical state. False means the asynchronous
        # whole-object transition remains pending; it is not an actuation error.
        snapshot = self.get_budget_snapshot()
        return all(
            int(value) == target
            for value in snapshot.per_device_actual.values()
        )

    def get_serving_info(self) -> ServingInfo:
        rows = [
            channel.read(self._component_name)
            for channel in self._serving.values()
        ]
        return ServingInfo(
            serving_enabled=min(int(item.serving_enabled) for item in rows),
            sample_interval_ms=max(int(item.sample_interval_ms) for item in rows),
            arrival_count=sum(int(item.arrival_count) for item in rows),
            completion_count=sum(int(item.completion_count) for item in rows),
            pending_count=sum(int(item.pending_count) for item in rows),
            batch_count=sum(int(item.batch_count) for item in rows),
            last_batch_latency_us=max(
                int(item.last_batch_latency_us) for item in rows
            ),
            last_update_ts_us=max(int(item.last_update_ts_us) for item in rows),
            component_name=self._component_name,
        )

    def set_serving_control(
        self, enabled: bool = True, sample_interval_ms: int = 0
    ) -> bool:
        try:
            for channel in self._serving.values():
                channel.write_control(enabled, sample_interval_ms)
        except Exception as exc:
            raise ConnectorError(
                f"component ServingInfo channel is unavailable: {exc}"
            ) from exc
        return True
