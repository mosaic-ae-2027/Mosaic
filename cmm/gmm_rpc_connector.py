"""Read-only MOCI connector backed by the GMM daemon RPC boundary."""

from __future__ import annotations

from gmm.cli.client import GMMClient
from gmm.types import BudgetDomain, ServingInfo


class GMMRPCConnector:
    """Expose the small connector surface required by a local quote adapter.

    The object deliberately has no component-kind field.  Its only observable
    state is a feasible byte domain, current byte budget, and generic serving
    counters obtained through MOCI.
    """

    def __init__(self, client: GMMClient, component_name: str):
        component = str(component_name).strip()
        if not component:
            raise ValueError("component_name must be nonempty")
        self._client = client
        self.component_name = component

    def get_budget_domain(self) -> BudgetDomain:
        value = self._client.get_budget_domain(self.component_name)
        return BudgetDomain(
            minimum_bytes=int(value["minimum_bytes"]),
            maximum_bytes=int(value["maximum_bytes"]),
            quantum_bytes=int(value.get("quantum_bytes", 1)),
            discrete_points_bytes=tuple(
                int(point) for point in value.get("discrete_points_bytes", ())
            ),
        )

    def get_current_budget(self) -> int:
        value = self._client.get_memory_stats(self.component_name)
        return int(
            value.get(
                "allocation_actual_budget_bytes",
                value.get("actual_budget_bytes", value["total_bytes"]),
            )
        )

    def get_serving_info(self) -> ServingInfo:
        value = self._client.get_serving_info(self.component_name)
        return ServingInfo(
            serving_enabled=int(value.get("serving_enabled", 0)),
            sample_interval_ms=int(value.get("sample_interval_ms", 0)),
            arrival_count=int(value.get("arrival_count", 0)),
            completion_count=int(value.get("completion_count", 0)),
            pending_count=int(value.get("pending_count", 0)),
            batch_count=int(value.get("batch_count", 0)),
            last_batch_latency_us=int(value.get("last_batch_latency_us", 0)),
            last_update_ts_us=int(value.get("last_update_ts_us", 0)),
            component_name=self.component_name,
        )
