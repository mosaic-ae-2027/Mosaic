"""Component-neutral expected service quote crossing the CMM/GMM boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class ComponentExpectedServiceQuote:
    """A service-cost estimate with no component-native capacity fields."""

    component_instance_id: str
    source_budget_bytes: int
    target_budget_bytes: int
    mean_seconds: float | None
    uncertainty_seconds: float | None
    comparison_uncertainty_seconds: float | None
    status: str
    semantic_epoch: int
    physical_epoch: str
    cut_monotonic_ns: int
    latest_observation_finished_monotonic_ns: int
    current_frontier_horizon_censored: bool | None = None
    service_feasible: bool = True
    minimum_service_budget_bytes: int = 0

    @property
    def available(self) -> bool:
        return self.status == "EXPECTED_SERVICE_COST_AVAILABLE"

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.component-expected-service-quote.v1",
            "component_instance_id": self.component_instance_id,
            "source_budget_bytes": self.source_budget_bytes,
            "target_budget_bytes": self.target_budget_bytes,
            "mean_seconds": self.mean_seconds,
            "uncertainty_seconds": self.uncertainty_seconds,
            "comparison_uncertainty_seconds": (
                self.comparison_uncertainty_seconds
            ),
            "status": self.status,
            "available": self.available,
            "semantic_epoch": self.semantic_epoch,
            "physical_epoch": self.physical_epoch,
            "cut_monotonic_ns": self.cut_monotonic_ns,
            "latest_observation_finished_monotonic_ns": (
                self.latest_observation_finished_monotonic_ns
            ),
            "current_frontier_horizon_censored": (
                self.current_frontier_horizon_censored
            ),
            "service_feasible": bool(self.service_feasible),
            "minimum_service_budget_bytes": int(
                self.minimum_service_budget_bytes
            ),
            "native_capacity_exposed": False,
            "native_reservation_work_exposed": False,
            "native_request_bounds_exposed": False,
            "side_effects": False,
        }
