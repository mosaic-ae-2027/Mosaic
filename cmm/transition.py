"""Private adapter for qualified component-neutral transition-cost intervals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Tuple

from cmm.quote import PrivateInterval


SHRINK = "SHRINK"
GROW = "GROW"
_DIRECTIONS = {SHRINK, GROW}


class QualifiedTransitionCostAdapterError(ValueError):
    pass


@dataclass(frozen=True)
class PrivateQualifiedTransitionCostEntry:
    component_instance_id: str
    private_direction: str
    upper_seconds: float

    def __post_init__(self) -> None:
        if not self.component_instance_id:
            raise QualifiedTransitionCostAdapterError("component id is empty")
        if self.private_direction not in _DIRECTIONS:
            raise QualifiedTransitionCostAdapterError(
                "private transition direction is invalid"
            )
        if float(self.upper_seconds) < 0.0:
            raise QualifiedTransitionCostAdapterError(
                "transition upper bound is negative"
            )


@dataclass(frozen=True)
class QualifiedTransitionCostCertificate:
    component_instance_id: str
    source_budget_bytes: int
    target_budget_bytes: int
    interval: PrivateInterval
    observation_count: int
    qualification_decision: str

    def to_public_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.component-transition-cost-interval.v1",
            "component_instance_id": self.component_instance_id,
            "source_budget_bytes": self.source_budget_bytes,
            "target_budget_bytes": self.target_budget_bytes,
            "lower_seconds": self.interval.lower,
            "upper_seconds": self.interval.upper,
            "status": "QUALIFIED_TRANSITION_COST_INTERVAL_AVAILABLE",
            "observation_count": self.observation_count,
            "private_direction_exposed": False,
            "native_action_class_exposed": False,
            "semantic_conditioned": False,
            "point_latency_claimed": False,
            "side_effects": False,
        }


@dataclass(frozen=True)
class QualifiedTransitionCostTable:
    entries: Tuple[PrivateQualifiedTransitionCostEntry, ...]
    allocation_unit_bytes: Tuple[Tuple[str, int], ...]
    maximum_calibrated_movement_units: int
    qualification_decision: str

    def __post_init__(self) -> None:
        units = dict(self.allocation_unit_bytes)
        if (
            not units
            or len(units) != len(self.allocation_unit_bytes)
            or any(int(value) <= 0 for value in units.values())
            or self.maximum_calibrated_movement_units <= 0
        ):
            raise QualifiedTransitionCostAdapterError(
                "transition calibration geometry is invalid"
            )
        keys = [
            (item.component_instance_id, item.private_direction)
            for item in self.entries
        ]
        if not keys or len(keys) != len(set(keys)):
            raise QualifiedTransitionCostAdapterError(
                "transition table is empty or duplicated"
            )
        if {component for component, _ in keys} != set(units):
            raise QualifiedTransitionCostAdapterError(
                "transition entries and component-local geometries differ"
            )

    def quote(
        self,
        component_instance_id: str,
        *,
        source_budget_bytes: int,
        target_budget_bytes: int,
    ) -> QualifiedTransitionCostCertificate:
        source = int(source_budget_bytes)
        target = int(target_budget_bytes)
        moved = abs(target - source)
        if source <= 0 or target <= 0:
            raise QualifiedTransitionCostAdapterError(
                "transition target is outside calibrated byte geometry"
            )
        if moved == 0:
            return QualifiedTransitionCostCertificate(
                component_instance_id=component_instance_id,
                source_budget_bytes=source,
                target_budget_bytes=target,
                interval=PrivateInterval(0.0, 0.0),
                observation_count=0,
                qualification_decision=self.qualification_decision,
            )
        unit_by_component = dict(self.allocation_unit_bytes)
        unit = unit_by_component.get(component_instance_id)
        if unit is None or moved % unit:
            raise QualifiedTransitionCostAdapterError(
                "transition target is outside calibrated byte geometry"
            )
        units = moved // unit
        if units > self.maximum_calibrated_movement_units:
            raise QualifiedTransitionCostAdapterError(
                "transition target exceeds calibrated movement support"
            )
        direction = SHRINK if target < source else GROW
        matches = [
            item
            for item in self.entries
            if item.component_instance_id == component_instance_id
            and item.private_direction == direction
        ]
        if len(matches) != 1:
            raise QualifiedTransitionCostAdapterError(
                "component transition direction is unqualified"
            )
        interval = PrivateInterval(0.0, float(matches[0].upper_seconds))
        return QualifiedTransitionCostCertificate(
            component_instance_id=component_instance_id,
            source_budget_bytes=source,
            target_budget_bytes=target,
            interval=interval,
            observation_count=2,
            qualification_decision=self.qualification_decision,
        )

    def target_is_within_calibrated_support(
        self,
        component_instance_id: str,
        *,
        source_budget_bytes: int,
        target_budget_bytes: int,
    ) -> bool:
        """Check the measured movement radius without hiding bad geometry.

        A geometrically valid target outside the measured radius is simply
        unavailable to this controller cut. Misaligned or unknown component
        geometry remains an error so configuration bugs fail closed.
        """

        source = int(source_budget_bytes)
        target = int(target_budget_bytes)
        if source <= 0 or target <= 0:
            raise QualifiedTransitionCostAdapterError(
                "transition target is outside calibrated byte geometry"
            )
        unit = dict(self.allocation_unit_bytes).get(component_instance_id)
        moved = abs(target - source)
        if unit is None or moved % unit:
            raise QualifiedTransitionCostAdapterError(
                "transition target is outside calibrated byte geometry"
            )
        return moved // unit <= self.maximum_calibrated_movement_units
