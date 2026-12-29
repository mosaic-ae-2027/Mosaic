"""Component-neutral action-progress certificates.

Candidate evaluation and action binding observe different physical cuts.  A
local CMM may therefore downshift a desired global target to the capacity that
is exactly actionable now.  This module defines the small public certificate
that lets the action controller distinguish a material service step from a
byte move that merely pays transition cost.  Native request, token, page,
weight, or partition state never crosses this boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping


NO_OBSERVED_SERVICE_DEMAND = "NO_OBSERVED_SERVICE_DEMAND"
SERVICE_BREAKPOINT_CROSSED = "SERVICE_BREAKPOINT_CROSSED"
SERVICE_BREAKPOINT_NOT_CROSSED = "SERVICE_BREAKPOINT_NOT_CROSSED"
_STATUSES = {
    NO_OBSERVED_SERVICE_DEMAND,
    SERVICE_BREAKPOINT_CROSSED,
    SERVICE_BREAKPOINT_NOT_CROSSED,
}


class ComponentActionProgressCertificateError(ValueError):
    pass


@dataclass(frozen=True)
class ComponentActionProgressCertificate:
    """Opaque service-progress evidence for one growing component.

    ``material_service_breakpoint_crossed`` is tri-state.  ``None`` means the
    CMM observed no waiting service demand for which growth could be valued;
    it does not claim that the target is bad.  ``False`` means demand exists
    but this projected target does not reach the next local service step.
    ``True`` is positive, component-lowered progress evidence.
    """

    component_instance_id: str
    source_budget_bytes: int
    target_budget_bytes: int
    status: str
    service_feasible: bool
    semantic_epoch: int
    physical_epoch: str
    next_service_breakpoint_progress_fraction: float | None = None
    relieved_waiting_fraction_lower: float = 0.0

    def __post_init__(self) -> None:
        if not str(self.component_instance_id).strip():
            raise ComponentActionProgressCertificateError(
                "component id must be nonempty"
            )
        if (
            isinstance(self.source_budget_bytes, bool)
            or isinstance(self.target_budget_bytes, bool)
            or int(self.source_budget_bytes) < 0
            or int(self.target_budget_bytes) <= int(self.source_budget_bytes)
        ):
            raise ComponentActionProgressCertificateError(
                "action-progress certificate requires positive budget growth"
            )
        if self.status not in _STATUSES:
            raise ComponentActionProgressCertificateError(
                "unknown action-progress status"
            )
        if (
            isinstance(self.semantic_epoch, bool)
            or int(self.semantic_epoch) < 0
            or not str(self.physical_epoch).strip()
        ):
            raise ComponentActionProgressCertificateError(
                "action-progress epochs are invalid"
            )
        progress = self.next_service_breakpoint_progress_fraction
        if progress is not None and (
            isinstance(progress, bool)
            or not math.isfinite(float(progress))
            or not 0.0 <= float(progress) <= 1.0
        ):
            raise ComponentActionProgressCertificateError(
                "next-breakpoint progress must be in [0, 1] when known"
            )
        relief = self.relieved_waiting_fraction_lower
        if (
            isinstance(relief, bool)
            or not math.isfinite(float(relief))
            or not 0.0 <= float(relief) <= 1.0
        ):
            raise ComponentActionProgressCertificateError(
                "relieved waiting fraction must be in [0, 1]"
            )

    @property
    def material_service_breakpoint_crossed(self) -> bool | None:
        if self.status == NO_OBSERVED_SERVICE_DEMAND:
            return None
        return self.status == SERVICE_BREAKPOINT_CROSSED

    def to_public_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.component-action-progress.v1",
            "component_instance_id": self.component_instance_id,
            "source_budget_bytes": int(self.source_budget_bytes),
            "target_budget_bytes": int(self.target_budget_bytes),
            "status": self.status,
            "service_feasible": bool(self.service_feasible),
            "material_service_breakpoint_crossed": (
                self.material_service_breakpoint_crossed
            ),
            "next_service_breakpoint_progress_fraction": (
                self.next_service_breakpoint_progress_fraction
            ),
            "relieved_waiting_fraction_lower": float(
                self.relieved_waiting_fraction_lower
            ),
            "semantic_epoch": int(self.semantic_epoch),
            "physical_epoch": self.physical_epoch,
            "native_service_unit_exposed": False,
            "native_capacity_exposed": False,
            "raw_scope_ids_exposed": False,
            "side_effects": False,
        }
