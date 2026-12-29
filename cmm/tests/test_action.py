import pytest

from cmm.action import (
    NO_OBSERVED_SERVICE_DEMAND,
    SERVICE_BREAKPOINT_CROSSED,
    ComponentActionProgressCertificate,
    ComponentActionProgressCertificateError,
)


def test_component_action_progress_exposes_only_opaque_progress():
    certificate = ComponentActionProgressCertificate(
        component_instance_id="execution",
        source_budget_bytes=100,
        target_budget_bytes=120,
        status=SERVICE_BREAKPOINT_CROSSED,
        service_feasible=True,
        semantic_epoch=7,
        physical_epoch="state-1",
        next_service_breakpoint_progress_fraction=1.0,
        relieved_waiting_fraction_lower=0.5,
    )

    public = certificate.to_public_mapping()
    assert public["material_service_breakpoint_crossed"] is True
    assert public["native_service_unit_exposed"] is False
    assert public["native_capacity_exposed"] is False
    assert public["next_service_breakpoint_progress_fraction"] == 1.0
    assert public["relieved_waiting_fraction_lower"] == 0.5
    assert "root_count" not in public


def test_no_observed_demand_is_unknown_not_a_negative_breakpoint():
    certificate = ComponentActionProgressCertificate(
        component_instance_id="weight",
        source_budget_bytes=100,
        target_budget_bytes=120,
        status=NO_OBSERVED_SERVICE_DEMAND,
        service_feasible=True,
        semantic_epoch=7,
        physical_epoch="state-1",
    )
    assert certificate.material_service_breakpoint_crossed is None


def test_action_progress_requires_growth():
    with pytest.raises(ComponentActionProgressCertificateError):
        ComponentActionProgressCertificate(
            component_instance_id="execution",
            source_budget_bytes=100,
            target_budget_bytes=100,
            status=SERVICE_BREAKPOINT_CROSSED,
            service_feasible=True,
            semantic_epoch=7,
            physical_epoch="state-1",
        )


def test_action_progress_rejects_invalid_normalized_progress():
    with pytest.raises(ComponentActionProgressCertificateError):
        ComponentActionProgressCertificate(
            component_instance_id="execution",
            source_budget_bytes=100,
            target_budget_bytes=110,
            status=SERVICE_BREAKPOINT_CROSSED,
            service_feasible=True,
            semantic_epoch=7,
            physical_epoch="state-1",
            next_service_breakpoint_progress_fraction=1.1,
        )
