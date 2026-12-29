from cmm.quote import OURS_FULL, OURS_OS, PrivateInterval, lower_component_budget_quote
from cmm.recovery_quote import lower_component_recovery_risk_quote
from cmm.weight_quote import (
    SharedWeightTargetEstimate,
    lower_shared_weight_target,
)
from gmm.online.contracts import FEASIBLE

import pytest


def _estimate(*, target: int, successor_mass: PrivateInterval):
    return SharedWeightTargetEstimate(
        component_instance_id="opaque-component",
        source_budget_bytes=100,
        target_budget_bytes=target,
        current_service_work=PrivateInterval(4.0, 6.0),
        target_service_rate=PrivateInterval(2.0, 4.0),
        expected_target_service_rate=3.0,
        target_service_rate_uncertainty=0.2,
        service_horizon_seconds=10.0,
        successor_root_mass=successor_mass,
        successor_service_work=PrivateInterval(0.0, 0.0),
        successor_readiness_delay_seconds=PrivateInterval(0.5, 1.0),
        successor_service_gap_seconds=PrivateInterval(0.0, 0.0),
        transition_seconds=PrivateInterval(0.1, 0.2),
        feasibility=FEASIBLE,
        minimum_service_budget_bytes=0,
        exact_effect_set=True,
        confidence=0.9,
        semantic_epoch=7,
        physical_epoch="physical-7",
        cut_monotonic_ns=1_000,
        latest_observation_finished_monotonic_ns=900,
    )


def test_weight_semantics_changes_only_successor_debt() -> None:
    certificate = lower_shared_weight_target(
        _estimate(target=0, successor_mass=PrivateInterval(2.0, 3.0)),
        active_call_count=3,
        active_root_count=2,
    )
    os_quote = lower_component_budget_quote(
        certificate.preview, (), arm=OURS_OS
    ).quote
    full_quote = lower_component_budget_quote(
        certificate.preview, (), arm=OURS_FULL
    ).quote

    assert full_quote.service_debt == os_quote.service_debt
    assert full_quote.transition_cost == os_quote.transition_cost
    assert (os_quote.recovery_debt.lower, os_quote.recovery_debt.upper) == (0, 0)
    assert (full_quote.recovery_debt.lower, full_quote.recovery_debt.upper) == (
        1.0,
        3.0,
    )
    assert certificate.service_quote.available is True


def test_weight_expected_recovery_is_available_without_execution_state() -> None:
    certificate = lower_shared_weight_target(
        _estimate(target=0, successor_mass=PrivateInterval(2.0, 2.0)),
        active_call_count=0,
        active_root_count=0,
    )
    os_quote = lower_component_recovery_risk_quote(
        certificate.preview, (), arm=OURS_OS
    )
    full_quote = lower_component_recovery_risk_quote(
        certificate.preview, (), arm=OURS_FULL
    )

    assert os_quote.mean_seconds == 0.0
    assert full_quote.mean_seconds == 1.5
    assert full_quote.uncertainty_seconds == 0.5


def test_public_weight_quote_exposes_only_common_cost_fields() -> None:
    certificate = lower_shared_weight_target(
        _estimate(target=0, successor_mass=PrivateInterval(1.0, 1.0)),
        active_call_count=1,
        active_root_count=1,
    )
    public = lower_component_budget_quote(
        certificate.preview, (), arm=OURS_FULL
    ).quote.to_mapping()
    lowered = str(public).lower()

    assert "weight" not in lowered
    assert "model" not in lowered
    assert "active_call" not in lowered
    assert "root_id" not in lowered


def test_service_comparison_gate_uses_prediction_scale_not_safety_envelope() -> None:
    certificate = lower_shared_weight_target(
        _estimate(target=0, successor_mass=PrivateInterval(0.0, 0.0)),
        active_call_count=3,
        active_root_count=2,
    )

    # Hard service support maps to [2, 9] root-seconds around the 25/6 point
    # estimate. That interval remains visible as the audit uncertainty, while
    # action confidence propagates only the point rate uncertainty.
    assert certificate.service_quote.uncertainty_seconds == pytest.approx(29.0 / 6.0)
    assert certificate.service_quote.comparison_uncertainty_seconds == pytest.approx(
        25.0 / 5.6 - 25.0 / 6.0
    )
