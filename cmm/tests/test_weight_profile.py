import pytest

from cmm.quote import PrivateInterval
from cmm.weight_profile import (
    BudgetTransitionObservation,
    CausalSharedWeightTargetProfiler,
    SharedWeightTargetProfilerError,
)
from cmm.weight_provider import SharedWeightServingObservation
from gmm.types import BudgetDomain


def _observation(budget):
    return SharedWeightServingObservation(
        budget_bytes=budget,
        arrival_count=0,
        completion_count=0,
        pending_count=0,
        in_flight_count=0,
        active_call_count=0,
        active_root_count=0,
        successor_root_mass=PrivateInterval(0.0, 0.0),
        semantic_epoch=0,
        observed_at_monotonic_ns=1,
    )


def test_discrete_whole_weight_is_one_private_movement_unit():
    profile = CausalSharedWeightTargetProfiler(
        budget_domain=BudgetDomain(0, 100, discrete_points_bytes=(0, 100)),
        cold_setup_upper_seconds=0.1,
        cold_unit_upper_seconds=0.4,
    )
    assert profile(_observation(100), 0).transition_seconds.upper == 0.5


def test_quantized_sparse_weight_scales_cold_bound_by_units():
    profile = CausalSharedWeightTargetProfiler(
        budget_domain=BudgetDomain(0, 400, quantum_bytes=100),
        cold_setup_upper_seconds=0.1,
        cold_unit_upper_seconds=0.2,
    )
    assert profile(_observation(400), 100).transition_seconds.upper == pytest.approx(0.7)


def test_readiness_is_target_relative_and_zero_at_maximum_budget():
    profile = CausalSharedWeightTargetProfiler(
        budget_domain=BudgetDomain(0, 400, quantum_bytes=100),
        cold_setup_upper_seconds=0.0,
        cold_unit_upper_seconds=0.0,
        readiness_delay_seconds=PrivateInterval(1.0, 2.0),
    )
    assert profile(_observation(400), 400).readiness_delay_seconds == PrivateInterval(
        0.0, 0.0
    )
    assert profile(_observation(400), 200).readiness_delay_seconds == PrivateInterval(
        0.5, 1.0
    )


def test_expected_readiness_prior_scales_separately_from_safety_envelope():
    profile = CausalSharedWeightTargetProfiler(
        budget_domain=BudgetDomain(0, 400, quantum_bytes=100),
        cold_setup_upper_seconds=0.0,
        cold_unit_upper_seconds=0.0,
        readiness_delay_seconds=PrivateInterval(0.0, 2.5),
        expected_readiness_delay_seconds=0.058,
        readiness_uncertainty_seconds=0.015,
    )

    midpoint = profile(_observation(400), 200)

    assert midpoint.readiness_delay_seconds == PrivateInterval(0.0, 1.25)
    assert midpoint.expected_readiness_delay_seconds == pytest.approx(0.029)
    assert midpoint.readiness_uncertainty_seconds == pytest.approx(0.0075)


def test_runtime_observations_replace_cold_bound_after_support():
    domain = BudgetDomain(0, 400, quantum_bytes=100)
    profile = CausalSharedWeightTargetProfiler(
        budget_domain=domain,
        cold_setup_upper_seconds=10.0,
        cold_unit_upper_seconds=10.0,
        minimum_transition_observations=2,
    )
    profile.observe_transition(BudgetTransitionObservation(400, 200, 0.2, 10))
    profile.observe_transition(BudgetTransitionObservation(300, 200, 0.1, 20))
    assert profile(_observation(400), 100).transition_seconds.upper == pytest.approx(0.3)


def test_first_expensive_terminal_immediately_raises_optimistic_cold_bound():
    profile = CausalSharedWeightTargetProfiler(
        budget_domain=BudgetDomain(0, 400, quantum_bytes=100),
        cold_setup_upper_seconds=0.1,
        cold_unit_upper_seconds=0.01,
        minimum_transition_observations=2,
    )
    profile.observe_transition(BudgetTransitionObservation(400, 200, 1.0, 10))

    # The one observed transition costs 0.5 seconds per local movement unit.
    # A three-unit target must not keep using the 0.13-second cold estimate.
    assert profile(_observation(400), 100).transition_seconds.upper == pytest.approx(1.5)


def test_service_floor_is_opaque_and_enforced_locally():
    profile = CausalSharedWeightTargetProfiler(
        budget_domain=BudgetDomain(0, 400, quantum_bytes=100),
        cold_setup_upper_seconds=0.0,
        cold_unit_upper_seconds=1.0,
        minimum_service_budget_bytes=100,
    )
    target = profile(_observation(200), 0)
    assert target.minimum_service_budget_bytes == 100
    assert target.feasibility == "INFEASIBLE"


def test_rejects_unaligned_transition_observation():
    profile = CausalSharedWeightTargetProfiler(
        budget_domain=BudgetDomain(0, 400, quantum_bytes=100),
        cold_setup_upper_seconds=0.0,
        cold_unit_upper_seconds=1.0,
    )
    with pytest.raises(SharedWeightTargetProfilerError, match="outside"):
        profile.observe_transition(BudgetTransitionObservation(400, 250, 1.0, 10))
