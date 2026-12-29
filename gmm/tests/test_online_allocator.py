import pytest

from gmm.online.allocator import (
    ExpectedComponentCostQuote,
    ExpectedCostAllocatorError,
    ExpectedGlobalCostCandidate,
    rank_expected_cost_candidates,
)


def _quote(component, target, *, mean, uncertainty):
    return ExpectedComponentCostQuote(
        component_instance_id=component,
        source_budget_bytes=50,
        target_budget_bytes=target,
        service_mean_seconds=mean,
        service_uncertainty_seconds=uncertainty,
        recovery_mean_seconds=0.0,
        recovery_uncertainty_seconds=0.0,
        transition_mean_seconds=0.0,
        transition_uncertainty_seconds=0.0,
        comparison_uncertainty_seconds=uncertainty,
        semantic_epoch=7,
        physical_epoch=f"physical-{component}",
        feasible=True,
    )


def _candidate(candidate, first, second, *, mean, uncertainty):
    return ExpectedGlobalCostCandidate(
        candidate_id=candidate,
        pool_budget_bytes=100,
        reserve_bytes=0,
        quotes=(
            _quote("a", first, mean=mean[0], uncertainty=uncertainty[0]),
            _quote("b", second, mean=mean[1], uncertainty=uncertainty[1]),
        ),
    )


def test_expected_mean_orders_candidates_but_uncertainty_gates_action() -> None:
    current = _candidate(
        "control", 50, 50, mean=(2.0, 2.0), uncertainty=(0.1, 0.1)
    )
    target = _candidate(
        "target", 60, 40, mean=(1.0, 2.0), uncertainty=(1.0, 1.0)
    )

    guarded = rank_expected_cost_candidates(
        (current, target),
        current_candidate_id="control",
        confidence_multiplier=1.0,
    )
    unguarded = rank_expected_cost_candidates(
        (current, target),
        current_candidate_id="control",
        confidence_multiplier=0.0,
    )

    assert guarded.preferred_candidate_id == "target"
    assert guarded.authorized_candidate_id == "control"
    assert unguarded.authorized_candidate_id == "target"


def test_more_precise_semantics_cannot_reverse_expected_cost_preference() -> None:
    current = _candidate(
        "control", 50, 50, mean=(1.0, 1.0), uncertainty=(0.1, 0.1)
    )
    os_target = _candidate(
        "target", 60, 40, mean=(0.5, 1.0), uncertainty=(1.0, 1.0)
    )
    full_target = _candidate(
        "target", 60, 40, mean=(1.5, 1.0), uncertainty=(0.1, 0.1)
    )

    os_decision = rank_expected_cost_candidates(
        (current, os_target),
        current_candidate_id="control",
        confidence_multiplier=1.0,
    )
    full_decision = rank_expected_cost_candidates(
        (current, full_target),
        current_candidate_id="control",
        confidence_multiplier=1.0,
    )

    assert os_decision.preferred_candidate_id == "target"
    assert full_decision.preferred_candidate_id == "control"


def test_equal_expected_cost_uses_the_smallest_budget_movement() -> None:
    current = _candidate(
        "control", 50, 50, mean=(2.0, 2.0), uncertainty=(0.0, 0.0)
    )
    near = _candidate(
        "near", 60, 40, mean=(1.0, 2.0), uncertainty=(0.0, 0.0)
    )
    far = _candidate(
        "far", 80, 20, mean=(1.0, 2.0), uncertainty=(0.0, 0.0)
    )

    decision = rank_expected_cost_candidates(
        (current, far, near),
        current_candidate_id="control",
        confidence_multiplier=0.0,
    )

    assert decision.preferred_candidate_id == "near"


def test_rejects_candidates_from_different_pool_or_observation_cut() -> None:
    current = _candidate(
        "control", 50, 50, mean=(2.0, 2.0), uncertainty=(0.0, 0.0)
    )
    target = _candidate(
        "target", 60, 40, mean=(1.0, 2.0), uncertainty=(0.0, 0.0)
    )
    different_pool = ExpectedGlobalCostCandidate(
        candidate_id="different-pool",
        pool_budget_bytes=110,
        reserve_bytes=10,
        quotes=target.quotes,
    )
    with pytest.raises(ExpectedCostAllocatorError, match="pool budgets differ"):
        rank_expected_cost_candidates(
            (current, different_pool), current_candidate_id="control"
        )

    stale_quote = ExpectedComponentCostQuote(
        **{
            **target.quotes[0].__dict__,
            "semantic_epoch": 8,
            "physical_epoch": "stale-physical-a",
        }
    )
    stale_target = ExpectedGlobalCostCandidate(
        candidate_id="target",
        pool_budget_bytes=100,
        reserve_bytes=0,
        quotes=(stale_quote, target.quotes[1]),
    )
    with pytest.raises(ExpectedCostAllocatorError, match="one source budget and epoch"):
        rank_expected_cost_candidates(
            (current, stale_target), current_candidate_id="control"
        )


def test_accepts_component_local_semantic_epochs_in_one_global_cut() -> None:
    current = _candidate(
        "control", 50, 50, mean=(2.0, 2.0), uncertainty=(0.0, 0.0)
    )
    second = ExpectedComponentCostQuote(
        **{**current.quotes[1].__dict__, "semantic_epoch": 8}
    )
    mixed_epoch = ExpectedGlobalCostCandidate(
        candidate_id="control",
        pool_budget_bytes=100,
        reserve_bytes=0,
        quotes=(current.quotes[0], second),
    )
    decision = rank_expected_cost_candidates(
        (mixed_epoch,), current_candidate_id="control"
    )

    assert decision.authorized_candidate_id == "control"


def test_zero_gpu_budget_is_a_valid_component_opaque_target() -> None:
    offloaded = ExpectedGlobalCostCandidate(
        candidate_id="offloaded",
        pool_budget_bytes=100,
        reserve_bytes=0,
        quotes=(
            _quote("opaque-a", 0, mean=1.0, uncertainty=0.0),
            _quote("opaque-b", 100, mean=1.0, uncertainty=0.0),
        ),
    )
    decision = rank_expected_cost_candidates(
        (offloaded,),
        current_candidate_id="offloaded",
        confidence_multiplier=0.0,
    )
    assert decision.preferred_candidate_id == "offloaded"


def test_infeasible_incumbent_authorizes_nearest_service_feasible_vector() -> None:
    current = _candidate(
        "control", 50, 50, mean=(2.0, 2.0), uncertainty=(100.0, 100.0)
    )
    near = _candidate(
        "near", 60, 40, mean=(9.0, 9.0), uncertainty=(100.0, 100.0)
    )
    far = _candidate(
        "far", 80, 20, mean=(1.0, 1.0), uncertainty=(0.0, 0.0)
    )
    current_bad = ExpectedComponentCostQuote(
        **{
            **current.quotes[0].__dict__,
            "feasible": False,
            "minimum_service_budget_bytes": 60,
        }
    )
    current = ExpectedGlobalCostCandidate(
        candidate_id="control",
        pool_budget_bytes=100,
        reserve_bytes=0,
        quotes=(current_bad, current.quotes[1]),
    )

    decision = rank_expected_cost_candidates(
        (current, far, near),
        current_candidate_id="control",
        confidence_multiplier=100.0,
    )

    assert decision.status == "SERVICE_FEASIBILITY_RECOVERY_REQUIRED"
    assert decision.preferred_candidate_id == "near"
    assert decision.authorized_candidate_id == "near"


def test_jointly_infeasible_pool_serializes_one_component_recovery() -> None:
    def quote(component: str, target: int, floor: int):
        return ExpectedComponentCostQuote(
            component_instance_id=component,
            source_budget_bytes=50,
            target_budget_bytes=target,
            service_mean_seconds=30.0,
            service_uncertainty_seconds=1.0,
            recovery_mean_seconds=0.0,
            recovery_uncertainty_seconds=0.0,
            transition_mean_seconds=0.0,
            transition_uncertainty_seconds=0.0,
            comparison_uncertainty_seconds=1.0,
            semantic_epoch=9,
            physical_epoch=f"physical-{component}",
            feasible=target >= floor,
            minimum_service_budget_bytes=floor,
        )

    def candidate(candidate_id: str, a: int, b: int):
        return ExpectedGlobalCostCandidate(
            candidate_id=candidate_id,
            pool_budget_bytes=100,
            reserve_bytes=0,
            quotes=(quote("a", a, 70), quote("b", b, 60)),
        )

    decision = rank_expected_cost_candidates(
        (
            candidate("control", 50, 50),
            candidate("recover-a", 70, 30),
            candidate("recover-b", 40, 60),
        ),
        current_candidate_id="control",
    )

    assert decision.status == "SERVICE_FEASIBILITY_RECOVERY_REQUIRED"
    assert decision.serialized_service_recovery is True
    assert decision.preferred_candidate_id == "recover-b"
    assert decision.authorized_candidate_id == "recover-b"
    assert decision.recovered_component_ids == ("b",)
    score = next(
        item for item in decision.scores if item["candidate_id"] == "recover-b"
    )
    assert score["admitted"] is False
    assert score["recovery_admitted"] is True


def test_unavailable_incumbent_cost_does_not_trigger_liveness_recovery() -> None:
    current = _candidate(
        "control", 50, 50, mean=(2.0, 2.0), uncertainty=(0.0, 0.0)
    )
    target = _candidate(
        "target", 60, 40, mean=(1.0, 1.0), uncertainty=(0.0, 0.0)
    )
    warming = ExpectedComponentCostQuote(
        **{
            **current.quotes[0].__dict__,
            "service_mean_seconds": None,
            "service_uncertainty_seconds": None,
            "recovery_mean_seconds": None,
            "recovery_uncertainty_seconds": None,
            "transition_mean_seconds": None,
            "transition_uncertainty_seconds": None,
            "comparison_uncertainty_seconds": None,
            "feasible": True,
        }
    )
    current = ExpectedGlobalCostCandidate(
        candidate_id="control",
        pool_budget_bytes=100,
        reserve_bytes=0,
        quotes=(warming, current.quotes[1]),
    )

    with pytest.raises(
        ExpectedCostAllocatorError,
        match="current candidate expected cost is unavailable",
    ):
        rank_expected_cost_candidates(
            (current, target), current_candidate_id="control"
        )
