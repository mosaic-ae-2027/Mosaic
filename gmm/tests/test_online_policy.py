import copy

import pytest

from gmm.online.policy import (
    CONFIDENCE_BOUNDED_BYTE_PROBE,
    DIRECT_FEASIBLE_GLOBAL_TARGET,
    ExpectedCostRecedingPolicyError,
    OS_SANCTIONED_SEMANTIC_ELASTICITY_DESCENT,
    OS_SANCTIONED_SEMANTIC_GUARD,
    OS_SANCTIONED_SEMANTIC_PARETO_DESCENT,
    OS_SANCTIONED_SEMANTIC_VIABILITY_DESCENT,
    RecedingExpectedCostPolicy,
    adjacent_preference,
    confidence_bounded_preference,
    direct_preference,
    os_sanctioned_semantic_guard_preference,
    os_sanctioned_semantic_pareto_preference,
    os_sanctioned_semantic_viability_preference,
)


def shadow(*, current="control", preferred="childward_q16", q8=9.0, q16=8.0):
    vectors = {
        "control": {"a": 50, "b": 50},
        "childward_q8": {"a": 40, "b": 60},
        "childward_q16": {"a": 30, "b": 70},
        "parentward_q8": {"a": 60, "b": 40},
    }
    costs = {
        "control": 10.0,
        "childward_q8": q8,
        "childward_q16": q16,
        "parentward_q8": 11.0,
    }
    scores = [
        {
            "candidate_id": candidate,
            "expected_total_seconds": cost,
            "movement_bytes": sum(
                abs(target - vectors[current][component])
                for component, target in vectors[candidate].items()
            ),
            "admitted": True,
        }
        for candidate, cost in costs.items()
    ]
    quotes = {
        candidate: {
            component: {
                "source_budget_bytes": source,
                "target_budget_bytes": target,
            }
            for component, target in vector.items()
            for source in (vectors[current][component],)
        }
        for candidate, vector in vectors.items()
    }
    return {
        "ours_os": {
            "current_candidate_id": current,
            "preferred_candidate_id": preferred,
            "authorized_candidate_id": preferred,
            "scores": scores,
        },
        "component_quotes": {"OURS_OS": quotes},
    }


def with_full(
    value,
    *,
    preferred="childward_q16",
    control=10.0,
    q8=9.0,
    q16=8.0,
):
    result = copy.deepcopy(value)
    scores = copy.deepcopy(result["ours_os"]["scores"])
    costs = {
        "control": control,
        "childward_q8": q8,
        "childward_q16": q16,
    }
    for score in scores:
        candidate = score["candidate_id"]
        if candidate in costs:
            score["expected_total_seconds"] = costs[candidate]
    result["ours_full"] = {
        "current_candidate_id": result["ours_os"]["current_candidate_id"],
        "preferred_candidate_id": preferred,
        "authorized_candidate_id": preferred,
        "scores": scores,
    }
    result["component_quotes"]["OURS_FULL"] = copy.deepcopy(
        result["component_quotes"]["OURS_OS"]
    )
    return result


def test_projects_far_optimum_to_nearest_improving_same_direction_move():
    result = adjacent_preference(shadow(), arm="OURS_OS")
    assert result.global_preferred_candidate_id == "childward_q16"
    assert result.bounded_candidate_id == "childward_q8"
    assert result.expected_improvement_seconds == 1.0


def test_direct_projection_executes_closed_global_target_once():
    result = direct_preference(shadow(), arm="OURS_OS")
    assert result.global_preferred_candidate_id == "childward_q16"
    assert result.bounded_candidate_id == "childward_q16"
    assert result.expected_improvement_seconds == 2.0


def test_confidence_bounded_projection_probes_one_edge_when_uncertain():
    value = shadow()
    value["ours_os"]["authorized_candidate_id"] = "control"
    result = confidence_bounded_preference(value, arm="OURS_OS")
    assert result.global_preferred_candidate_id == "childward_q16"
    assert result.bounded_candidate_id == "childward_q8"
    assert result.confidence_status == "UNCERTAIN_MINIMUM_BYTE_PROBE"


def test_confidence_bounded_projection_holds_when_admission_removes_preference():
    value = shadow()
    value["ours_os"]["authorized_candidate_id"] = "control"
    for score in value["ours_os"]["scores"]:
        if score["candidate_id"] == "childward_q16":
            score["admitted"] = False

    result = confidence_bounded_preference(value, arm="OURS_OS")

    assert result.global_preferred_candidate_id == "childward_q16"
    assert result.bounded_candidate_id == "control"
    assert result.expected_improvement_seconds == 0.0
    assert result.movement_bytes == 0
    assert result.confidence_status == "ADMISSION_BOUNDED_HOLD"


def test_admission_veto_overrides_stale_target_authorization():
    value = shadow()
    for score in value["ours_os"]["scores"]:
        if score["candidate_id"] == "childward_q16":
            score["admitted"] = False

    result = confidence_bounded_preference(value, arm="OURS_OS")

    assert result.bounded_candidate_id == "control"
    assert result.confidence_status == "ADMISSION_BOUNDED_HOLD"


def test_os_probe_uses_locally_closed_quotes_before_global_surface_closes():
    value = shadow()
    value["available"] = False
    value["ours_os"]["authorized_candidate_id"] = "control"
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=1,
        minimum_dwell_seconds=0.0,
        action_projection=CONFIDENCE_BOUNDED_BYTE_PROBE,
    )

    decision = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=value,
        arm="OURS_OS",
    )

    assert decision.action_candidate_id == "childward_q8"
    assert decision.confidence_status == "UNCERTAIN_MINIMUM_BYTE_PROBE"


def test_uncertain_probe_holds_when_resize_upper_exceeds_its_benefit():
    value = shadow()
    value["ours_os"]["authorized_candidate_id"] = "control"
    value["transition_upper_seconds"] = 3.0
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=1,
        minimum_dwell_seconds=0.0,
        action_projection=CONFIDENCE_BOUNDED_BYTE_PROBE,
    )

    decision = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=value,
        arm="OURS_OS",
    )

    assert decision.status == "RECEDING_HOLD"
    assert decision.action_candidate_id is None
    assert decision.uncertain_probe_amortized is False
    assert decision.transition_upper_seconds == 3.0


def test_repeated_uncertain_probe_cannot_expand_before_identification():
    first_shadow = shadow()
    first_shadow["ours_os"]["authorized_candidate_id"] = "control"
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=1,
        minimum_dwell_seconds=0.0,
        action_projection=CONFIDENCE_BOUNDED_BYTE_PROBE,
        bound_repeated_uncertain_probes=True,
    )

    first = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=first_shadow,
        arm="OURS_OS",
    )
    assert first.action_candidate_id == "childward_q8"
    policy.mark_action_committed(
        target_candidate_id="childward_q8",
        target_budget_bytes={"a": 40, "b": 60},
        finished_at_monotonic_ns=2_000_000_000,
    )

    expanded_shadow = shadow(
        current="childward_q8",
        preferred="childward_q16",
        q8=10.0,
        q16=8.0,
    )
    expanded_shadow["ours_os"]["authorized_candidate_id"] = "childward_q8"
    for score in expanded_shadow["ours_os"]["scores"]:
        if score["candidate_id"] == "childward_q16":
            score["movement_bytes"] = 40
    expanded = policy.observe(
        tick=2,
        observed_at_monotonic_ns=3_000_000_000,
        expected_cost_shadow=expanded_shadow,
        arm="OURS_OS",
    )

    assert expanded.action_candidate_id is None
    assert expanded.status == "WAITING_FOR_UNCERTAIN_PROBE_IDENTIFICATION"
    assert expanded.uncertain_probe_trust_region_satisfied is False
    assert expanded.uncertain_probe_movement_ceiling_bytes == 20


def test_receding_default_reopens_trust_region_after_strong_commit():
    first_shadow = shadow()
    first_shadow["ours_os"]["authorized_candidate_id"] = "control"
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=1,
        minimum_dwell_seconds=0.0,
        action_projection=CONFIDENCE_BOUNDED_BYTE_PROBE,
    )

    first = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=first_shadow,
        arm="OURS_OS",
    )
    assert first.action_candidate_id == "childward_q8"
    policy.mark_action_committed(
        target_candidate_id="childward_q8",
        target_budget_bytes={"a": 40, "b": 60},
        finished_at_monotonic_ns=2_000_000_000,
    )

    expanded_shadow = shadow(
        current="childward_q8",
        preferred="childward_q16",
        q8=10.0,
        q16=8.0,
    )
    expanded_shadow["ours_os"]["authorized_candidate_id"] = "childward_q8"
    for score in expanded_shadow["ours_os"]["scores"]:
        if score["candidate_id"] == "childward_q16":
            score["movement_bytes"] = 40
    expanded = policy.observe(
        tick=2,
        observed_at_monotonic_ns=3_000_000_000,
        expected_cost_shadow=expanded_shadow,
        arm="OURS_OS",
    )

    assert expanded.action_candidate_id == "childward_q16"
    assert expanded.status == "RECEDING_SWITCH_AUTHORIZED"
    assert expanded.uncertain_probe_movement_ceiling_bytes is None
    assert expanded.uncertain_probe_trust_region_satisfied is True


def test_robust_semantic_action_still_amortizes_switching_upper_bound():
    value = with_full(
        shadow(preferred="parentward_q8", q8=9.0, q16=12.0),
        preferred="parentward_q8",
        control=10.0,
        q8=9.0,
        q16=12.0,
    )
    for allocation in (value["ours_os"], value["ours_full"]):
        for score in allocation["scores"]:
            if score["candidate_id"] == "parentward_q8":
                score["expected_total_seconds"] = 8.0
            if allocation is value["ours_full"]:
                score["continuation_priority_classification"] = (
                    "ROBUST_DESCENT"
                    if score["candidate_id"] == "childward_q8"
                    else "AMBIGUOUS_MINIMUM_BYTE_PROBE"
                )
    value["transition_upper_seconds"] = 3.0
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=1,
        minimum_dwell_seconds=0.0,
        action_projection=CONFIDENCE_BOUNDED_BYTE_PROBE,
        full_action_rule=OS_SANCTIONED_SEMANTIC_PARETO_DESCENT,
    )

    decision = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=value,
        arm="OURS_FULL",
    )
    assert decision.confidence_status == (
        "ROBUST_SEMANTIC_COUNTERDIRECTION_JOINT_DESCENT"
    )
    assert decision.switching_cost_amortized is False
    assert decision.status == "RECEDING_HOLD"


def test_materialized_pressure_response_uses_bounded_control_credit():
    value = shadow(q8=9.0, q16=8.0)
    value["transition_upper_seconds"] = 3.0
    value["semantic_probe"] = {"status": "SEMANTIC_MATERIALIZED_PRESSURE_PROBE"}
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=1,
        minimum_dwell_seconds=0.0,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
    )

    decision = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=value,
        arm="OURS_OS",
    )
    assert decision.expected_improvement_seconds == 2.0
    assert decision.switching_cost_amortized is True
    assert decision.action_candidate_id == "childward_q16"


def test_confidence_bounded_projection_takes_global_target_when_authorized():
    result = confidence_bounded_preference(shadow(), arm="OURS_OS")
    assert result.bounded_candidate_id == "childward_q16"
    assert result.confidence_status == "CONFIDENT_GLOBAL_TARGET"


def test_confidence_bounded_full_does_not_probe_without_positive_pl_support():
    value = with_full(shadow())
    value["ours_os"]["authorized_candidate_id"] = "childward_q16"
    value["ours_full"]["authorized_candidate_id"] = "control"
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=1,
        minimum_dwell_seconds=0.0,
        action_projection=CONFIDENCE_BOUNDED_BYTE_PROBE,
        full_action_rule=OS_SANCTIONED_SEMANTIC_PARETO_DESCENT,
    )
    decision = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=value,
        arm="OURS_FULL",
    )
    assert decision.action_candidate_id is None
    assert decision.confidence_status == "UNCERTAIN_MINIMUM_BYTE_PROBE"
    assert decision.uncertain_full_semantic_support is False


def test_receding_policy_can_use_direct_mpc_projection():
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=1,
        minimum_dwell_seconds=0.0,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
    )
    decision = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=shadow(),
        arm="OURS_OS",
    )
    assert decision.action_candidate_id == "childward_q16"
    assert decision.action_projection == DIRECT_FEASIBLE_GLOBAL_TARGET


def test_service_feasibility_recovery_bypasses_cost_dwell_and_pl_veto():
    value = with_full(shadow())
    for arm in ("ours_os", "ours_full"):
        value[arm]["status"] = "SERVICE_FEASIBILITY_RECOVERY_REQUIRED"
        value[arm]["preferred_candidate_id"] = "childward_q8"
        value[arm]["authorized_candidate_id"] = "childward_q8"
        for score in value[arm]["scores"]:
            if score["candidate_id"] == "control":
                score["admitted"] = False
                score["expected_total_seconds"] = None
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=9,
        minimum_dwell_seconds=600.0,
        action_projection=CONFIDENCE_BOUNDED_BYTE_PROBE,
        full_action_rule=OS_SANCTIONED_SEMANTIC_PARETO_DESCENT,
    )

    decision = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=value,
        arm="OURS_FULL",
    )

    assert decision.action_candidate_id == "childward_q8"
    assert decision.service_feasibility_recovery is True
    assert decision.expected_improvement_seconds == 0.0


def test_serialized_service_recovery_accepts_partially_feasible_target():
    value = with_full(shadow())
    for arm in ("ours_os", "ours_full"):
        value[arm]["status"] = "SERVICE_FEASIBILITY_RECOVERY_REQUIRED"
        value[arm]["preferred_candidate_id"] = "childward_q8"
        value[arm]["authorized_candidate_id"] = "childward_q8"
        value[arm]["serialized_service_recovery"] = True
        for score in value[arm]["scores"]:
            if score["candidate_id"] == "control":
                score["admitted"] = False
                score["expected_total_seconds"] = None
            if score["candidate_id"] == "childward_q8":
                score["admitted"] = False
                score["recovery_admitted"] = True

    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=9,
        minimum_dwell_seconds=600.0,
        action_projection=CONFIDENCE_BOUNDED_BYTE_PROBE,
        full_action_rule=OS_SANCTIONED_SEMANTIC_PARETO_DESCENT,
    )
    decision = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=value,
        arm="OURS_FULL",
    )

    assert decision.action_candidate_id == "childward_q8"
    assert decision.service_feasibility_recovery is True



def test_semantic_guard_vetoes_os_action_that_worsens_full_objective():
    value = with_full(
        shadow(preferred="childward_q8"),
        control=10.0,
        q8=11.0,
        q16=8.0,
    )
    result = os_sanctioned_semantic_guard_preference(
        value,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
    )
    assert result.global_preferred_candidate_id == "childward_q8"
    assert result.bounded_candidate_id == "control"
    assert result.semantic_veto is True


def test_semantic_guard_allows_jointly_improving_os_action():
    value = with_full(
        shadow(preferred="childward_q8"),
        control=10.0,
        q8=8.5,
        q16=8.0,
    )
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=1,
        minimum_dwell_seconds=0.0,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
        full_action_rule=OS_SANCTIONED_SEMANTIC_GUARD,
    )
    decision = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=value,
        arm="OURS_FULL",
    )
    assert decision.action_candidate_id == "childward_q8"
    assert decision.semantic_veto is False


def test_semantic_guard_does_not_initiate_action_when_os_holds():
    value = with_full(
        shadow(preferred="control"),
        preferred="childward_q16",
        control=10.0,
        q8=9.0,
        q16=8.0,
    )
    result = os_sanctioned_semantic_guard_preference(
        value,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
    )
    assert result.bounded_candidate_id == "control"
    assert result.semantic_veto is False


def test_semantic_pareto_descent_selects_jointly_improving_compromise():
    value = with_full(
        shadow(preferred="childward_q16", q8=9.0, q16=8.0),
        preferred="childward_q8",
        control=10.0,
        q8=8.5,
        q16=12.0,
    )
    result = os_sanctioned_semantic_pareto_preference(
        value,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
    )
    assert result.global_preferred_candidate_id == "childward_q16"
    assert result.bounded_candidate_id == "childward_q8"
    assert result.expected_improvement_seconds == 1.0
    assert result.semantic_veto is False


def test_robust_semantic_pareto_descent_can_refine_opposite_os_direction():
    value = with_full(
        shadow(preferred="parentward_q8", q8=9.0, q16=12.0),
        preferred="parentward_q8",
        control=10.0,
        q8=9.0,
        q16=12.0,
    )
    for allocation in (value["ours_os"], value["ours_full"]):
        for score in allocation["scores"]:
            if score["candidate_id"] == "parentward_q8":
                score["expected_total_seconds"] = 8.0
            if allocation is value["ours_full"]:
                score["continuation_priority_classification"] = (
                    "ROBUST_DESCENT"
                    if score["candidate_id"] == "childward_q8"
                    else "AMBIGUOUS_MINIMUM_BYTE_PROBE"
                )

    result = os_sanctioned_semantic_pareto_preference(
        value,
        action_projection=CONFIDENCE_BOUNDED_BYTE_PROBE,
    )

    assert result.global_preferred_candidate_id == "parentward_q8"
    assert result.bounded_candidate_id == "childward_q8"
    assert result.confidence_status == (
        "ROBUST_SEMANTIC_COUNTERDIRECTION_JOINT_DESCENT"
    )


def test_explicit_robust_bounded_probe_skips_tiny_byte_fallback():
    value = with_full(
        shadow(preferred="childward_q16", q8=8.0, q16=9.0),
        preferred="childward_q16",
        control=10.0,
        q8=9.0,
        q16=8.0,
    )
    value["ours_os"]["preferred_candidate_id"] = "childward_q8"
    value["ours_os"]["authorized_candidate_id"] = "childward_q8"
    full = value["ours_full"]
    full["status"] = "SEMANTIC_ROBUST_BOUNDED_PROBE"
    full["authorized_candidate_id"] = "childward_q16"
    for score in full["scores"]:
        if score["candidate_id"] == "childward_q16":
            score["continuation_priority_classification"] = "ROBUST_DESCENT"
    result = os_sanctioned_semantic_pareto_preference(
        value,
        action_projection=CONFIDENCE_BOUNDED_BYTE_PROBE,
    )
    assert result.bounded_candidate_id == "childward_q16"


def test_stable_robust_direction_can_bind_one_ephemeral_joint_candidate_cut():
    def cut(child_cost):
        value = with_full(
            shadow(preferred="parentward_q8", q8=child_cost, q16=12.0),
            preferred="parentward_q8",
            control=10.0,
            q8=child_cost,
            q16=12.0,
        )
        for allocation in (value["ours_os"], value["ours_full"]):
            for score in allocation["scores"]:
                if score["candidate_id"] == "parentward_q8":
                    score["expected_total_seconds"] = 8.0
                if allocation is value["ours_full"]:
                    score["continuation_priority_classification"] = (
                        "ROBUST_DESCENT"
                        if score["candidate_id"] == "childward_q8"
                        else "AMBIGUOUS_MINIMUM_BYTE_PROBE"
                    )
        return value

    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=2,
        minimum_dwell_seconds=0.0,
        action_projection=CONFIDENCE_BOUNDED_BYTE_PROBE,
        full_action_rule=OS_SANCTIONED_SEMANTIC_PARETO_DESCENT,
    )
    first = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=cut(11.0),
        arm="OURS_FULL",
    )
    second = policy.observe(
        tick=2,
        observed_at_monotonic_ns=2_000_000_000,
        expected_cost_shadow=cut(9.0),
        arm="OURS_FULL",
    )

    assert first.semantic_direction_stable_cut_count == 1
    assert second.stable_cut_count == 1
    assert second.semantic_direction_stable_cut_count == 2
    assert second.semantic_direction_certificate_used is True
    assert second.action_candidate_id == "childward_q8"


def test_semantic_pareto_descent_vetoes_without_joint_descent():
    value = with_full(
        shadow(preferred="childward_q16", q8=9.0, q16=8.0),
        preferred="control",
        control=10.0,
        q8=11.0,
        q16=12.0,
    )
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=1,
        minimum_dwell_seconds=0.0,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
        full_action_rule=OS_SANCTIONED_SEMANTIC_PARETO_DESCENT,
    )
    decision = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=value,
        arm="OURS_FULL",
    )
    assert decision.action_candidate_id is None
    assert decision.semantic_veto is True


def test_semantic_pareto_descent_reduces_to_os_without_semantic_regret():
    value = with_full(shadow())
    result = os_sanctioned_semantic_pareto_preference(
        value,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
    )
    assert result.bounded_candidate_id == "childward_q16"
    assert result.semantic_veto is False


def test_may_call_option_vetoes_os_move_that_reduces_worst_readiness():
    value = with_full(
        shadow(preferred="parentward_q8"),
        preferred="parentward_q8",
        control=10.0,
    )
    # The OS cost favors parentward_q8 (11 in the generic fixture would not),
    # so make that candidate physically improving while the unresolved
    # STAY/CALL set makes control the robust byte midpoint.
    for allocation in (value["ours_os"], value["ours_full"]):
        for score in allocation["scores"]:
            if score["candidate_id"] == "parentward_q8":
                score["expected_total_seconds"] = 8.0
    value["semantic_option_surface"] = {
        "scores": [
            {"candidate_id": "control", "semantic_option_min_readiness": 0.5},
            {
                "candidate_id": "childward_q8",
                "semantic_option_min_readiness": 0.25,
            },
            {
                "candidate_id": "childward_q16",
                "semantic_option_min_readiness": 0.0,
            },
            {
                "candidate_id": "parentward_q8",
                "semantic_option_min_readiness": 0.25,
            },
        ]
    }
    result = os_sanctioned_semantic_pareto_preference(
        value,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
    )
    assert result.bounded_candidate_id == "control"
    assert result.semantic_veto is True


def test_may_call_option_allows_os_move_when_readiness_improves():
    value = with_full(shadow(preferred="childward_q8"))
    value["semantic_option_surface"] = {
        "scores": [
            {"candidate_id": "control", "semantic_option_min_readiness": 0.5},
            {
                "candidate_id": "childward_q8",
                "semantic_option_min_readiness": 0.625,
            },
            {
                "candidate_id": "childward_q16",
                "semantic_option_min_readiness": 0.5625,
            },
            {
                "candidate_id": "parentward_q8",
                "semantic_option_min_readiness": 0.375,
            },
        ]
    }
    result = os_sanctioned_semantic_pareto_preference(
        value,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
    )
    assert result.bounded_candidate_id == "childward_q8"
    assert result.expected_improvement_seconds == 1.0
    assert result.semantic_veto is False


def test_semantic_viability_selects_nonstarving_os_compromise():
    value = with_full(
        shadow(preferred="parentward_q8"),
        preferred="parentward_q8",
        control=10.0,
    )
    for allocation in (value["ours_os"], value["ours_full"]):
        for score in allocation["scores"]:
            if score["candidate_id"] == "parentward_q8":
                score["expected_total_seconds"] = 8.0
    value["semantic_option_surface"] = {
        "scores": [
            {"candidate_id": "control", "semantic_option_min_readiness": 0.5},
            {"candidate_id": "childward_q8", "semantic_option_min_readiness": 0.25},
            {"candidate_id": "childward_q16", "semantic_option_min_readiness": 0.0},
            {"candidate_id": "parentward_q8", "semantic_option_min_readiness": 0.25},
        ]
    }
    result = os_sanctioned_semantic_viability_preference(
        value,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
    )
    assert result.bounded_candidate_id == "parentward_q8"
    assert result.semantic_veto is False


def test_semantic_viability_vetoes_zero_option_boundary():
    value = with_full(shadow())
    value["semantic_option_surface"] = {
        "scores": [
            {"candidate_id": "control", "semantic_option_min_readiness": 0.5},
            {"candidate_id": "childward_q8", "semantic_option_min_readiness": 0.25},
            {"candidate_id": "childward_q16", "semantic_option_min_readiness": 0.0},
            {"candidate_id": "parentward_q8", "semantic_option_min_readiness": 0.25},
        ]
    }
    # q8 is physically improving and viable, so it is the bounded compromise
    # even though the OS global minimizer q16 is on the semantic boundary.
    result = os_sanctioned_semantic_viability_preference(
        value,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
    )
    assert result.bounded_candidate_id == "childward_q8"


def test_receding_policy_accepts_semantic_viability_rule():
    value = with_full(shadow())
    value["semantic_option_surface"] = {
        "scores": [
            {"candidate_id": "control", "semantic_option_min_readiness": 0.5},
            {"candidate_id": "childward_q8", "semantic_option_min_readiness": 0.25},
            {"candidate_id": "childward_q16", "semantic_option_min_readiness": 0.0},
            {"candidate_id": "parentward_q8", "semantic_option_min_readiness": 0.25},
        ]
    }
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=1,
        minimum_dwell_seconds=0.0,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
        full_action_rule=OS_SANCTIONED_SEMANTIC_VIABILITY_DESCENT,
    )
    decision = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=value,
        arm="OURS_FULL",
    )
    assert decision.action_candidate_id == "childward_q8"


def test_unmaterialized_may_call_preserves_elasticity_without_preloading():
    value = with_full(shadow())
    value["semantic_option_surface"] = {
        "viability_active": True,
        "materialized_target_mass": 0.0,
        "unmaterialized_target_preloaded": False,
        "scores": [
            {"candidate_id": "control", "semantic_option_min_readiness": 0.5},
            {"candidate_id": "childward_q8", "semantic_option_min_readiness": 0.25},
            {"candidate_id": "childward_q16", "semantic_option_min_readiness": 0.0},
            {"candidate_id": "parentward_q8", "semantic_option_min_readiness": 0.25},
        ],
    }
    result = os_sanctioned_semantic_viability_preference(
        value,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
    )
    assert result.bounded_candidate_id == "childward_q8"


def test_materialized_may_call_rejects_readiness_regression():
    value = with_full(shadow(current="childward_q8", preferred="childward_q16"))
    value["semantic_option_surface"] = {
        "viability_active": True,
        "materialized_target_mass": 10.0,
        "scores": [
            {"candidate_id": "childward_q8", "semantic_option_min_readiness": 0.46},
            {"candidate_id": "childward_q16", "semantic_option_min_readiness": 0.42},
        ],
    }
    result = os_sanctioned_semantic_viability_preference(
        value,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
    )
    assert result.bounded_candidate_id == "childward_q8"
    assert result.semantic_veto is True


def test_elasticity_rule_allows_positive_materialized_option_regression():
    value = with_full(shadow(current="childward_q8", preferred="childward_q16"))
    value["semantic_option_surface"] = {
        "viability_active": True,
        "materialized_target_mass": 10.0,
        "scores": [
            {"candidate_id": "childward_q8", "semantic_option_min_readiness": 0.46},
            {"candidate_id": "childward_q16", "semantic_option_min_readiness": 0.42},
        ],
    }
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=1,
        minimum_dwell_seconds=0.0,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
        full_action_rule=OS_SANCTIONED_SEMANTIC_ELASTICITY_DESCENT,
    )
    decision = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=value,
        arm="OURS_FULL",
    )
    assert decision.action_candidate_id == "childward_q16"


def test_receding_policy_requires_persistence_and_transition_gain():
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=2,
        minimum_dwell_seconds=0.0,
        transition_mean_seconds=0.5,
    )
    first = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=shadow(q8=9.0),
        arm="OURS_OS",
    )
    second = policy.observe(
        tick=2,
        observed_at_monotonic_ns=2_000_000_000,
        expected_cost_shadow=shadow(q8=9.0),
        arm="OURS_OS",
    )
    assert first.status == "WAITING_FOR_TEMPORAL_PERSISTENCE"
    assert second.action_candidate_id == "childward_q8"

    weak = RecedingExpectedCostPolicy(transition_mean_seconds=1.5)
    assert (
        weak.observe(
            tick=1,
            observed_at_monotonic_ns=1_000_000_000,
            expected_cost_shadow=shadow(q8=9.0),
            arm="OURS_OS",
        ).status
        == "RECEDING_HOLD"
    )


def test_joint_confidence_authorization_does_not_wait_for_duplicate_cut():
    value = with_full(shadow())
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=2,
        minimum_dwell_seconds=0.0,
        action_projection=CONFIDENCE_BOUNDED_BYTE_PROBE,
        full_action_rule=OS_SANCTIONED_SEMANTIC_PARETO_DESCENT,
    )

    decision = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=value,
        arm="OURS_FULL",
    )

    assert decision.confidence_status == "CONFIDENT_JOINT_GLOBAL_TARGET"
    assert decision.stable_cut_count == 1
    assert decision.required_stable_cuts == 2
    assert decision.action_candidate_id == "childward_q16"


def test_persistence_tracks_direction_across_changing_lattice_endpoint():
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=2,
        minimum_dwell_seconds=0.0,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
    )
    first = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=shadow(
            preferred="childward_q8", q8=8.0, q16=9.0
        ),
        arm="OURS_OS",
    )
    second = policy.observe(
        tick=2,
        observed_at_monotonic_ns=2_000_000_000,
        expected_cost_shadow=shadow(
            preferred="childward_q16", q8=9.0, q16=8.0
        ),
        arm="OURS_OS",
    )

    assert first.status == "WAITING_FOR_TEMPORAL_PERSISTENCE"
    assert first.stable_cut_count == 1
    assert second.stable_cut_count == 2
    assert second.action_candidate_id == "childward_q16"


def test_waits_for_new_incumbent_and_identification_dwell():
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=1,
        minimum_dwell_seconds=10.0,
    )
    decision = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=shadow(),
        arm="OURS_OS",
    )
    policy.mark_action_committed(
        target_candidate_id=decision.action_candidate_id,
        finished_at_monotonic_ns=2_000_000_000,
    )
    stale = policy.observe(
        tick=2,
        observed_at_monotonic_ns=3_000_000_000,
        expected_cost_shadow=shadow(current="control"),
        arm="OURS_OS",
    )
    assert stale.status == "WAITING_FOR_COMMITTED_INCUMBENT"

    # The fixture's quote geometry is source-relative to control, but the
    # public incumbent identity alone is sufficient to test the dwell gate.
    current = shadow(current="childward_q8", preferred="childward_q16", q8=9.0)
    waiting = policy.observe(
        tick=3,
        observed_at_monotonic_ns=5_000_000_000,
        expected_cost_shadow=current,
        arm="OURS_OS",
    )
    assert waiting.status == "WAITING_FOR_IDENTIFICATION_DWELL"


def test_committed_budget_vector_accepts_adaptive_candidate_alias():
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=1,
        minimum_dwell_seconds=0.0,
        action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
    )
    first = policy.observe(
        tick=1,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=shadow(),
        arm="OURS_OS",
    )
    policy.mark_action_committed(
        target_candidate_id="runtime-incumbent-deadbeef",
        target_budget_bytes={"a": 30, "b": 70},
        finished_at_monotonic_ns=2_000_000_000,
    )

    # The adaptive compiler recognizes the same bytes as its local q16 row.
    # Candidate provenance changed, but physical control state did not.
    aliased = shadow(
        current="childward_q16",
        preferred="childward_q8",
        q8=8.0,
        q16=10.0,
    )
    observed = policy.observe(
        tick=2,
        observed_at_monotonic_ns=3_000_000_000,
        expected_cost_shadow=aliased,
        arm="OURS_OS",
    )

    assert first.action_candidate_id == "childward_q16"
    assert observed.status != "WAITING_FOR_COMMITTED_INCUMBENT"


def test_persistence_uses_elapsed_time_not_literal_tick_adjacency():
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=2,
        minimum_dwell_seconds=0.0,
        maximum_evidence_gap_seconds=5.0,
    )
    first = policy.observe(
        tick=25,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=shadow(),
        arm="OURS_OS",
    )
    # Tick 26 may have been rejected by the seqlock.  Its absence is not
    # counter-evidence when the next eligible quote is still temporally fresh.
    second = policy.observe(
        tick=27,
        observed_at_monotonic_ns=5_000_000_000,
        expected_cost_shadow=shadow(),
        arm="OURS_OS",
    )
    assert first.stable_cut_count == 1
    assert second.stable_cut_count == 2
    assert second.evidence_gap_seconds == 4.0
    assert second.action_candidate_id == "childward_q8"


def test_persistence_expires_after_bounded_evidence_gap():
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=2,
        minimum_dwell_seconds=0.0,
        maximum_evidence_gap_seconds=5.0,
    )
    policy.observe(
        tick=25,
        observed_at_monotonic_ns=1_000_000_000,
        expected_cost_shadow=shadow(),
        arm="OURS_OS",
    )
    expired = policy.observe(
        tick=29,
        observed_at_monotonic_ns=7_000_000_000,
        expected_cost_shadow=shadow(),
        arm="OURS_OS",
    )
    assert expired.stable_cut_count == 1
    assert expired.evidence_gap_seconds == 6.0
    assert expired.status == "WAITING_FOR_TEMPORAL_PERSISTENCE"


def test_adjacent_preference_rejects_floating_point_only_improvement():
    value = shadow(preferred="childward_q16", q8=10.0, q16=10.0 - 7e-15)
    with pytest.raises(
        ExpectedCostRecedingPolicyError,
        match="no improving same-direction candidate",
    ):
        adjacent_preference(value, arm="OURS_OS")
