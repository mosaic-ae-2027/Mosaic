import json
from dataclasses import replace

import orchestration.online_budget_controller as controller
from orchestration.online_budget_controller import (
    _authorize_semantic_byte_move,
    _byte_direction,
    _binding_progress_retry_audit,
    _compile_revalidated_binding,
    _closed_joint_candidate_improvement_seconds,
    _arm_candidate_improvement_seconds,
    _cost_surface_is_uncertain_at_incumbent,
    _established_episode_floor_batching,
    _established_episode_pressure_continuation,
    _authorize_materialized_pressure_decision,
    _gate_pl_only_action_on_materialized_backlog,
    _incumbent_public_budget_vector,
    _incumbent_publicly_service_safe,
    _is_safe_pre_actuation_rejection,
    _maximal_reclaimable_projection,
    _preserve_materialized_probe_episode_across_hold,
    _public_component_resize_timings,
    _public_minimum_service_budgets,
    _public_serving_progress_snapshot,
    _project_semantic_episode_movement,
    _service_breakpoint_search_feedback,
    _timing_summary,
    _workload_terminal,
)
from gmm.online.policy import (
    RecedingExpectedCostDecision,
)
from orchestration.semantic.pressure_probe import (
    MaterializedPressureProbe,
    MaterializedPressureProbeGate,
    public_backlog_signal,
)


def test_byte_direction_is_component_neutral_and_uses_bytes():
    assert _byte_direction(
        {"child": 40, "parent": 60}, {"child": 45, "parent": 55}
    ) == (("child", 1), ("parent", -1))


def test_component_resize_timing_projection_is_public_and_component_opaque():
    rows = _public_component_resize_timings(
        {
            "component_terminal": {
                "component_terminals": [
                    {
                        "phase": "DONOR",
                        "component_id": "engine-a",
                        "source_budget_bytes": 100,
                        "target_budget_bytes": 70,
                        "started_at_monotonic_ns": 10,
                        "finished_at_monotonic_ns": 40,
                        "terminal": {"terminal_status": "CONVERGED"},
                        "transition_feedback_status": "OBSERVED",
                        "command": {"private": "must-not-escape"},
                    }
                ]
            }
        }
    )

    assert rows == [
        {
            "schema_version": "gmm.component-budget-transition-timing.v1",
            "component_instance_id": "engine-a",
            "direction": "SHRINK",
            "phase": "DONOR",
            "source_budget_bytes": 100,
            "target_budget_bytes": 70,
            "movement_bytes": 30,
            "started_at_monotonic_ns": 10,
            "finished_at_monotonic_ns": 40,
            "wall_ns": 30,
            "wall_ms": 0.00003,
            "terminal_status": "CONVERGED",
            "transition_feedback_status": "OBSERVED",
            "component_native_state_exposed": False,
        }
    ]
    assert _timing_summary(rows) == {
        "sample_count": 1,
        "total_wall_ns": 30,
        "mean_wall_ns": 30.0,
        "mean_wall_ms": 0.00003,
        "max_wall_ns": 30,
        "max_wall_ms": 0.00003,
    }


def test_public_service_floor_is_merged_without_component_identity_rules():
    floors = _public_minimum_service_budgets(
        {
            "component_quotes": {
                "OURS_FULL": {
                    "c1": {
                        "a": {"minimum_service_budget_bytes": 40},
                        "b": {"minimum_service_budget_bytes": 10},
                    },
                    "c2": {
                        "a": {"minimum_service_budget_bytes": 60},
                        "b": {"minimum_service_budget_bytes": 5},
                    },
                }
            }
        },
        arm="OURS_FULL",
        baseline={"a": 20, "b": 20},
    )
    assert floors == {"a": 60, "b": 20}


def test_binding_retry_uses_only_public_donor_progress():
    prior = _public_serving_progress_snapshot(
        {
            "parent": {"completion_count": 10, "in_flight_count": 7},
            "child": {"completion_count": 20, "in_flight_count": 9},
        },
        ["parent"],
    )
    audit = _binding_progress_retry_audit(
        cached_failure={"donor_serving_progress": prior},
        serving_info={
            "parent": {"completion_count": 18, "in_flight_count": 5},
            "child": {"completion_count": 999, "in_flight_count": 0},
        },
        donor_component_ids=("parent",),
        age_seconds=30.0,
        minimum_progress_age_seconds=30.0,
        minimum_donor_completions=8,
    )

    assert audit["rearm"] is True
    assert audit["progress_rearm"] is True
    assert audit["donor_completion_delta"] == 8
    assert audit["component_native_state_used"] is False


def test_binding_retry_is_rate_limited_and_donor_drain_rearms_immediately():
    cached = {
        "donor_serving_progress": {
            "parent": {"completion_count": 10, "in_flight_count": 7}
        }
    }
    too_early = _binding_progress_retry_audit(
        cached_failure=cached,
        serving_info={
            "parent": {"completion_count": 100, "in_flight_count": 2}
        },
        donor_component_ids=("parent",),
        age_seconds=29.9,
        minimum_progress_age_seconds=30.0,
        minimum_donor_completions=8,
    )
    assert too_early["rearm"] is False

    drained = _binding_progress_retry_audit(
        cached_failure=cached,
        serving_info={
            "parent": {"completion_count": 10, "in_flight_count": 0}
        },
        donor_component_ids=("parent",),
        age_seconds=0.1,
        minimum_progress_age_seconds=30.0,
        minimum_donor_completions=8,
    )
    assert drained["rearm"] is True
    assert drained["donors_drained"] is True


def test_infeasible_large_target_is_downshifted_to_maximal_exact_envelope():
    target, audit = _maximal_reclaimable_projection(
        desired_target_id="childward_q2",
        current_budgets={"child": 100, "parent": 100},
        desired_budgets={"child": 120, "parent": 80},
        allocation_unit_bytes={"child": 10, "parent": 10},
        pool_budget_bytes=200,
        stamps={
            "parent": {
                "candidate_shrink_previews": [
                    {
                        "target_budget_bytes": 80,
                        "target_num_pages": 8,
                        "status": "INSUFFICIENT_EVICTABLE_ONLY",
                        "public_phys": {
                            "current_inuse_pages": 10,
                            "requested_reclaim_pages": 2,
                            "feasible_reclaim_pages": 1,
                            "complete_scan": True,
                        },
                    }
                ]
            }
        },
    )

    assert target is not None
    assert target["budgets"] == {"child": 110, "parent": 90}
    assert target["progress_fraction"] == 0.5
    assert audit["status"] == "MAXIMAL_RECLAIMABLE_TARGET_PROPOSED"
    assert audit["component_native_state_exposed"] is False


def test_batched_pressure_response_only_intercepts_uncertainty_blocked_cut():
    expected = {
        "ours_os": {
            "current_candidate_id": "control",
            "preferred_candidate_id": "parentward_q32",
            "authorized_candidate_id": "control",
            "status": "EXPECTED_COST_HOLD_UNCERTAIN",
        }
    }
    assert _cost_surface_is_uncertain_at_incumbent(expected) is True

    expected["ours_os"]["authorized_candidate_id"] = "parentward_q32"
    assert _cost_surface_is_uncertain_at_incumbent(expected) is False

    expected["ours_os"]["preferred_candidate_id"] = "control"
    expected["ours_os"]["authorized_candidate_id"] = "control"
    assert _cost_surface_is_uncertain_at_incumbent(expected) is False


def test_semantic_recovery_uses_closed_joint_seconds_not_epsilon_credit():
    expected = {
        arm: {
            "current_candidate_id": "control",
            "scores": [
                {
                    "candidate_id": "control",
                    "expected_total_seconds": current,
                    "admitted": True,
                },
                {
                    "candidate_id": "parentward",
                    "expected_total_seconds": target,
                    "admitted": True,
                },
            ],
        }
        for arm, current, target in (
            ("ours_os", 10.0, 4.0),
            ("ours_full", 12.0, 7.0),
        )
    }
    # The conservative joint gain is the weaker of the two closed objectives.
    assert _closed_joint_candidate_improvement_seconds(
        expected, candidate_id="parentward"
    ) == 5.0

    expected["ours_full"]["scores"][1]["expected_total_seconds"] = 13.0
    assert _closed_joint_candidate_improvement_seconds(
        expected, candidate_id="parentward"
    ) == 0.0


def test_projected_action_uses_selected_arm_public_point_gain():
    expected = {
        "ours_os": {
            "current_candidate_id": "control",
            "scores": [
                {
                    "candidate_id": "control",
                    "expected_total_seconds": 10.0,
                    "admitted": True,
                },
                {
                    "candidate_id": "parentward",
                    "expected_total_seconds": 9.5,
                    "admitted": True,
                },
            ],
        },
        "ours_full": {
            "current_candidate_id": "control",
            "scores": [
                {
                    "candidate_id": "control",
                    "expected_total_seconds": 20.0,
                    "admitted": True,
                },
                {
                    "candidate_id": "parentward",
                    "expected_total_seconds": 12.0,
                    "admitted": True,
                },
            ],
        },
    }
    assert _arm_candidate_improvement_seconds(
        expected, arm="OURS_OS", candidate_id="parentward"
    ) == 0.5
    assert _arm_candidate_improvement_seconds(
        expected, arm="OURS_FULL", candidate_id="parentward"
    ) == 8.0


def _held_pressure_decision():
    return RecedingExpectedCostDecision(
        tick=844,
        incumbent_candidate_id="parentward_q8",
        global_preferred_candidate_id="parentward_q2",
        bounded_candidate_id="parentward_q8",
        expected_improvement_seconds=0.0,
        transition_mean_seconds=0.05,
        transition_upper_seconds=3.0,
        uncertain_probe_amortized=True,
        uncertain_probe_trust_region_satisfied=True,
        uncertain_probe_movement_ceiling_bytes=None,
        stable_cut_count=0,
        required_stable_cuts=2,
        evidence_gap_seconds=3.0,
        maximum_evidence_gap_seconds=10.0,
        dwell_elapsed_seconds=20.0,
        action_projection="CONFIDENCE_BOUNDED_BYTE_PROBE",
        full_action_rule="OS_SANCTIONED_SEMANTIC_PARETO_DESCENT",
        semantic_veto=True,
        confidence_status="CONFIDENT_GLOBAL_TARGET",
        semantic_direction=None,
        semantic_direction_stable_cut_count=0,
        semantic_direction_certificate_used=False,
        service_feasibility_recovery=False,
        status="RECEDING_HOLD",
        switching_cost_amortized=True,
    )


def _parentward_pressure_probe():
    return MaterializedPressureProbe(
        current_candidate_id="parentward_q8",
        target_candidate_id="parentward_q2",
        movement_bytes=603_979_776,
        alignment=4_831_838_208.0,
        pressure={"child": 2.0, "parent": 18.0},
        direction_vector=(("child", -1), ("parent", 1)),
        status="SEMANTIC_MATERIALIZED_PRESSURE_PROBE",
        public_queue_load={"child": 4.0, "parent": 31.0},
        queue_direction_guard=True,
    )


def _retained_parentward_admission():
    return {
        "preferred_candidate_id_after_admission": "parentward_q2",
        "candidate_projections": [
            {"candidate_id": "parentward_q2", "admitted": True}
        ],
    }


def test_persistent_materialized_pressure_survives_ordinary_pareto_hold():
    decision, audit = _authorize_materialized_pressure_decision(
        _held_pressure_decision(),
        probe=_parentward_pressure_probe(),
        stable_probe_cuts=2,
        required_stable_cuts=2,
        minimum_dwell_seconds=6.0,
        backpressure_admission=_retained_parentward_admission(),
    )

    assert audit["authorized"] is True
    assert audit["credit_is_measured_os_improvement"] is False
    assert decision.action_candidate_id == "parentward_q2"
    assert decision.stable_cut_count == 2
    assert decision.semantic_veto is False
    assert decision.confidence_status == (
        "SEMANTIC_MATERIALIZED_PRESSURE_RESPONSE"
    )


def test_materialized_pressure_override_requires_persistence_and_pl_admission():
    decision, audit = _authorize_materialized_pressure_decision(
        _held_pressure_decision(),
        probe=_parentward_pressure_probe(),
        stable_probe_cuts=1,
        required_stable_cuts=2,
        minimum_dwell_seconds=6.0,
        backpressure_admission=_retained_parentward_admission(),
    )
    assert audit["authorized"] is False
    assert decision.action_candidate_id is None

    rejected = _retained_parentward_admission()
    rejected["candidate_projections"][0]["admitted"] = False
    decision, audit = _authorize_materialized_pressure_decision(
        _held_pressure_decision(),
        probe=_parentward_pressure_probe(),
        stable_probe_cuts=2,
        required_stable_cuts=2,
        minimum_dwell_seconds=6.0,
        backpressure_admission=rejected,
    )
    assert audit["authorized"] is False
    assert decision.action_candidate_id is None


def test_committed_pl_episode_survives_only_a_silent_aligned_queue_cut():
    direction = (("child", -1), ("parent", 1))
    gate = MaterializedPressureProbeGate(
        required_stable_cuts=1,
        max_movement_bytes_per_direction=100,
    )
    gate.observe(tick=1, direction=direction)
    gate.mark_action(direction=direction, movement_bytes=100)
    backlog = public_backlog_signal(
        {
            "child": {"pending_count": 0},
            "parent": {"pending_count": 12},
        },
        component_ids=("child", "parent"),
        minimum_pending_imbalance=4,
    )
    silent = MaterializedPressureProbe(
        current_candidate_id="control",
        target_candidate_id="parentward",
        movement_bytes=20,
        alignment=1e-12,
        semantic_alignment=0.0,
        pressure={"child": 0.0, "parent": 0.0},
        direction_vector=direction,
        status="SEMANTIC_MATERIALIZED_PRESSURE_PROBE",
        public_queue_load={"child": 0.0, "parent": 12.0},
        queue_direction_guard=True,
    )
    assert _established_episode_pressure_continuation(gate, silent, backlog)

    opposed = replace(silent, semantic_alignment=-1.0)
    assert not _established_episode_pressure_continuation(gate, opposed, backlog)

    reverse_backlog = public_backlog_signal(
        {
            "child": {"pending_count": 12},
            "parent": {"pending_count": 0},
        },
        component_ids=("child", "parent"),
        minimum_pending_imbalance=4,
    )
    assert not _established_episode_pressure_continuation(
        gate, silent, reverse_backlog
    )


def test_floor_batching_requires_committed_episode_and_material_queue_imbalance():
    direction = (("child", 1), ("parent", -1))
    gate = MaterializedPressureProbeGate(
        required_stable_cuts=1,
        max_actions_per_direction=64,
        max_movement_bytes_per_direction=1_000,
    )
    gate.observe(tick=1, direction=direction)
    probe = MaterializedPressureProbe(
        current_candidate_id="control",
        target_candidate_id="childward",
        movement_bytes=100,
        alignment=10.0,
        semantic_alignment=10.0,
        pressure={"child": 12.0, "parent": 1.0},
        direction_vector=direction,
        status="SEMANTIC_RESIDENCY_FLOOR_BOUNDED_PROBE",
        public_queue_load={"child": 12.0, "parent": 0.0},
        queue_direction_guard=True,
    )
    idle_donor = public_backlog_signal(
        {
            "child": {"pending_count": 12},
            "parent": {"pending_count": 0},
        },
        component_ids=("child", "parent"),
        minimum_pending_imbalance=4,
    )
    assert not _established_episode_floor_batching(gate, probe, idle_donor)

    gate.mark_action(direction=direction, movement_bytes=100)
    assert _established_episode_floor_batching(gate, probe, idle_donor)

    lower_pressure_donor = public_backlog_signal(
        {
            "child": {"pending_count": 12},
            "parent": {"pending_count": 1},
        },
        component_ids=("child", "parent"),
        minimum_pending_imbalance=4,
    )
    assert _established_episode_floor_batching(
        gate, probe, lower_pressure_donor
    )
    balanced = public_backlog_signal(
        {
            "child": {"pending_count": 12},
            "parent": {"pending_count": 10},
        },
        component_ids=("child", "parent"),
        minimum_pending_imbalance=4,
    )
    assert not _established_episode_floor_batching(gate, probe, balanced)
    assert not _established_episode_floor_batching(
        gate, replace(probe, semantic_alignment=-1.0), idle_donor
    )


def test_normal_hold_does_not_refund_materialized_pressure_movement_credit():
    gate = MaterializedPressureProbeGate(
        required_stable_cuts=1,
        max_actions_per_direction=64,
        max_movement_bytes_per_direction=160,
        rearm_after_idle_cuts=30,
    )
    direction = (("child", -1), ("parent", 1))
    gate.observe(tick=10, direction=direction)
    gate.mark_action(direction=direction, movement_bytes=120)

    _preserve_materialized_probe_episode_across_hold(gate, tick=11)

    assert gate.remaining_movement_bytes == 40
    assert gate.observe(tick=12, direction=direction) >= 1
    assert gate.admits_movement(41) is False
    assert gate.admits_movement(40) is True


def test_pressure_episode_allows_one_primary_and_one_feedback_action():
    gate = MaterializedPressureProbeGate(
        required_stable_cuts=1,
        max_actions_per_direction=2,
        max_movement_bytes_per_direction=1_000,
    )
    direction = (("child", -1), ("parent", 1))
    gate.observe(tick=1, direction=direction)
    assert gate.admits_movement(100) is True
    gate.mark_action(direction=direction, movement_bytes=100)

    gate.observe(tick=2, direction=direction)
    assert gate.admits_movement(100) is True
    gate.mark_action(direction=direction, movement_bytes=100)

    gate.observe(tick=3, direction=direction)
    assert gate.authorized is False
    assert gate.admits_movement(1) is False


def test_pressure_episode_feedback_radius_cannot_expand_past_primary_action():
    gate = MaterializedPressureProbeGate(
        required_stable_cuts=1,
        max_actions_per_direction=2,
        max_movement_bytes_per_direction=1_000,
    )
    direction = (("child", -1), ("parent", 1))
    gate.observe(tick=1, direction=direction)
    gate.mark_action(direction=direction, movement_bytes=100)

    gate.observe(tick=2, direction=direction)
    assert gate.remaining_movement_bytes == 900
    assert gate.next_action_movement_limit_bytes == 100
    assert gate.admits_movement(101) is False
    assert gate.admits_movement(100) is True
    assert gate.to_mapping()["last_action_movement_bytes"] == 100

    assert gate.expand_after_service_breakpoint_miss(
        direction=direction
    ) is True
    assert gate.next_action_movement_limit_bytes == 200
    assert gate.admits_movement(201) is False
    assert gate.admits_movement(200) is True


def test_breakpoint_search_expansion_stops_at_remaining_episode_credit():
    gate = MaterializedPressureProbeGate(
        required_stable_cuts=1,
        max_actions_per_direction=64,
        max_movement_bytes_per_direction=1_000,
    )
    direction = (("child", -1), ("parent", 1))
    gate.observe(tick=1, direction=direction)
    gate.mark_action(direction=direction, movement_bytes=100)

    for expected in (200, 400, 800, 900):
        assert gate.expand_after_service_breakpoint_miss(
            direction=direction
        ) is True
        assert gate.next_action_movement_limit_bytes == expected
    assert gate.expand_after_service_breakpoint_miss(
        direction=direction
    ) is False
    assert gate.to_mapping()["search_radius_expansion_count"] == 4


def test_breakpoint_search_waits_when_physical_reclaim_bound_was_binding():
    gate = MaterializedPressureProbeGate(
        required_stable_cuts=1,
        max_actions_per_direction=64,
        max_movement_bytes_per_direction=1_000,
    )
    direction = (("child", -1), ("parent", 1))
    gate.observe(tick=1, direction=direction)
    gate.mark_action(direction=direction, movement_bytes=100)
    radius = gate.next_action_movement_limit_bytes

    feedback = _service_breakpoint_search_feedback(
        gate=gate,
        current_budget_bytes={"child": 600, "parent": 400},
        target_budget_bytes={"child": 550, "parent": 450},
        projection_limited=True,
    )

    assert feedback["expanded"] is False
    assert feedback["feedback"] == "WAITING_FOR_DONOR_RECLAIM_ENVELOPE"
    assert gate.next_action_movement_limit_bytes == radius


def test_materialized_probe_waiting_debt_resets_only_on_service_progress():
    gate = MaterializedPressureProbeGate(
        required_stable_cuts=1,
        max_actions_per_direction=4,
        max_movement_bytes_per_direction=1_024,
    )
    direction = (("donor", -1), ("receiver", 1))
    gate.observe(tick=1, direction=direction)
    gate.accrue_waiting_debt(
        tick=1,
        receiver_weighted_waiting_mass=2.0,
        control_interval_seconds=10.0,
    )
    gate.observe(tick=2, direction=direction)
    gate.accrue_waiting_debt(
        tick=2,
        receiver_weighted_waiting_mass=5.0,
        control_interval_seconds=10.0,
    )
    assert gate.stable_cuts_since_material_service_progress == 1
    # Charge the smaller endpoint mass, not the newly enlarged queue over the
    # entire episode age.
    assert gate.waiting_debt_root_seconds == 20.0
    assert gate.observed_waiting_seconds == 10.0

    gate.mark_action(direction=direction, movement_bytes=64)
    assert gate.stable_cuts_since_material_service_progress == 1
    gate.observe(tick=3, direction=direction)
    gate.accrue_waiting_debt(
        tick=3,
        receiver_weighted_waiting_mass=4.0,
        control_interval_seconds=10.0,
    )
    assert gate.stable_cuts_since_material_service_progress == 2
    assert gate.waiting_debt_root_seconds == 60.0

    gate.mark_material_service_progress()
    assert gate.stable_cuts_since_material_service_progress == 0
    assert gate.waiting_debt_root_seconds == 0.0
    assert gate.to_mapping()[
        "stable_cuts_since_material_service_progress"
    ] == 0


def test_breakpoint_search_expands_a_complete_actionable_radius():
    gate = MaterializedPressureProbeGate(
        required_stable_cuts=1,
        max_actions_per_direction=64,
        max_movement_bytes_per_direction=1_000,
    )
    direction = (("child", -1), ("parent", 1))
    gate.observe(tick=1, direction=direction)
    gate.mark_action(direction=direction, movement_bytes=100)

    feedback = _service_breakpoint_search_feedback(
        gate=gate,
        current_budget_bytes={"child": 600, "parent": 400},
        target_budget_bytes={"child": 500, "parent": 500},
        projection_limited=False,
    )

    assert feedback["expanded"] is True
    assert feedback["feedback"] == "COMPLETE_RADIUS_MISSED_BREAKPOINT"
    assert gate.next_action_movement_limit_bytes == 200


def test_pressure_episode_reversal_uses_fresh_base_not_old_extension():
    gate = MaterializedPressureProbeGate(
        required_stable_cuts=1,
        max_actions_per_direction=2,
        max_movement_bytes_per_direction=160,
        persistent_pressure_extension_after_cuts=1,
        persistent_pressure_extension_bytes=80,
        max_persistent_pressure_extensions_per_direction=1,
    )
    forward = (("child", -1), ("parent", 1))
    reverse = (("child", 1), ("parent", -1))
    gate.observe(tick=1, direction=forward)
    gate.mark_action(direction=forward, movement_bytes=160)
    gate.observe(tick=2, direction=forward, saturated_pressure=True)

    assert gate.remaining_movement_bytes == 80
    assert gate.next_action_movement_limit_bytes == 80
    assert gate.admits_directional_movement(
        direction=reverse, movement_bytes=161
    ) is False
    assert gate.admits_directional_movement(
        direction=reverse, movement_bytes=160
    ) is True


def test_persistent_pressure_cannot_extend_an_unused_base_tranche():
    gate = MaterializedPressureProbeGate(
        required_stable_cuts=1,
        max_actions_per_direction=64,
        max_movement_bytes_per_direction=160,
        persistent_pressure_extension_after_cuts=2,
        persistent_pressure_extension_bytes=80,
        max_persistent_pressure_extensions_per_direction=1,
    )
    direction = (("child", -1), ("parent", 1))
    gate.observe(tick=1, direction=direction, saturated_pressure=True)
    gate.observe(tick=2, direction=direction, saturated_pressure=True)

    audit = gate.to_mapping()
    assert audit["committed_movement_bytes"] == 0
    assert audit["persistent_pressure_extension_count"] == 0
    assert audit["current_movement_limit_bytes"] == 160


def test_pl_only_recovery_cannot_refund_and_escape_pressure_episode_cap():
    gate = MaterializedPressureProbeGate(
        required_stable_cuts=1,
        max_actions_per_direction=64,
        max_movement_bytes_per_direction=160,
        rearm_after_idle_cuts=30,
    )
    direction = (("child", -1), ("parent", 1))
    gate.observe(tick=1, direction=direction)
    gate.mark_action(direction=direction, movement_bytes=159)
    decision = replace(
        _held_pressure_decision(),
        confidence_status="SEMANTIC_RECOVERY_COST_AMORTIZED",
        status="RECEDING_SWITCH_AUTHORIZED",
    )

    projection = _project_semantic_episode_movement(
        decision,
        gate=gate,
        current_budget_bytes={"child": 100, "parent": 100},
        target_budget_bytes={"child": 98, "parent": 102},
        materialized_pressure_response=False,
    )

    assert projection is not None
    assert projection["movement_bytes"] == 2
    assert projection["admitted"] is False
    assert projection["episode_before_action"]["remaining_movement_bytes"] == 1


def test_pl_only_recovery_direction_reversal_gets_a_fresh_episode_cap():
    gate = MaterializedPressureProbeGate(
        required_stable_cuts=1,
        max_actions_per_direction=64,
        max_movement_bytes_per_direction=160,
    )
    gate.observe(tick=1, direction=(("child", -1), ("parent", 1)))
    gate.mark_action(
        direction=(("child", -1), ("parent", 1)), movement_bytes=159
    )
    decision = replace(
        _held_pressure_decision(),
        confidence_status="SEMANTIC_RECOVERY_COST_AMORTIZED",
        status="RECEDING_SWITCH_AUTHORIZED",
    )

    projection = _project_semantic_episode_movement(
        decision,
        gate=gate,
        current_budget_bytes={"child": 100, "parent": 100},
        target_budget_bytes={"child": 102, "parent": 98},
        materialized_pressure_response=False,
    )

    assert projection is not None
    assert projection["admitted"] is True


def _pl_only_action_decision():
    return replace(
        _held_pressure_decision(),
        incumbent_candidate_id="control",
        global_preferred_candidate_id="childward",
        bounded_candidate_id="childward",
        confidence_status="SEMANTIC_OPTION_LEXICOGRAPHIC_TARGET",
        semantic_veto=False,
        stable_cut_count=2,
        status="RECEDING_SWITCH_AUTHORIZED",
    )


def _two_point_public_quotes():
    return {
        "component_quotes": {
            "OURS_FULL": {
                "control": {
                    "child": {
                        "source_budget_bytes": 100,
                        "target_budget_bytes": 100,
                    },
                    "parent": {
                        "source_budget_bytes": 100,
                        "target_budget_bytes": 100,
                    },
                },
                "childward": {
                    "child": {
                        "source_budget_bytes": 100,
                        "target_budget_bytes": 120,
                    },
                    "parent": {
                        "source_budget_bytes": 100,
                        "target_budget_bytes": 80,
                    },
                },
            }
        }
    }


def test_pl_only_action_cannot_break_os_hold_for_subthreshold_queue_noise():
    decision, audit = _gate_pl_only_action_on_materialized_backlog(
        _pl_only_action_decision(),
        expected_cost_shadow=_two_point_public_quotes(),
        serving_info={
            "child": {"pending_count": 2},
            "parent": {"pending_count": 0},
        },
        component_ids=("child", "parent"),
        minimum_pending_imbalance=4,
        materialized_pressure_response=False,
    )

    assert audit["authorized"] is False
    assert decision.action_candidate_id is None


def test_pl_only_action_may_break_os_hold_for_aligned_materialized_backlog():
    decision, audit = _gate_pl_only_action_on_materialized_backlog(
        _pl_only_action_decision(),
        expected_cost_shadow=_two_point_public_quotes(),
        serving_info={
            "child": {"pending_count": 5},
            "parent": {"pending_count": 0},
        },
        component_ids=("child", "parent"),
        minimum_pending_imbalance=4,
        materialized_pressure_response=False,
    )

    assert audit["authorized"] is True
    assert audit["receiver_component_ids"] == ["child"]
    assert decision.action_candidate_id == "childward"


def test_joint_os_action_and_explicit_pressure_response_bypass_pl_only_gate():
    joint = replace(
        _pl_only_action_decision(), confidence_status="CONFIDENT_JOINT_GLOBAL_TARGET"
    )
    decision, audit = _gate_pl_only_action_on_materialized_backlog(
        joint,
        expected_cost_shadow={},
        serving_info=None,
        component_ids=("child", "parent"),
        minimum_pending_imbalance=4,
        materialized_pressure_response=False,
    )
    assert audit is None
    assert decision.action_candidate_id == "childward"

    decision, audit = _gate_pl_only_action_on_materialized_backlog(
        _pl_only_action_decision(),
        expected_cost_shadow={},
        serving_info=None,
        component_ids=("child", "parent"),
        minimum_pending_imbalance=4,
        materialized_pressure_response=True,
    )
    assert audit is None
    assert decision.action_candidate_id == "childward"


def test_expired_source_cut_can_be_renewed_by_latest_aligned_public_pressure():
    latest = {
        "run_id": "run",
        "sequence": 2,
        "semantic_generation": 12,
        "entry_digest": "latest",
        "published_at_monotonic_ns": 4_500_000_000,
        "resource_scope_bindings": {
            "parent": [
                {
                    "root_id": "root",
                    "application_continuation_id": "parent-cont",
                    "backend_session_id": "parent-scope",
                    "parent_application_continuation_id": None,
                    "materialized_request_count": 1,
                }
            ],
            "child": [
                {
                    "root_id": "root",
                    "application_continuation_id": "child-cont",
                    "backend_session_id": "child-scope",
                    "parent_application_continuation_id": "parent-cont",
                    "materialized_request_count": 1,
                }
            ],
        },
        "proxy_active_requests": [
            {
                "root_id": "root",
                "continuation_id": "child-cont",
                "target_component_id": "child",
            }
        ],
    }
    allowed, authorization, generation = _authorize_semantic_byte_move(
        {
            "run_id": "run",
            "sequence": 1,
            "generation": 10,
            "entry_digest": "source",
        },
        latest,
        13,
        evidence_monotonic_ns=1_000_000_000,
        now_monotonic_ns=5_000_000_000,
        stable_cut_count=2,
        required_stable_cuts=2,
        maximum_lease_seconds=3.0,
        semantic_veto=False,
        current_budget_bytes={"child": 100, "parent": 100},
        target_budget_bytes={"child": 110, "parent": 90},
    )

    assert allowed is True
    assert generation == 12
    assert authorization["source_epoch_authorization"]["allowed"] is False
    assert authorization["latest_direction_revalidation"]["allowed"] is True


def test_persistent_lease_also_requires_latest_direction_certificate():
    latest = {
        "run_id": "run",
        "sequence": 2,
        "semantic_generation": 12,
        "entry_digest": "latest",
        "published_at_monotonic_ns": 4_500_000_000,
        "resource_scope_bindings": {
            "parent": [
                {
                    "root_id": "root",
                    "application_continuation_id": "parent-cont",
                    "backend_session_id": "parent-scope",
                    "parent_application_continuation_id": None,
                    "materialized_request_count": 1,
                }
            ],
            "child": [
                {
                    "root_id": "root",
                    "application_continuation_id": "child-cont",
                    "backend_session_id": "child-scope",
                    "parent_application_continuation_id": "parent-cont",
                    "materialized_request_count": 1,
                }
            ],
        },
        "proxy_active_requests": [
            {
                "root_id": "root",
                "continuation_id": "child-cont",
                "target_component_id": "child",
            }
        ],
    }
    allowed, authorization, _generation = _authorize_semantic_byte_move(
        {
            "run_id": "run",
            "sequence": 1,
            "generation": 10,
            "entry_digest": "source",
        },
        latest,
        13,
        evidence_monotonic_ns=4_000_000_000,
        now_monotonic_ns=5_000_000_000,
        stable_cut_count=2,
        required_stable_cuts=2,
        maximum_lease_seconds=3.0,
        semantic_veto=False,
        current_budget_bytes={"child": 100, "parent": 100},
        target_budget_bytes={"child": 110, "parent": 90},
    )

    assert allowed is True
    assert authorization["source_epoch_authorization"]["mode"] == (
        "PERSISTENT_AGGREGATE_DIRECTION_LEASE"
    )
    assert authorization["latest_direction_revalidation"]["allowed"] is True
from gmm.online.transaction import (
    BudgetTransactionError,
)


def test_workload_terminal_is_absent_until_result_exists(tmp_path):
    output = tmp_path / "workload.json"
    assert _workload_terminal(output) is None
    output.write_text("{", encoding="utf-8")
    assert _workload_terminal(output) is None


def test_workload_terminal_distinguishes_success_and_failure(tmp_path):
    output = tmp_path / "workload.json"
    output.write_text(json.dumps({"valid": True}), encoding="utf-8")
    assert _workload_terminal(output) == ("WORKLOAD_COMPLETED", True)
    output.write_text(json.dumps({"valid": False}), encoding="utf-8")
    assert _workload_terminal(output) == ("WORKLOAD_FAILED", False)


def test_binding_revalidation_fail_closes_on_stale_cmm_state(monkeypatch):
    def reject(**_kwargs):
        raise BudgetTransactionError("donor preview is no longer exact")

    monkeypatch.setattr(controller, "compile_projected_budget_transaction", reject)
    binding, error = _compile_revalidated_binding(projected_candidate={})

    assert binding is None
    assert error == "donor preview is no longer exact"


def test_pre_actuation_drift_is_retryable_only_before_any_command():
    terminal = {
        "component_terminal": {
            "terminal_status": "PRE_ACTUATION_FAILED",
            "budget_command_count": 0,
        },
        "resolved_pool_state": {"status": "ACTIVE"},
    }
    assert _is_safe_pre_actuation_rejection(terminal) is True

    terminal["component_terminal"]["budget_command_count"] = 1
    assert _is_safe_pre_actuation_rejection(terminal) is False

    terminal["component_terminal"]["budget_command_count"] = 0
    terminal["resolved_pool_state"]["status"] = "RECONCILIATION_REQUIRED"
    assert _is_safe_pre_actuation_rejection(terminal) is False


def test_phase_lease_service_override_uses_only_closed_public_quotes():
    expected = {
        "ours_full": {"current_candidate_id": "control"},
        "component_quotes": {
            "OURS_FULL": {
                "control": {
                    "a": {"available": True, "feasible": True},
                    "b": {"available": True, "feasible": True},
                }
            }
        },
    }
    assert _incumbent_publicly_service_safe(expected, arm="OURS_FULL") is True
    expected["component_quotes"]["OURS_FULL"]["control"]["b"]["feasible"] = False
    assert _incumbent_publicly_service_safe(expected, arm="OURS_FULL") is False


def test_loan_ledger_reads_incumbent_noop_public_budget_vector():
    expected = {
        "ours_full": {"current_candidate_id": "control"},
        "component_quotes": {
            "OURS_FULL": {
                "control": {
                    "a": {"source_budget_bytes": 40, "target_budget_bytes": 40},
                    "b": {"source_budget_bytes": 60, "target_budget_bytes": 60},
                }
            }
        },
    }
    assert _incumbent_public_budget_vector(expected, arm="OURS_FULL") == {
        "a": 40,
        "b": 60,
    }


def test_residual_reserve_does_not_shadow_fractional_trust_region():
    from orchestration.semantic.pressure_probe import choose_materialized_pressure_probe

    frontier = {
        "progress_mass": {"parent": 83.0, "child": 8.5},
        "residency_mass": {"parent": 83.0, "child": 8.5},
        "must_return_root_mass_by_edge": [],
    }
    candidate_budgets = {
        "control": {"parent": 5_284_823_040, "child": 42_882_564_096},
        "parentward_q2": {"parent": 5_586_812_928, "child": 42_731_569_152},
        "parentward_q64": {"parent": 14_948_499_456, "child": 33_369_882_624},
        "parentward_q256": {"parent": 43_939_528_704, "child": 4_378_853_376},
    }
    floors = {"parent": 3_221_225_472, "child": 3_221_225_472}

    probe = choose_materialized_pressure_probe(
        frontier=frontier,
        candidate_budgets=candidate_budgets,
        current_candidate_id="control",
        available_candidate_ids=list(candidate_budgets),
        minimum_target_budget_bytes=floors,
        current_reserve_bytes=150_994_944,
        maximum_protected_shrink_fraction=0.25,
    )
    assert probe.target_candidate_id == "parentward_q64"
    assert probe.status == "SEMANTIC_FRACTIONAL_TRUST_REGION_PROBE"

    reserve_only = choose_materialized_pressure_probe(
        frontier=frontier,
        candidate_budgets=candidate_budgets,
        current_candidate_id="control",
        available_candidate_ids=list(candidate_budgets),
        minimum_target_budget_bytes=floors,
        current_reserve_bytes=150_994_944,
        maximum_protected_shrink_fraction=0.0,
    )
    assert reserve_only.target_candidate_id == "parentward_q2"
    assert reserve_only.status == "SEMANTIC_RESERVE_BOUNDED_PROBE"
