import pytest

from gmm.online.action_gate import (
    ExpectedCostActionGateError,
    PostActuationEvidenceGate,
    PersistentExpectedCostActionGate,
    certify_projected_expected_cost_action,
    certify_waiting_debt_batched_action,
)


def _serving(arrival, completion, pending, timestamp_us):
    return {
        "arrival_count": arrival,
        "completion_count": completion,
        "pending_count": pending,
        "last_update_ts_us": timestamp_us,
    }


def test_post_actuation_gate_waits_for_action_induced_queue_displacement():
    gate = PostActuationEvidenceGate()
    gate.mark_action(
        action_id="a1",
        source_budget_bytes={"parent": 10, "child": 20},
        target_budget_bytes={"parent": 20, "child": 10},
        serving_info={
            "parent": _serving(50, 30, 17, 1_000_000),
            # 75 outstanding = 57 pending + 18 running.
            "child": _serving(75, 0, 57, 1_000_000),
        },
        finished_at_monotonic_ns=2_000_000_000,
    )

    first = gate.observe(
        {
            "parent": _serving(50, 31, 16, 2_100_000),
            # No arrival/completion, but 14 roots moved running -> pending.
            "child": _serving(75, 0, 71, 2_100_000),
        }
    )
    assert first.settled is False
    child = next(
        row
        for row in first.component_evidence
        if row["component_id"] == "child"
    )
    assert child["action_induced_work_displacement_lower_bound"] == 14
    assert child["remaining_required_completions"] == 14

    almost = gate.observe(
        {
            "parent": _serving(50, 32, 15, 2_200_000),
            "child": _serving(75, 13, 58, 2_200_000),
        }
    )
    assert almost.settled is False

    settled = gate.observe(
        {
            "parent": _serving(50, 32, 15, 2_300_000),
            "child": _serving(75, 14, 57, 2_300_000),
        }
    )
    assert settled.settled is True
    assert settled.status == "POST_ACTUATION_EVIDENCE_SETTLED"
    assert gate.observe({}).status == "NO_PENDING_ACTUATION"


def test_post_actuation_gate_does_not_misclassify_new_arrivals_as_displacement():
    gate = PostActuationEvidenceGate()
    gate.mark_action(
        action_id="a2",
        source_budget_bytes={"a": 10, "b": 20},
        target_budget_bytes={"a": 20, "b": 10},
        serving_info={
            "a": _serving(0, 0, 0, 1_000_000),
            "b": _serving(10, 0, 5, 1_000_000),
        },
        finished_at_monotonic_ns=2_000_000_000,
    )
    evidence = gate.observe(
        {
            "a": _serving(0, 0, 0, 2_100_000),
            # Five new arrivals fully explain the five-item queue increase.
            "b": _serving(15, 0, 10, 2_100_000),
        }
    )
    b = next(
        row for row in evidence.component_evidence if row["component_id"] == "b"
    )
    assert b["action_induced_work_displacement_lower_bound"] == 0
    assert b["required_completions"] == 1


def allocation(
    *,
    preferred: str = "childward_q8",
    authorized: str = "childward_q8",
    improvement: float = 0.3,
    required: float = 0.2,
    status: str = "EXPECTED_COST_SWITCH_AUTHORIZED",
):
    return {
        "current_candidate_id": "control",
        "preferred_candidate_id": preferred,
        "authorized_candidate_id": authorized,
        "expected_improvement_seconds": improvement,
        "required_improvement_seconds": required,
        "status": status,
    }


def test_requires_two_consecutive_spatial_authorizations():
    gate = PersistentExpectedCostActionGate(required_stable_cuts=2)
    first = gate.observe(tick=5, allocation=allocation())
    second = gate.observe(tick=6, allocation=allocation())
    assert first.status == "WAITING_FOR_TEMPORAL_PERSISTENCE"
    assert first.action_candidate_id is None
    assert second.status == "PERSISTENT_SWITCH_AUTHORIZED"
    assert second.action_candidate_id == "childward_q8"
    assert second.to_mapping()["native_component_state_exposed"] is False


def test_gap_target_change_and_uncertain_cut_reset_persistence():
    gate = PersistentExpectedCostActionGate(required_stable_cuts=2)
    gate.observe(tick=1, allocation=allocation())
    gap = gate.observe(tick=3, allocation=allocation())
    changed = gate.observe(
        tick=4,
        allocation=allocation(
            preferred="parentward_q8", authorized="parentward_q8"
        ),
    )
    uncertain = gate.observe(
        tick=5,
        allocation=allocation(
            authorized="control",
            required=0.4,
            status="EXPECTED_COST_PREFERENCE_UNCERTAIN",
        ),
    )
    after = gate.observe(tick=6, allocation=allocation())
    assert gap.stable_cut_count == 1
    assert changed.stable_cut_count == 1
    assert uncertain.stable_cut_count == 0
    assert after.stable_cut_count == 1


def test_first_move_latch_prevents_a_second_authorization():
    gate = PersistentExpectedCostActionGate(required_stable_cuts=1)
    assert gate.observe(tick=1, allocation=allocation()).action_candidate_id
    gate.mark_action_committed()
    held = gate.observe(tick=2, allocation=allocation())
    assert held.status == "FIRST_MOVE_ALREADY_COMMITTED"
    assert held.action_candidate_id is None


def test_rejects_nonmonotonic_ticks_and_invalid_thresholds():
    with pytest.raises(ExpectedCostActionGateError):
        PersistentExpectedCostActionGate(required_stable_cuts=0)
    gate = PersistentExpectedCostActionGate()
    gate.observe(tick=1, allocation=allocation())
    with pytest.raises(ExpectedCostActionGateError):
        gate.observe(tick=1, allocation=allocation())
    with pytest.raises(ExpectedCostActionGateError):
        PersistentExpectedCostActionGate().observe(
            tick=1, allocation=allocation(improvement=float("nan"))
        )


def test_partial_action_must_amortize_transition_and_cross_required_breakpoint():
    too_small = certify_projected_expected_cost_action(
        desired_improvement_seconds=16.0,
        desired_movement_bytes=64,
        projected_movement_bytes=8,
        transition_upper_seconds=3.0,
        material_service_breakpoint_required=True,
        material_service_breakpoint_crossed=True,
        service_feasible=True,
    )
    assert too_small.status == "PROJECTED_ACTION_WAITS_FOR_AMORTIZATION"

    no_breakpoint = certify_projected_expected_cost_action(
        desired_improvement_seconds=32.0,
        desired_movement_bytes=64,
        projected_movement_bytes=16,
        transition_upper_seconds=3.0,
        material_service_breakpoint_required=True,
        material_service_breakpoint_crossed=False,
        service_feasible=True,
    )
    assert no_breakpoint.status == (
        "PROJECTED_ACTION_WAITS_FOR_SERVICE_BREAKPOINT"
    )

    admitted = certify_projected_expected_cost_action(
        desired_improvement_seconds=32.0,
        desired_movement_bytes=64,
        projected_movement_bytes=16,
        transition_upper_seconds=3.0,
        material_service_breakpoint_required=True,
        material_service_breakpoint_crossed=True,
        service_feasible=True,
    )
    assert admitted.authorized is True
    assert admitted.projected_improvement_seconds == 8.0


def test_partial_pressure_probe_uses_material_progress_not_synthetic_seconds():
    admitted = certify_projected_expected_cost_action(
        desired_improvement_seconds=3.0,
        desired_movement_bytes=64,
        projected_movement_bytes=8,
        transition_upper_seconds=3.0,
        material_service_breakpoint_required=True,
        material_service_breakpoint_crossed=True,
        service_feasible=True,
        expected_improvement_is_probe_credit=True,
    )
    assert admitted.authorized is True
    assert admitted.status == (
        "PROJECTED_PRESSURE_ACTION_AUTHORIZED_BY_SERVICE_BREAKPOINT"
    )
    assert admitted.projected_improvement_seconds == 0.375
    assert admitted.to_mapping()[
        "expected_improvement_is_probe_credit"
    ] is True

    unknown_progress = certify_projected_expected_cost_action(
        desired_improvement_seconds=3.0,
        desired_movement_bytes=64,
        projected_movement_bytes=8,
        transition_upper_seconds=3.0,
        material_service_breakpoint_required=False,
        material_service_breakpoint_crossed=None,
        service_feasible=True,
        expected_improvement_is_probe_credit=True,
    )
    assert unknown_progress.authorized is False
    assert unknown_progress.status == (
        "PROJECTED_PRESSURE_ACTION_WAITS_FOR_SERVICE_BREAKPOINT"
    )


def test_exact_pressure_probe_also_requires_material_service_progress():
    admitted = certify_projected_expected_cost_action(
        desired_improvement_seconds=3.0,
        desired_movement_bytes=64,
        projected_movement_bytes=64,
        transition_upper_seconds=3.0,
        material_service_breakpoint_required=True,
        material_service_breakpoint_crossed=True,
        service_feasible=True,
        expected_improvement_is_probe_credit=True,
    )
    assert admitted.authorized is True
    assert admitted.to_mapping()["progress_fraction"] == 1.0

    held = certify_projected_expected_cost_action(
        desired_improvement_seconds=3.0,
        desired_movement_bytes=64,
        projected_movement_bytes=64,
        transition_upper_seconds=3.0,
        material_service_breakpoint_required=True,
        material_service_breakpoint_crossed=False,
        service_feasible=True,
        expected_improvement_is_probe_credit=True,
    )
    assert held.authorized is False
    assert held.status == (
        "PROJECTED_PRESSURE_ACTION_WAITS_FOR_SERVICE_BREAKPOINT"
    )


def test_exact_measured_projection_is_not_a_partial_action():
    with pytest.raises(ExpectedCostActionGateError):
        certify_projected_expected_cost_action(
            desired_improvement_seconds=4.0,
            desired_movement_bytes=64,
            projected_movement_bytes=64,
            transition_upper_seconds=3.0,
            material_service_breakpoint_required=False,
            material_service_breakpoint_crossed=None,
            service_feasible=True,
        )


def test_waiting_debt_batches_discrete_service_progress():
    waiting = certify_waiting_debt_batched_action(
        observed_waiting_seconds=11.0,
        accumulated_waiting_debt_root_seconds=110.0,
        receiver_weighted_waiting_mass=10.0,
        global_active_mass=20.0,
        next_service_breakpoint_progress_fraction=0.25,
        transition_upper_seconds=1.0,
        service_feasible=True,
    )
    assert waiting.estimated_actions_to_breakpoint == 4
    assert waiting.waiting_debt_root_seconds == 110.0
    assert waiting.transition_cost_upper_root_seconds == 80.0
    assert waiting.authorized is True

    action = certify_projected_expected_cost_action(
        desired_improvement_seconds=1.0,
        desired_movement_bytes=64,
        projected_movement_bytes=8,
        transition_upper_seconds=1.0,
        material_service_breakpoint_required=True,
        material_service_breakpoint_crossed=False,
        service_feasible=True,
        expected_improvement_is_probe_credit=True,
        waiting_debt_batching_certificate=waiting,
    )
    assert action.authorized is True
    assert action.status == (
        "PROJECTED_PRESSURE_ACTION_AUTHORIZED_BY_WAITING_DEBT"
    )


def test_waiting_debt_holds_before_break_even_or_without_progress():
    before_break_even = certify_waiting_debt_batched_action(
        observed_waiting_seconds=7.0,
        accumulated_waiting_debt_root_seconds=70.0,
        receiver_weighted_waiting_mass=10.0,
        global_active_mass=20.0,
        next_service_breakpoint_progress_fraction=0.25,
        transition_upper_seconds=1.0,
        service_feasible=True,
    )
    unknown = certify_waiting_debt_batched_action(
        observed_waiting_seconds=100.0,
        accumulated_waiting_debt_root_seconds=1_000.0,
        receiver_weighted_waiting_mass=10.0,
        global_active_mass=20.0,
        next_service_breakpoint_progress_fraction=None,
        transition_upper_seconds=1.0,
        service_feasible=True,
    )
    assert before_break_even.authorized is False
    assert unknown.status == "WAITING_DEBT_BATCH_PROGRESS_UNKNOWN"
