from orchestration.online_budget_controller import (
    _PL_ONLY_ACTION_CONFIDENCE,
    _SEMANTIC_EPISODE_BOUNDED_CONFIDENCE,
    _certified_recovery_debt_reduction_seconds,
    _maximal_reclaimable_projection,
    _project_recovery_override_to_semantic_episode,
)
from orchestration.semantic.pressure_probe import MaterializedPressureProbeGate
from orchestration.semantic.target_projection import project_desired_target


MIB = 1024**2
PARENT_UNIT = 144 * MIB
CHILD_UNIT = 112 * MIB
POOL = 32 * 1024**3
CURRENT = {"parent": 160 * PARENT_UNIT, "child": 86 * CHILD_UNIT}
DESIRED = {"parent": 184 * PARENT_UNIT, "child": 56 * CHILD_UNIT}


def _admission_unsafe_preview(*, include_safe_bound: bool):
    public = {
        "current_inuse_pages": 86,
        "requested_reclaim_pages": 30,
        "feasible_reclaim_pages": 30,
        "complete_scan": True,
    }
    if include_safe_bound:
        public["minimum_safe_target_budget_bytes"] = 76 * CHILD_UNIT
    return {
        "target_budget_bytes": DESIRED["child"],
        "target_num_pages": 56,
        "status": "ADMISSION_UNSAFE",
        "public_phys": public,
    }


def _project(preview):
    return project_desired_target(
        desired_target_id="parentward",
        current_budgets=CURRENT,
        desired_budgets=DESIRED,
        allocation_unit_bytes={
            "parent": PARENT_UNIT,
            "child": CHILD_UNIT,
        },
        pool_budget_bytes=POOL,
        current_reserve_bytes=96 * MIB,
        desired_donor_preview=preview,
    )


def test_unsafe_desired_target_projects_to_opaque_cmm_safe_frontier():
    result = _project(_admission_unsafe_preview(include_safe_bound=True))

    maximal = result["candidates"][-1]
    assert result["reclaim_envelope_status"] == (
        "PARTIAL_CMM_SAFE_RECLAIM_ENVELOPE"
    )
    assert result["reported_reclaim_bound_units"] == 10
    assert maximal.by_component == {
        "parent": 168 * PARENT_UNIT,
        "child": 76 * CHILD_UNIT,
    }
    assert maximal.reserve_bytes == 64 * MIB


def test_unsafe_target_without_cmm_safe_frontier_fails_closed():
    result = _project(_admission_unsafe_preview(include_safe_bound=False))

    assert result["candidate_count"] == 0
    assert result["reclaim_envelope_status"] == (
        "CMM_SAFE_TARGET_BOUND_UNAVAILABLE"
    )


def test_runtime_projection_unwraps_cmm_capture_envelope():
    preview = _admission_unsafe_preview(include_safe_bound=True)
    projected, audit = _maximal_reclaimable_projection(
        desired_target_id="parentward",
        current_budgets=CURRENT,
        desired_budgets=DESIRED,
        allocation_unit_bytes={
            "parent": PARENT_UNIT,
            "child": CHILD_UNIT,
        },
        pool_budget_bytes=POOL,
        stamps={
            "parent": {"state_stamp": {"candidate_shrink_previews": []}},
            "child": {
                "state_stamp": {"candidate_shrink_previews": [preview]}
            },
        },
    )

    assert projected is not None
    assert projected["budgets"] == {
        "parent": 168 * PARENT_UNIT,
        "child": 76 * CHILD_UNIT,
    }
    assert audit["status"] == "MAXIMAL_RECLAIMABLE_TARGET_PROPOSED"
    assert audit["reclaim_envelope_status"] == (
        "PARTIAL_CMM_SAFE_RECLAIM_ENVELOPE"
    )


def test_recovery_override_exposes_seconds_valued_objective_benefit():
    override = {
        "candidate_id": "parentward",
        "certificate": {
            "target_reductions": [
                {"recovery_reduction_seconds": 2.0},
                {"recovery_reduction_seconds": 9.5},
            ]
        },
    }

    assert _certified_recovery_debt_reduction_seconds(override) == 9.5


def test_recovery_override_benefit_fails_closed_on_invalid_values():
    override = {
        "certificate": {
            "target_reductions": [
                {"recovery_reduction_seconds": "not-a-number"},
                {"recovery_reduction_seconds": float("inf")},
                {"recovery_reduction_seconds": -1.0},
            ]
        }
    }

    assert _certified_recovery_debt_reduction_seconds(override) == 0.0


def test_amortized_recovery_is_not_an_unquantified_pl_only_probe():
    assert "SEMANTIC_RECOVERY_COST_AMORTIZED" not in _PL_ONLY_ACTION_CONFIDENCE
    assert (
        "SEMANTIC_RECOVERY_COST_AMORTIZED"
        in _SEMANTIC_EPISODE_BOUNDED_CONFIDENCE
    )


def test_recovery_override_projects_to_best_point_inside_shared_byte_envelope():
    gib = 1024**3
    vectors = {
        "incumbent": {"donor": 20 * gib, "receiver": 20 * gib},
        "near": {"donor": 16 * gib, "receiver": 24 * gib},
        "bounded": {"donor": 12 * gib, "receiver": 28 * gib},
        "desired": {"donor": 8 * gib, "receiver": 32 * gib},
    }

    def quotes(vector):
        return {
            component: {
                "source_budget_bytes": vectors["incumbent"][component],
                "target_budget_bytes": budget,
            }
            for component, budget in vector.items()
        }

    expected = {
        "ours_full": {"current_candidate_id": "incumbent"},
        "component_quotes": {
            "OURS_FULL": {
                candidate: quotes(vector)
                for candidate, vector in vectors.items()
            }
        },
    }

    def certificate(reduction):
        return {
            "applied": True,
            "target_reductions": [
                {"recovery_reduction_seconds": reduction}
            ],
        }

    backpressure = {
        "candidate_projections": [
            {
                "candidate_id": candidate,
                "admitted": True,
                "semantic_recovery_objective_override": certificate(reduction),
            }
            for candidate, reduction in (
                ("near", 3.0),
                ("bounded", 8.0),
                ("desired", 10.0),
            )
        ]
    }
    gate = MaterializedPressureProbeGate(
        max_movement_bytes_per_direction=8 * gib
    )
    projected, audit = _project_recovery_override_to_semantic_episode(
        {"candidate_id": "desired", "certificate": certificate(10.0)},
        gate=gate,
        expected_cost_shadow=expected,
        backpressure_admission=backpressure,
    )

    assert projected["candidate_id"] == "bounded"
    assert audit["status"] == "RECOVERY_TARGET_PROJECTED_TO_ENVELOPE"
    assert audit["desired_movement_bytes"] == 12 * gib
    assert audit["projected_movement_bytes"] == 8 * gib
    assert audit["component_native_state_used"] is False
    assert audit["component_type_used"] is False


def test_partial_physical_frontier_is_intersected_with_cmm_safe_budget():
    preview = _admission_unsafe_preview(include_safe_bound=True)
    preview["status"] = "INSUFFICIENT_EVICTABLE_ONLY"

    result = _project(preview)
    maximal = result["candidates"][-1]

    assert result["reclaim_envelope_status"] == (
        "PARTIAL_PHYSICAL_AND_CMM_SAFE_RECLAIM_ENVELOPE"
    )
    assert result["reported_reclaim_bound_units"] == 10
    assert maximal.by_component == {
        "parent": 168 * PARENT_UNIT,
        "child": 76 * CHILD_UNIT,
    }


def test_incomplete_eviction_plan_can_return_only_safe_unused_budget_slack():
    preview = _admission_unsafe_preview(include_safe_bound=True)
    preview["status"] = "NO_COMPLETE_EVICTABLE_PLAN"
    preview["public_phys"].update(
        {
            "current_inuse_pages": 70,
            "complete_scan": False,
            "feasible_reclaim_pages": 0,
            "requested_reclaim_pages": 14,
        }
    )

    result = _project(preview)
    maximal = result["candidates"][-1]

    assert result["reclaim_envelope_status"] == (
        "PARTIAL_BUDGET_SLACK_AND_CMM_SAFE_RECLAIM_ENVELOPE"
    )
    assert result["reported_reclaim_bound_units"] == 10
    assert maximal.by_component == {
        "parent": 168 * PARENT_UNIT,
        "child": 76 * CHILD_UNIT,
    }
