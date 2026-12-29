from ams.effects import ComponentMayCallEffect
from cmm.route_priority import (
    AMBIGUOUS_MINIMUM_BYTE_PROBE,
    ROBUST_DESCENT,
    ROBUST_OPPOSITION,
    align_candidate_bytes,
    compile_route_priority_intervals,
)


EFFECT = ComponentMayCallEffect("parent", ("child",), "test-declaration")


def frontier(parent, child):
    progress = {}
    if parent:
        progress["parent"] = parent
    if child:
        progress["child"] = child
    return {
        "progress_mass": progress,
        "must_return_root_mass_by_edge": (
            [
                {
                    "source_component_id": "child",
                    "target_component_id": "parent",
                    "root_mass": child,
                }
            ]
            if child
            else []
        ),
    }


def classify(parent, child, *, childward=True):
    intervals = compile_route_priority_intervals(frontier(parent, child), (EFFECT,))
    source = {"parent": 50, "child": 50}
    target = (
        {"parent": 40, "child": 60}
        if childward
        else {"parent": 60, "child": 40}
    )
    return intervals, align_candidate_bytes(
        intervals, source_budget_bytes=source, target_budget_bytes=target
    )


def test_parent_entry_allows_parentward_without_may_call_preload():
    intervals, result = classify(24, 0, childward=False)
    by_component = {item.component_instance_id: item for item in intervals}
    assert by_component["parent"].lower_root_priority == 8
    assert by_component["parent"].upper_root_priority == 24
    assert result.classification == ROBUST_DESCENT


def test_early_childward_move_opposes_every_continuation_alternative():
    _, result = classify(17, 7)
    assert result.classification == ROBUST_OPPOSITION


def test_mixed_continuations_create_a_bounded_probe_region():
    _, result = classify(14, 10)
    assert result.classification == AMBIGUOUS_MINIMUM_BYTE_PROBE
    assert result.lower_root_bytes < 0 < result.upper_root_bytes


def test_child_dominance_eventually_becomes_robust():
    _, result = classify(7, 17)
    assert result.classification == ROBUST_DESCENT


def test_attained_loop_depth_prevents_root_count_from_hiding_child_work():
    value = frontier(17, 7)
    value["attained_request_mass"] = {"parent": 17.0, "child": 51.0}
    value["must_return_attained_request_mass_by_edge"] = [
        {
            "source_component_id": "child",
            "target_component_id": "parent",
            "attained_request_mass": 51.0,
        }
    ]
    intervals = compile_route_priority_intervals(value, (EFFECT,))
    result = align_candidate_bytes(
        intervals,
        source_budget_bytes={"parent": 50, "child": 50},
        target_budget_bytes={"parent": 40, "child": 60},
    )

    by_component = {item.component_instance_id: item for item in intervals}
    assert by_component["child"].lower_root_priority == 25.5
    assert by_component["parent"].upper_root_priority == 17.0
    assert by_component["child"].priority_mass_unit == (
        "ROOT_WEIGHT_TIMES_MATERIALIZED_REQUEST_ORDINAL"
    )
    assert result.classification == ROBUST_DESCENT


def test_suspended_must_return_obligation_is_reported_not_fatal():
    value = frontier(26, 1)
    value["must_return_root_mass_by_edge"] = [
        {
            "source_component_id": "child",
            "target_component_id": "parent",
            "root_mass": 2.0,
        }
    ]
    intervals = compile_route_priority_intervals(value, (EFFECT,))
    by_component = {item.component_instance_id: item for item in intervals}

    assert by_component["child"].exact_must_return_source_mass == 1.0
    assert by_component["child"].latent_must_return_source_mass == 1.0


def test_latent_must_return_source_can_be_absent_from_runnable_progress():
    value = {
        "progress_mass": {"parent": 26.0},
        "must_return_root_mass_by_edge": [
            {
                "source_component_id": "child",
                "target_component_id": "parent",
                "root_mass": 2.0,
            }
        ],
    }

    intervals = compile_route_priority_intervals(value, (EFFECT,))
    by_component = {item.component_instance_id: item for item in intervals}

    # The child is suspended, not malformed.  Its obligation is retained as
    # latent metadata while current-stage scheduling priority remains zero.
    assert by_component["child"].exact_must_return_source_mass == 0.0
    assert by_component["child"].latent_must_return_source_mass == 2.0


def test_alignment_conserves_heterogeneous_rounding_reserve():
    intervals = compile_route_priority_intervals(frontier(24, 0), (EFFECT,))
    result = align_candidate_bytes(
        intervals,
        source_budget_bytes={"parent": 50, "child": 50},
        target_budget_bytes={"parent": 60, "child": 39},
        source_reserve_bytes=0,
        target_reserve_bytes=1,
    )
    assert result.classification == ROBUST_DESCENT
    assert result.movement_bytes == 22
