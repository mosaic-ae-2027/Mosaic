from gmm.online.allocator import ExpectedCostAllocation
from gmm.online.recourse import (
    OpaqueRecourseTransitionQuote,
    OpaqueSuccessorServiceQuote,
    rank_minimax_immediate_frontier_candidates,
    rank_minimax_recourse_candidates,
)


def _base():
    return ExpectedCostAllocation(
        preferred_candidate_id="parentward",
        authorized_candidate_id="parentward",
        current_candidate_id="control",
        expected_improvement_seconds=1.0,
        required_improvement_seconds=0.0,
        confidence_multiplier=1.0,
        status="EXPECTED_COST_SWITCH_AUTHORIZED",
        scores=(
            {
                "candidate_id": "control",
                "expected_total_seconds": 10.0,
                "uncertainty_seconds": 0.0,
                "comparison_uncertainty_seconds": 0.0,
                "movement_bytes": 0,
                "admitted": True,
            },
            {
                "candidate_id": "parentward",
                "expected_total_seconds": 9.0,
                "uncertainty_seconds": 0.0,
                "comparison_uncertainty_seconds": 0.0,
                "movement_bytes": 20,
                "admitted": True,
            },
        ),
    )


def test_zero_semantics_is_exactly_the_base_allocator():
    base = _base()
    assert (
        rank_minimax_recourse_candidates(
            base, successor_quotes=(), transition_quotes=()
        )
        is base
    )


def test_minimax_regret_uses_recourse_instead_of_adding_both_branches():
    successor = (
        OpaqueSuccessorServiceQuote("stay", "control", 1.0, 0.0),
        OpaqueSuccessorServiceQuote("stay", "parentward", 3.0, 0.0),
        OpaqueSuccessorServiceQuote("return", "control", 3.0, 0.0),
        OpaqueSuccessorServiceQuote("return", "parentward", 1.0, 0.0),
    )
    transitions = (
        OpaqueRecourseTransitionQuote("control", "control", 0.0),
        OpaqueRecourseTransitionQuote("control", "parentward", 0.5),
        OpaqueRecourseTransitionQuote("parentward", "control", 0.5),
        OpaqueRecourseTransitionQuote("parentward", "parentward", 0.0),
    )
    result = rank_minimax_recourse_candidates(
        _base(), successor_quotes=successor, transition_quotes=transitions
    )
    scores = {row["candidate_id"]: row for row in result.scores}
    assert scores["control"]["terminal_regret_seconds"] == 0.5
    assert scores["parentward"]["terminal_regret_seconds"] == 0.5
    assert result.preferred_candidate_id == "parentward"
    assert all(len(row["alternatives"]) == 2 for row in result.scores)


def test_floating_point_tie_keeps_the_incumbent():
    base = _base()
    base = ExpectedCostAllocation(
        **{
            **base.__dict__,
            "scores": (
                {**base.scores[0], "expected_total_seconds": 1.0},
                {
                    **base.scores[1],
                    "expected_total_seconds": 1.0 - 7e-15,
                },
            ),
        }
    )
    successor = (
        OpaqueSuccessorServiceQuote("stay", "control", 1.0, 0.0),
        OpaqueSuccessorServiceQuote("stay", "parentward", 1.0, 0.0),
    )
    transitions = (
        OpaqueRecourseTransitionQuote("control", "control", 0.0),
        OpaqueRecourseTransitionQuote("control", "parentward", 0.0),
        OpaqueRecourseTransitionQuote("parentward", "control", 0.0),
        OpaqueRecourseTransitionQuote("parentward", "parentward", 0.0),
    )
    result = rank_minimax_recourse_candidates(
        base, successor_quotes=successor, transition_quotes=transitions
    )
    assert result.preferred_candidate_id == "control"
    assert result.authorized_candidate_id == "control"
    assert result.expected_improvement_seconds == 0.0


def test_future_recourse_domain_may_exceed_current_feasible_domain():
    successor = tuple(
        OpaqueSuccessorServiceQuote(alternative, candidate, mean, 0.0)
        for alternative, values in {
            "stay": {
                "control": 1.0,
                "parentward": 3.0,
                "future_child": 0.5,
            },
            "return": {
                "control": 3.0,
                "parentward": 1.0,
                "future_child": 4.0,
            },
        }.items()
        for candidate, mean in values.items()
    )
    transitions = tuple(
        OpaqueRecourseTransitionQuote(source, target, 0.0)
        for source in ("control", "parentward")
        for target in ("control", "parentward", "future_child")
    )
    result = rank_minimax_recourse_candidates(
        _base(), successor_quotes=successor, transition_quotes=transitions
    )
    assert {row["candidate_id"] for row in result.scores} == {
        "control",
        "parentward",
    }
    assert any(
        alternative["recourse_candidate_id"] == "future_child"
        for row in result.scores
        for alternative in row["alternatives"]
    )


def test_imminent_frontier_is_served_before_recourse():
    successor = (
        OpaqueSuccessorServiceQuote("stay", "control", 1.0, 0.0),
        OpaqueSuccessorServiceQuote("stay", "parentward", 5.0, 0.0),
        OpaqueSuccessorServiceQuote("return", "control", 3.0, 0.0),
        OpaqueSuccessorServiceQuote("return", "parentward", 1.0, 0.0),
    )
    result = rank_minimax_immediate_frontier_candidates(
        _base(), successor_quotes=successor
    )
    scores = {row["candidate_id"]: row for row in result.scores}

    assert scores["control"]["terminal_regret_seconds"] == 2.0
    assert scores["parentward"]["terminal_regret_seconds"] == 4.0
    assert result.preferred_candidate_id == "control"
    assert all(
        "recourse_candidate_id" not in alternative
        for row in result.scores
        for alternative in row["alternatives"]
    )


def test_zero_imminent_semantics_is_exactly_the_base_allocator():
    base = _base()
    assert (
        rank_minimax_immediate_frontier_candidates(base, successor_quotes=())
        is base
    )
