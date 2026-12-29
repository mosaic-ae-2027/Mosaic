import pytest

from gmm.online.candidates import (
    ComponentBudgetLattice,
    ReserveAwareCandidateDomainError,
    bounded_geometric_growth_units,
    compile_bounded_component_domain,
    compile_minimal_directed_domain,
    compile_multiscale_directed_domain,
    compile_targeted_directed_domain,
)
from gmm.runtime_scaling import RuntimeBudgetVector
from gmm.types import BudgetDomain


MIB = 1024 * 1024


def _qwen_component(name, pages, unit_mib, lower_pages, upper_pages):
    unit = unit_mib * MIB
    return ComponentBudgetLattice(
        component_id=name,
        current_budget_bytes=pages * unit,
        lower_bound_bytes=lower_pages * unit,
        upper_bound_bytes=upper_pages * unit,
        allocation_unit_bytes=unit,
    )


def test_qwen_control_compiles_to_minimum_directed_neighbors() -> None:
    domain = compile_minimal_directed_domain(
        (
            _qwen_component("parent", 192, 144, 185, 199),
            _qwen_component("child", 192, 112, 183, 201),
        ),
        pool_budget_bytes=48 * 1024**3,
        candidate_aliases={
            ("child", "parent"): "parentward",
            ("parent", "child"): "childward",
        },
    )
    by_id = {item.candidate_id: item for item in domain}

    assert set(by_id) == {"control", "parentward", "childward"}
    assert by_id["parentward"].donor_release_units == 2
    assert by_id["parentward"].receiver_growth_units == 1
    assert by_id["parentward"].reserve_bytes == 80 * MIB
    assert by_id["parentward"].funding_ledger == (
        ("child", "parent", 144 * MIB),
        ("child", "__reserve__", 80 * MIB),
    )
    assert by_id["childward"].donor_release_units == 1
    assert by_id["childward"].reserve_bytes == 32 * MIB


def test_existing_reserve_reduces_the_next_minimum_donor_release() -> None:
    domain = compile_minimal_directed_domain(
        (
            _qwen_component("parent", 193, 144, 185, 199),
            _qwen_component("child", 190, 112, 183, 201),
        ),
        pool_budget_bytes=48 * 1024**3,
    )
    by_receiver = {
        item.receiver_component_id: item
        for item in domain
        if item.receiver_component_id is not None
    }

    child_up = by_receiver["child"]
    assert child_up.donor_release_units == 1
    assert child_up.by_component == {
        "child": 191 * 112 * MIB,
        "parent": 192 * 144 * MIB,
    }
    assert child_up.reserve_bytes == 112 * MIB
    assert child_up.funding_ledger == (
        ("parent", "child", 112 * MIB),
        ("parent", "__reserve__", 32 * MIB),
    )


def test_existing_reserve_can_fund_a_receiver_without_a_donor() -> None:
    domain = compile_minimal_directed_domain(
        (
            ComponentBudgetLattice("a", 4 * MIB, 2 * MIB, 8 * MIB, MIB),
            ComponentBudgetLattice("b", 4 * MIB, 2 * MIB, 8 * MIB, MIB),
        ),
        pool_budget_bytes=10 * MIB,
    )
    reserve_funded = [
        item for item in domain if item.receiver_component_id is not None
    ]

    assert len(reserve_funded) == 2
    assert all(item.donor_component_id is None for item in reserve_funded)
    assert all(item.donor_release_units == 0 for item in reserve_funded)
    assert all(item.reserve_bytes == MIB for item in reserve_funded)


def test_domain_rejects_a_current_vector_that_overcommits_the_pool() -> None:
    with pytest.raises(
        ReserveAwareCandidateDomainError,
        match="overcommit the global pool",
    ):
        compile_minimal_directed_domain(
            (
                ComponentBudgetLattice("a", 4, 2, 8, 1),
                ComponentBudgetLattice("b", 4, 2, 8, 1),
            ),
            pool_budget_bytes=7,
        )


def test_bounded_geometric_ladder_includes_non_power_of_two_endpoint() -> None:
    assert bounded_geometric_growth_units(1) == (1,)
    assert bounded_geometric_growth_units(7) == (1, 2, 4, 7)
    assert bounded_geometric_growth_units(8) == (1, 2, 4, 8)
    assert bounded_geometric_growth_units(9) == (1, 2, 4, 8, 9)


def test_qwen_multiscale_domain_spans_minimum_and_old_bounded_endpoint() -> None:
    components = (
        _qwen_component("parent", 192, 144, 185, 199),
        _qwen_component("child", 192, 112, 183, 201),
    )
    domain = compile_multiscale_directed_domain(
        components,
        pool_budget_bytes=48 * 1024**3,
        growth_units_by_receiver={
            "parent": bounded_geometric_growth_units(7),
            "child": bounded_geometric_growth_units(9),
        },
        candidate_aliases={
            ("child", "parent", 1): "parentward",
            ("parent", "child", 1): "childward",
        },
    )
    by_id = {item.candidate_id: item for item in domain}

    assert len(domain) == 10
    assert by_id["parentward"].by_component == {
        "child": 190 * 112 * MIB,
        "parent": 193 * 144 * MIB,
    }
    assert by_id["parent_up_q7_from_child_down_q9"].by_component == {
        "child": 183 * 112 * MIB,
        "parent": 199 * 144 * MIB,
    }
    assert by_id["parent_up_q7_from_child_down_q9"].reserve_bytes == 0
    assert by_id["child_up_q9_from_parent_down_q7"].by_component == {
        "child": 201 * 112 * MIB,
        "parent": 185 * 144 * MIB,
    }
    assert by_id["child_up_q9_from_parent_down_q7"].reserve_bytes == 0
    assert all(
        sum(item.by_component.values()) + item.reserve_bytes == 48 * 1024**3
        for item in domain
    )


def test_multiscale_domain_rejects_duplicate_or_unknown_ladders() -> None:
    components = (
        ComponentBudgetLattice("a", 4, 2, 8, 1),
        ComponentBudgetLattice("b", 4, 2, 8, 1),
    )
    with pytest.raises(ReserveAwareCandidateDomainError, match="unknown"):
        compile_multiscale_directed_domain(
            components,
            pool_budget_bytes=8,
            growth_units_by_receiver={"missing": (1,)},
        )
    with pytest.raises(ReserveAwareCandidateDomainError, match="unique"):
        compile_multiscale_directed_domain(
            components,
            pool_budget_bytes=8,
            growth_units_by_receiver={"a": (1, 1)},
        )


def test_runtime_vector_accepts_a_zero_gpu_budget() -> None:
    vector = RuntimeBudgetVector.create(
        "embedder-offloaded", {"embedder": 0, "llm": 8 * MIB}
    )
    assert vector.by_component["embedder"] == 0


def test_common_domain_combines_discrete_weights_and_elastic_state() -> None:
    gib = 1024**3
    components = (
        ComponentBudgetLattice.from_budget_domain(
            "embedder",
            current_budget_bytes=0,
            domain=BudgetDomain(
                minimum_bytes=0,
                maximum_bytes=gib,
                discrete_points_bytes=(0, gib),
            ),
        ),
        ComponentBudgetLattice.from_budget_domain(
            "ivf",
            current_budget_bytes=8 * gib,
            domain=BudgetDomain(
                minimum_bytes=4 * gib,
                maximum_bytes=12 * gib,
                quantum_bytes=gib,
            ),
        ),
        ComponentBudgetLattice.from_budget_domain(
            "llm",
            current_budget_bytes=20 * gib,
            domain=BudgetDomain(
                minimum_bytes=16 * gib,
                maximum_bytes=24 * gib,
                quantum_bytes=gib,
            ),
        ),
    )

    domain = compile_targeted_directed_domain(
        components,
        pool_budget_bytes=28 * gib,
        target_budgets_by_receiver={"embedder": (gib,)},
    )
    by_donor = {
        item.donor_component_id: item
        for item in domain
        if item.receiver_component_id == "embedder"
    }

    assert set(by_donor) == {"ivf", "llm"}
    assert by_donor["ivf"].by_component == {
        "embedder": gib,
        "ivf": 7 * gib,
        "llm": 20 * gib,
    }
    assert by_donor["llm"].by_component == {
        "embedder": gib,
        "ivf": 8 * gib,
        "llm": 19 * gib,
    }
    assert all(
        sum(item.by_component.values()) + item.reserve_bytes == 28 * gib
        for item in domain
    )


def test_default_domain_uses_discrete_points_without_component_type_branches() -> None:
    gib = 1024**3
    components = (
        ComponentBudgetLattice(
            "weight", 0, 0, gib, 1, feasible_points_bytes=(0, gib)
        ),
        ComponentBudgetLattice("state", 8 * gib, 4 * gib, 9 * gib, gib),
    )

    domain = compile_bounded_component_domain(
        components, pool_budget_bytes=8 * gib
    )
    by_id = {item.candidate_id: item for item in domain}

    assert "weight_up_q1073741824_from_state_down_q1" in by_id
    target = by_id["weight_up_q1073741824_from_state_down_q1"]
    assert target.by_component == {"state": 7 * gib, "weight": gib}


def test_default_domain_adds_smallest_exact_service_floor_target() -> None:
    components = (
        ComponentBudgetLattice("receiver", 20, 0, 100, 10),
        ComponentBudgetLattice("donor", 80, 0, 100, 10),
    )

    domain = compile_bounded_component_domain(
        components,
        pool_budget_bytes=100,
        minimum_service_budgets={"receiver": 67},
    )

    # The normal geometric ladder contains 30/40/60/100.  The CMM floor is
    # rounded to the smallest feasible local point (70), not the next
    # geometric point (100).
    candidates = [
        item
        for item in domain
        if item.receiver_component_id == "receiver"
        and item.by_component["receiver"] == 70
    ]
    assert len(candidates) == 1
    assert candidates[0].by_component == {"donor": 30, "receiver": 70}


def test_default_domain_includes_largest_single_donor_fundable_endpoint() -> None:
    components = (
        ComponentBudgetLattice("receiver", 20, 0, 100, 10),
        ComponentBudgetLattice("donor", 75, 15, 100, 5),
    )

    domain = compile_bounded_component_domain(
        components,
        pool_budget_bytes=100,
        minimum_service_budgets={"donor": 25},
    )
    endpoint = [
        item
        for item in domain
        if item.receiver_component_id == "receiver"
        and item.by_component["receiver"] == 70
    ]

    # The receiver's own endpoint is 100 and its geometric ladder stops at
    # 60 before that.  Five reserve bytes plus the donor's 50 safely
    # releasable bytes fund exactly five receiver units, so q5/70 must be in
    # the common candidate set rather than being pinned to q4/60.
    assert len(endpoint) == 1
    assert endpoint[0].by_component == {"donor": 30, "receiver": 70}
    assert endpoint[0].reserve_bytes == 0


def test_omitting_service_floor_hints_preserves_the_existing_domain() -> None:
    """Retrieval floor refinement must not change legacy multi-LLM callers."""
    components = (
        ComponentBudgetLattice("parent", 60, 20, 80, 10),
        ComponentBudgetLattice("child", 40, 20, 80, 10),
    )

    legacy = compile_bounded_component_domain(
        components,
        pool_budget_bytes=100,
    )
    explicit_empty = compile_bounded_component_domain(
        components,
        pool_budget_bytes=100,
        minimum_service_budgets={},
    )

    assert explicit_empty == legacy
