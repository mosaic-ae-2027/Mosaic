import pytest

from orchestration.initialize_pool import PoolAdmissionError, _initial_vector


PARENT = {"page_group_bytes": 160}
CHILD = {"page_group_bytes": 144}


def test_component_budget_caps_are_floored_to_complete_page_groups():
    vector, reserve, pages = _initial_vector(
        parent_geometry=PARENT,
        child_geometry=CHILD,
        pool_bytes=1_700,
        reserve_bytes=0,
        parent_budget_cap_bytes=1_000,
        child_budget_cap_bytes=700,
    )

    assert vector == {
        "parent_budget_bytes": 6 * 160,
        "child_budget_bytes": 4 * 144,
    }
    assert pages == {
        "parent_page_groups": 6,
        "child_page_groups": 4,
        "parent_requested_budget_cap_bytes": 1_000,
        "child_requested_budget_cap_bytes": 700,
        "parent_unallocatable_tail_bytes": 40,
        "child_unallocatable_tail_bytes": 124,
    }
    assert reserve == 40 + 124
    assert sum(vector.values()) + reserve == 1_700


def test_explicit_pool_headroom_is_preserved_in_effective_reserve():
    vector, reserve, _ = _initial_vector(
        parent_geometry=PARENT,
        child_geometry=CHILD,
        pool_bytes=2_000,
        reserve_bytes=100,
        parent_budget_cap_bytes=1_000,
        child_budget_cap_bytes=700,
    )

    assert reserve == 2_000 - sum(vector.values())
    assert reserve == 464


def test_component_caps_and_requested_reserve_cannot_overcommit_pool():
    with pytest.raises(PoolAdmissionError, match="exceed the pool"):
        _initial_vector(
            parent_geometry=PARENT,
            child_geometry=CHILD,
            pool_bytes=1_536,
            reserve_bytes=1,
            parent_budget_cap_bytes=1_000,
            child_budget_cap_bytes=700,
        )


def test_explicit_pool_only_needs_to_cover_allocatable_pages():
    vector, reserve, _ = _initial_vector(
        parent_geometry=PARENT,
        child_geometry=CHILD,
        pool_bytes=1_536,
        reserve_bytes=0,
        parent_budget_cap_bytes=1_000,
        child_budget_cap_bytes=700,
    )

    assert sum(vector.values()) == 1_536
    assert reserve == 0


def test_legacy_pool_only_mode_still_assigns_equal_page_group_counts():
    vector, reserve, pages = _initial_vector(
        parent_geometry=PARENT,
        child_geometry=CHILD,
        pool_bytes=1_700,
        reserve_bytes=0,
    )

    assert pages["parent_page_groups"] == pages["child_page_groups"] == 5
    assert vector == {
        "parent_budget_bytes": 5 * 160,
        "child_budget_bytes": 5 * 144,
    }
    assert sum(vector.values()) + reserve == 1_700
