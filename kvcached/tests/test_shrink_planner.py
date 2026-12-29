from kvcached.integration.sglang.shrink_planner import (
    PlannedReleasablePage,
    ReleasablePageSelection,
    build_reclaim_state_groups,
    select_releasable_pages,
)


class _Node:
    def __init__(self, name, *, parent=None, locked=False):
        self.name = name
        self.parent = parent
        self.locked = locked


def _select(nodes, counts, tokens, *, allocated=None, requested=1, excluded=None):
    root = _Node("root")
    for node in nodes:
        if node.parent is None:
            node.parent = root
    return select_releasable_pages(
        allocated_by_page=allocated or {1: 4, 2: 4},
        postorder_nodes=nodes,
        page_counts_for_node=lambda node: counts.get(node),
        node_locked=lambda node: node.locked,
        subtree_tokens=tokens,
        subtree_has_lock={node: node.locked for node in nodes},
        node_order_key=lambda node: (node.name,),
        root_node=root,
        excluded_pages=set() if excluded is None else set(excluded),
        requested_pages=requested,
    )


def test_selects_cheapest_fully_covered_page() -> None:
    expensive = _Node("expensive")
    cheap = _Node("cheap")

    result = _select(
        [expensive, cheap],
        {expensive: {1: 4}, cheap: {2: 4}},
        {expensive: 100, cheap: 10},
    )

    assert result.complete_scan is True
    assert result.selected_page_ids == (2,)
    assert result.selected[0].root_nodes == (cheap,)


def test_rejects_partial_locked_and_explicitly_excluded_pages() -> None:
    partial = _Node("partial")
    locked = _Node("locked", locked=True)
    excluded = _Node("excluded")

    result = _select(
        [partial, locked, excluded],
        {partial: {1: 3}, locked: {2: 4}, excluded: {3: 4}},
        {partial: 3, locked: 4, excluded: 4},
        allocated={1: 4, 2: 4, 3: 4},
        requested=3,
        excluded={3},
    )

    assert result.candidates == ()
    assert result.selected == ()


def test_uses_minimal_ancestor_cover_without_double_charging() -> None:
    parent = _Node("parent")
    child = _Node("child", parent=parent)
    root = _Node("root")
    parent.parent = root

    result = select_releasable_pages(
        allocated_by_page={1: 4},
        postorder_nodes=[child, parent],
        page_counts_for_node=lambda node: {1: 2},
        node_locked=lambda node: False,
        subtree_tokens={parent: 4, child: 2},
        subtree_has_lock={parent: False, child: False},
        node_order_key=lambda node: (node.name,),
        root_node=root,
        excluded_pages=set(),
        requested_pages=1,
    )

    assert result.selected[0].root_nodes == (parent,)
    assert result.selected[0].cost_tokens == 4


def test_incomplete_scan_returns_no_selected_plan() -> None:
    node = _Node("node")
    calls = 0

    def stop():
        nonlocal calls
        calls += 1
        return calls >= 1

    root = _Node("root")
    node.parent = root
    result = select_releasable_pages(
        allocated_by_page={1: 4},
        postorder_nodes=[node],
        page_counts_for_node=lambda _node: {1: 4},
        node_locked=lambda _node: False,
        subtree_tokens={node: 4},
        subtree_has_lock={node: False},
        node_order_key=lambda item: (item.name,),
        root_node=root,
        excluded_pages=set(),
        requested_pages=1,
        should_stop=stop,
    )

    assert result.complete_scan is False
    assert result.selected == ()


def test_reclaim_groups_deduplicate_ancestor_and_shared_scopes() -> None:
    root = _Node("root")
    parent = _Node("parent", parent=root)
    child = _Node("child", parent=parent)
    parent.children = [child]
    child.children = []
    parent.scopes = ("s1",)
    child.scopes = ("s1", "s2")
    selection = select_releasable_pages(
        allocated_by_page={3: 1, 4: 1},
        postorder_nodes=[child, parent],
        page_counts_for_node=lambda node: {parent: {3: 1}, child: {4: 1}}[node],
        node_locked=lambda _node: False,
        subtree_tokens={parent: 7, child: 3},
        subtree_has_lock={parent: False, child: False},
        node_order_key=lambda node: (node.name,),
        root_node=root,
        excluded_pages=set(),
        requested_pages=2,
    )

    groups = build_reclaim_state_groups(
        selection=selection,
        root_node=root,
        children_for_node=lambda node: tuple(node.children),
        include_node=lambda _node: True,
        token_count_for_node=lambda node: {parent: 4, child: 3}[node],
        node_order_key=lambda node: (node.name,),
        node_physical_signature=lambda node: (node.name,),
        resource_scopes_for_node=lambda node: node.scopes,
    )

    assert len(groups) == 1
    assert groups[0].root_node is parent
    assert set(groups[0].nodes) == {parent, child}
    assert groups[0].physically_unique_tokens == 7
    assert groups[0].resource_scope_ids == ("s1", "s2")
    assert groups[0].attributed_unique_tokens == 7
    assert groups[0].vacated_unique_tokens == 0
    assert groups[0].unknown_unique_tokens == 0


def test_reclaim_groups_distinguish_vacated_from_unknown_unscoped_tokens():
    root = _Node("root")
    vacated = _Node("vacated", parent=root)
    unknown = _Node("unknown", parent=vacated)
    root.children = [vacated]
    vacated.children = [unknown]
    unknown.children = []
    selection = ReleasablePageSelection(
        requested_pages=1,
        candidates=(),
        selected=(PlannedReleasablePage(7, 1, 3, (vacated,)),),
        complete_scan=True,
    )
    groups = build_reclaim_state_groups(
        selection=selection,
        root_node=root,
        children_for_node=lambda node: tuple(node.children),
        include_node=lambda _node: True,
        token_count_for_node=lambda node: {vacated: 4, unknown: 3}[node],
        node_order_key=lambda node: (node.name,),
        node_physical_signature=lambda node: (node.name,),
        resource_scopes_for_node=lambda _node: (),
        ownership_provenance_for_node=lambda node: (
            "VACATED" if node is vacated else "UNKNOWN"
        ),
    )
    assert len(groups) == 1
    assert groups[0].attributed_unique_tokens == 0
    assert groups[0].vacated_unique_tokens == 4
    assert groups[0].unknown_unique_tokens == 3
