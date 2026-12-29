"""Pure page/subtree selection shared by Radix and HiRadix shrink paths.

The selector contains no allocator free, tree mutation, host write, or
collective.  Callers materialize one scheduler-safe physical snapshot and use
the returned node references either for a read-only preview or for commit.
Keeping this step shared prevents a policy-only eviction approximation from
drifting away from the CMM's actual reclaim order.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence, Tuple


@dataclass(frozen=True)
class PlannedReleasablePage:
    cost_tokens: int
    allocated_blocks: int
    page_id: int
    root_nodes: Tuple[Any, ...]


@dataclass(frozen=True)
class ReleasablePageSelection:
    requested_pages: int
    candidates: Tuple[PlannedReleasablePage, ...]
    selected: Tuple[PlannedReleasablePage, ...]
    complete_scan: bool

    @property
    def selected_page_ids(self) -> Tuple[int, ...]:
        return tuple(item.page_id for item in self.selected)


@dataclass(frozen=True)
class PlannedReclaimStateGroup:
    """One disjoint physical subtree envelope selected for reclaim."""

    state_group_digest: str
    root_node: Any
    nodes: Tuple[Any, ...]
    physically_unique_tokens: int
    resource_scope_ids: Tuple[str, ...]
    attributed_unique_tokens: int = 0
    vacated_unique_tokens: int = 0
    unknown_unique_tokens: int = 0


@dataclass(frozen=True)
class ShrinkReclaimPreview:
    """Read-only result produced by the selector used at commit time.

    ``EXACT_EVICTABLE_ONLY`` means that unlocked cache pages cover the entire
    shrink without returning running work to the scheduler.  A component
    adapter may privately lower a complete insufficient preview into its own
    progress-preserving plan; this native object itself never grants that
    authority.  HiRadix reports DISCARD conservatively: a successful host
    backup at commit can only reduce realized recovery debt.
    """

    status: str
    target_num_pages: int
    current_inuse_pages: int | None
    requested_reclaim_pages: int
    feasible_reclaim_pages: int
    selected_page_ids: Tuple[int, ...] = ()
    state_groups: Tuple[PlannedReclaimStateGroup, ...] = ()
    requires_running_request_retraction: bool = False
    conservative_disposition: str = "DISCARD"
    host_backup_may_reduce_recovery_debt: bool = False
    complete_scan: bool = False
    side_effects: bool = False

    @property
    def exact_evictable_only(self) -> bool:
        return self.status in {"NOOP", "EXACT_EVICTABLE_ONLY"}

    def public_projection(self) -> Mapping[str, Any]:
        return {
            "status": self.status,
            "target_num_pages": self.target_num_pages,
            "current_inuse_pages": self.current_inuse_pages,
            "requested_reclaim_pages": self.requested_reclaim_pages,
            "feasible_reclaim_pages": self.feasible_reclaim_pages,
            "selected_page_count": len(self.selected_page_ids),
            "affected_group_count": len(self.state_groups),
            "displaced_unique_tokens": sum(
                item.physically_unique_tokens for item in self.state_groups
            ),
            "requires_running_request_retraction": (
                self.requires_running_request_retraction
            ),
            "conservative_disposition": self.conservative_disposition,
            "host_backup_may_reduce_recovery_debt": (
                self.host_backup_may_reduce_recovery_debt
            ),
            "complete_scan": self.complete_scan,
            "side_effects": False,
        }


def build_reclaim_state_groups(
    *,
    selection: ReleasablePageSelection,
    root_node: Any,
    children_for_node: Callable[[Any], Sequence[Any]],
    include_node: Callable[[Any], bool],
    token_count_for_node: Callable[[Any], int],
    node_order_key: Callable[[Any], tuple[Any, ...]],
    node_physical_signature: Callable[[Any], tuple[Any, ...]],
    resource_scopes_for_node: Callable[[Any], Sequence[str]],
    ownership_provenance_for_node: Callable[[Any], str] | None = None,
) -> Tuple[PlannedReclaimStateGroup, ...]:
    """Build disjoint physical groups from page-selected subtree envelopes."""

    selected_roots = {
        node for item in selection.selected for node in item.root_nodes
    }

    def depth(node: Any) -> int:
        result = 0
        parent = node
        while parent is not None and parent != root_node:
            result += 1
            parent = getattr(parent, "parent", None)
        return result

    minimal_roots = []
    accepted: set[Any] = set()
    for candidate in sorted(
        selected_roots,
        key=lambda node: (depth(node), node_order_key(node)),
    ):
        parent = getattr(candidate, "parent", None)
        while parent is not None and parent != root_node:
            if parent in accepted:
                break
            parent = getattr(parent, "parent", None)
        else:
            accepted.add(candidate)
            minimal_roots.append(candidate)

    groups = []
    for group_root in minimal_roots:
        nodes = []
        seen: set[Any] = set()
        pending = [group_root]
        while pending:
            node = pending.pop()
            if node is None or node in seen or not include_node(node):
                continue
            seen.add(node)
            nodes.append(node)
            children = sorted(children_for_node(node), key=node_order_key)
            pending.extend(reversed(children))
        if not nodes:
            continue
        ordered_nodes = tuple(sorted(nodes, key=node_order_key))
        canonical = json.dumps(
            [node_physical_signature(node) for node in ordered_nodes],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        node_scopes = {
            node: tuple(
                sorted(
                    {
                        str(scope)
                        for scope in resource_scopes_for_node(node)
                        if str(scope)
                    }
                )
            )
            for node in ordered_nodes
        }
        scopes = sorted(
            {
                str(scope)
                for node in ordered_nodes
                for scope in node_scopes[node]
                if str(scope)
            }
        )
        token_counts = {
            node: max(0, int(token_count_for_node(node)))
            for node in ordered_nodes
        }
        provenance = {}
        for node in ordered_nodes:
            if node_scopes[node]:
                provenance[node] = "ATTRIBUTED"
                continue
            state = (
                "UNKNOWN"
                if ownership_provenance_for_node is None
                else str(ownership_provenance_for_node(node))
            )
            if state not in {"VACATED", "UNKNOWN"}:
                raise ValueError("unscoped reclaim node has invalid ownership provenance")
            provenance[node] = state
        groups.append(
            PlannedReclaimStateGroup(
                state_group_digest=hashlib.sha256(
                    canonical.encode("utf-8")
                ).hexdigest(),
                root_node=group_root,
                nodes=ordered_nodes,
                physically_unique_tokens=sum(token_counts.values()),
                resource_scope_ids=tuple(scopes),
                attributed_unique_tokens=sum(
                    token_counts[node]
                    for node in ordered_nodes
                    if provenance[node] == "ATTRIBUTED"
                ),
                vacated_unique_tokens=sum(
                    token_counts[node]
                    for node in ordered_nodes
                    if provenance[node] == "VACATED"
                ),
                unknown_unique_tokens=sum(
                    token_counts[node]
                    for node in ordered_nodes
                    if provenance[node] == "UNKNOWN"
                ),
            )
        )
    groups.sort(key=lambda item: (node_order_key(item.root_node), item.state_group_digest))
    return tuple(groups)


def select_releasable_pages(
    *,
    allocated_by_page: Mapping[int, int],
    postorder_nodes: Sequence[Any],
    page_counts_for_node: Callable[[Any], Mapping[int, int] | None],
    node_locked: Callable[[Any], bool],
    subtree_tokens: Mapping[Any, int],
    subtree_has_lock: Mapping[Any, bool],
    node_order_key: Callable[[Any], tuple[Any, ...]],
    root_node: Any,
    excluded_pages: set[int],
    requested_pages: int,
    should_stop: Callable[[], bool] | None = None,
) -> ReleasablePageSelection:
    """Select the cheapest fully covered, unlocked physical pages.

    A candidate page is admitted only when every allocated block is accounted
    for by visible cache nodes and none is locked or explicitly excluded.  Its
    cost is the sum of the minimal covering subtrees, matching the execution
    path's leaf-to-parent deletion envelope.
    """

    requested = max(0, int(requested_pages))
    stop = should_stop or (lambda: False)
    known_blocks_by_page: dict[int, int] = {}
    locked_pages: set[int] = set()
    nodes_by_page: dict[int, list[Any]] = {}
    complete = True

    for node in postorder_nodes:
        counts = page_counts_for_node(node)
        if counts:
            for raw_page, raw_count in counts.items():
                page = int(raw_page)
                if page not in allocated_by_page:
                    continue
                known_blocks_by_page[page] = (
                    known_blocks_by_page.get(page, 0) + int(raw_count)
                )
                if node_locked(node):
                    locked_pages.add(page)
                else:
                    nodes_by_page.setdefault(page, []).append(node)
        if stop():
            complete = False
            break

    candidates = []
    if complete:
        for raw_page, raw_allocated in allocated_by_page.items():
            page = int(raw_page)
            allocated = int(raw_allocated)
            if page in excluded_pages or page in locked_pages:
                continue
            if known_blocks_by_page.get(page, 0) < allocated:
                continue
            page_nodes = set(nodes_by_page.get(page, ()))
            if not page_nodes:
                continue

            roots = []
            for node in page_nodes:
                parent = getattr(node, "parent", None)
                while parent is not None and parent != root_node:
                    if parent in page_nodes:
                        break
                    parent = getattr(parent, "parent", None)
                else:
                    roots.append(node)
            if not roots or any(subtree_has_lock.get(node, False) for node in roots):
                continue
            roots.sort(key=node_order_key)
            candidates.append(
                PlannedReleasablePage(
                    cost_tokens=sum(
                        int(subtree_tokens.get(node, 0)) for node in roots
                    ),
                    allocated_blocks=allocated,
                    page_id=page,
                    root_nodes=tuple(roots),
                )
            )
            if stop():
                complete = False
                break

    candidates.sort(
        key=lambda item: (
            item.cost_tokens,
            item.allocated_blocks,
            item.page_id,
        )
    )
    selected = tuple(candidates[:requested]) if complete else ()
    return ReleasablePageSelection(
        requested_pages=requested,
        candidates=tuple(candidates),
        selected=selected,
        complete_scan=complete,
    )
