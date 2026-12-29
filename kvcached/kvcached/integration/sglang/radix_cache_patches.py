"""
Radix cache-specific SGLang patches.

These patches aim to make kvcached shrink "success-first" by proactively
evicting radix cache entries to help shrink succeed.
"""

from __future__ import annotations

import time
import types
import weakref
from collections import defaultdict
import heapq
from typing import Any

import torch

from kvcached.integration.patch_base import BasePatch, enable_kvcached
from kvcached.integration.sglang.ame_semantic_retention import (
    clear_semantic_session_protection,
    preempt_provisional_semantic_session_protection,
    protect_provisional_semantic_session,
    semantic_only_locked_node_ids,
)
from kvcached.integration.sglang.feature_flags import (
    FEATURE_AME_SEMANTIC_RETENTION,
    FEATURE_SESSION_EVICTION,
    FEATURE_SESSION_OWNERSHIP,
    FEATURE_SESSION_SCHEDULING,
    FEATURE_SHRINK,
    is_feature_enabled,
)
from kvcached.integration.version_utils import VersionAwarePatch, version_range
from kvcached.integration.sglang.patches import SGLANG_ALL_RANGE
from kvcached.integration.sglang.session_kvcache_helpers import (
    SessionAwareStrategy,
    apply_session_completion_protection,
    clear_session_metadata,
    clone_session_membership_for_split,
    node_ownership_provenance,
    register_session_on_path,
    replace_session_path,
    session_completion_once,
)
from kvcached.integration.sglang.session_admission_controller import (
    _decision_time,
    notify_session_node_device_evicted,
    record_prefill_cache_hit,
    sync_session_resident_hint_from_path,
    update_admission_on_completion,
)
from kvcached.integration.sglang.session_schedule_stats import (
    update_session_stats_on_completion,
)
from kvcached.integration.sglang.shrink_planner import (
    ShrinkReclaimPreview,
    build_reclaim_state_groups,
    select_releasable_pages,
)
from kvcached.utils import get_kvcached_logger

logger = get_kvcached_logger()


def _kvcached_evict_pages_for_shrink_impl(
    cache, target_num_pages: int, *, _preview_only: bool = False
) -> int | ShrinkReclaimPreview:
    """Evict radix cache entries (not in compute) to help shrink succeed.

    Goal: free whole kvcached physical pages to satisfy shrink.

    Strategy (lock-aware + page-aware):
      1) Identify "fully releasable" pages: pages that are fully covered by radix
         cache nodes and have no blocks belonging to locked nodes (lock_ref > 0).
      2) If there are more fully releasable pages than needed, choose the subset
         with the lowest eviction cost (estimated by subtree token count).
         Otherwise, evict all fully releasable pages.
      3) For each selected page, evict the nodes that touch that page and all of
         their descendants (subtree deletion) by repeatedly deleting leaves until
         selected pages become empty.

    Notes:
      - This routine is best-effort and time-bounded.
      - It only deletes nodes with lock_ref == 0.
      - Determinism matters for TP: all ordering uses block-id-derived keys.
    """

    def _safe_rank() -> int:
        try:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                return int(torch.distributed.get_rank())
        except Exception:
            pass
        return 0

    def _unavailable(status: str, current: int | None = None) -> int | ShrinkReclaimPreview:
        if not _preview_only:
            return 0
        requested = 0 if current is None else max(0, int(current) - int(target_num_pages))
        return ShrinkReclaimPreview(
            status=status,
            target_num_pages=int(target_num_pages),
            current_inuse_pages=current,
            requested_reclaim_pages=requested,
            feasible_reclaim_pages=0,
            requires_running_request_retraction=requested > 0,
            complete_scan=False,
        )

    if getattr(cache, "disable", False):
        return _unavailable("CACHE_DISABLED")

    allocator = getattr(
        getattr(cache, "token_to_kv_pool_allocator", None), "kvcached_allocator", None
    )
    if allocator is None:
        return _unavailable("ALLOCATOR_UNAVAILABLE")

    page_allocator = allocator.page_allocator
    if getattr(cache, "page_size", 1) != 1:
        # The kvcached SGLang integration is only validated with page_size=1.
        return _unavailable("UNSUPPORTED_CACHE_PAGE_SIZE")

    block_mem_size = allocator.block_mem_size
    rank = _safe_rank()

    max_rounds = 5
    max_time_ms = 1000.0
    start_time = time.perf_counter()

    # AME semantic retention is intentionally a soft, component-private
    # entitlement.  A global shrink preview must be allowed to consider such
    # nodes reclaimable; otherwise the preview reports NO_COMPLETE_EVICTABLE_
    # PLAN for every useful donor move and GMM is forced into tiny probes.
    # Native request/session locks remain hard through the predicate below.
    # Both completion-event leases and exact PL selections are optimization
    # entitlements, not mandatory service state.  Candidate-specific semantic
    # recovery debt is quoted separately by the CMM adapter, so retaining the
    # incumbent plan as a hard lock here would create a circular dependency:
    # every smaller candidate becomes physically unavailable before its
    # recovery cost can be compared.  Native request/session locks remain
    # hard through the predicate below.
    semantic_only_nodes = semantic_only_locked_node_ids(cache)

    def _time_exceeded() -> bool:
        return (time.perf_counter() - start_time) * 1000 >= max_time_ms

    def _stable_child_key(x: Any) -> tuple[str, str]:
        # Keys may be custom objects; keep sort stable without relying on __lt__.
        return (type(x).__name__, repr(x))

    def _get_allocated_by_page() -> dict[int, int]:
        allocated_by_page: dict[int, int] = {}
        for page in list(allocator.full_pages.values()) + list(allocator.avail_pages.values()):
            if page.num_kv_blocks is None:
                continue
            allocated = int(page.num_kv_blocks) - int(page.num_free_blocks())
            if allocated > 0:
                allocated_by_page[int(page.page_id)] = int(allocated)
        return allocated_by_page

    def _iter_nodes_postorder() -> list[Any]:
        root = getattr(cache, "root_node", None)
        if root is None:
            return []
        visited: set[Any] = set()
        stack: list[Any] = [root]
        order: list[Any] = []
        while stack:
            node = stack.pop()
            if node is None or node in visited:
                continue
            visited.add(node)
            order.append(node)

            children = getattr(node, "children", None)
            if isinstance(children, dict):
                items = list(children.items())
                items.sort(key=lambda kv: _stable_child_key(kv[0]))
                for _k, child in reversed(items):
                    stack.append(child)
            elif children is not None:
                try:
                    child_list = list(children)
                except Exception:
                    child_list = []
                # Keep best-effort stability for non-dict children.
                child_list.sort(key=lambda c: (type(c).__name__, repr(c)))
                for child in reversed(child_list):
                    stack.append(child)
        order.reverse()
        return order

    # Cache node metadata computed from block IDs.
    # Value: (num_blocks, page_counts, sort_key, tie64)
    node_cache: dict[Any, tuple[int, dict[int, int], tuple[int, ...], int]] = {}

    persistent_cache = getattr(cache, "_kvcached_shrink_node_info_cache", None)
    if persistent_cache is None:
        persistent_cache = weakref.WeakKeyDictionary()
        setattr(cache, "_kvcached_shrink_node_info_cache", persistent_cache)

    def _tensor_sig(t: torch.Tensor) -> tuple[int, int, str, int, torch.dtype]:
        dev = t.device
        return (
            int(t.data_ptr()),
            int(t.numel()),
            str(dev.type),
            int(dev.index if dev.index is not None else -1),
            t.dtype,
        )

    def _get_node_info(
        node: Any,
    ) -> tuple[int, dict[int, int], tuple[int, ...], int] | None:
        cached = node_cache.get(node)
        if cached is not None:
            return cached

        val = getattr(node, "value", None)
        if val is None:
            try:
                persistent_cache.pop(node, None)
            except Exception:
                pass
            return None

        if isinstance(val, torch.Tensor):
            try:
                sig = _tensor_sig(val)
            except Exception:
                sig = None
            if sig is not None:
                cached2 = persistent_cache.get(node)
                if cached2 is not None:
                    cached_sig, info = cached2
                    if cached_sig == sig:
                        node_cache[node] = info
                        return info
        else:
            sig = None
        try:
            ids = val.detach().cpu().tolist()
        except Exception:
            try:
                ids = list(val)
            except Exception:
                return None
        if not ids:
            return None

        try:
            num_blocks = int(len(ids))
            first_id = int(ids[0])
            last_id = int(ids[-1])
        except Exception:
            return None

        priority = int(getattr(node, "priority", 0) or 0)

        min_id = first_id
        max_id = first_id
        sum32 = 0
        xor32 = 0

        # Deterministic 64-bit hash to avoid heap tie-breaking on node.__lt__.
        h64 = 1469598103934665603  # FNV-1a offset basis

        counts: dict[int, int] = defaultdict(int)
        for x in ids:
            try:
                i = int(x)
            except Exception:
                return None
            if i < min_id:
                min_id = i
            if i > max_id:
                max_id = i
            sum32 = (sum32 + i) & 0xFFFFFFFF
            xor32 = (xor32 ^ i) & 0xFFFFFFFF
            h64 = (h64 ^ (i & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
            h64 = (h64 * 1099511628211) & 0xFFFFFFFFFFFFFFFF

            pid = page_allocator.get_page_id(i, block_mem_size)
            counts[int(pid)] += 1

        sort_key = (
            priority,  # lower evicted first
            first_id,  # stable across TP ranks
            num_blocks,  # smaller nodes first
            last_id,  # stable across TP ranks
            min_id,
            max_id,
            sum32,
            xor32,
        )

        info = (num_blocks, dict(counts), sort_key, int(h64))
        node_cache[node] = info
        if sig is not None:
            try:
                persistent_cache[node] = (sig, info)
            except Exception:
                pass
        return info

    def _node_token_len(node: Any) -> int:
        # Prefer key length to avoid forcing device->host copies of node.value.
        try:
            key = getattr(node, "key", None)
            if key is not None:
                return int(len(key))
        except Exception:
            pass
        info = _get_node_info(node)
        if info is None:
            return 0
        num_blocks, _counts, _sort_key, _tie64 = info
        return int(num_blocks)

    total_freed_pages = 0
    for round_idx in range(max_rounds):
        round_start = time.perf_counter()
        if _time_exceeded():
            break

        before_inuse = int(page_allocator.get_num_inuse_pages())
        if before_inuse <= target_num_pages:
            if _preview_only:
                return ShrinkReclaimPreview(
                    status="NOOP",
                    target_num_pages=int(target_num_pages),
                    current_inuse_pages=before_inuse,
                    requested_reclaim_pages=0,
                    feasible_reclaim_pages=0,
                    complete_scan=True,
                )
            break

        pages_needed = before_inuse - int(target_num_pages)
        t0 = time.perf_counter()
        allocated_by_page = _get_allocated_by_page()
        t_alloc_ms = (time.perf_counter() - t0) * 1000
        if not allocated_by_page:
            break

        t0 = time.perf_counter()
        postorder_nodes = _iter_nodes_postorder()
        t_post_ms = (time.perf_counter() - t0) * 1000
        if not postorder_nodes:
            break

        # Compute subtree token count and "contains locked node" flags.
        t0 = time.perf_counter()
        subtree_tokens: dict[Any, int] = {}
        subtree_has_lock: dict[Any, bool] = {}
        for node in postorder_nodes:
            total = _node_token_len(node)
            # Keep this aggregate predicate identical to ``node_locked``
            # below.  Previously only the leaf predicate exempted semantic
            # locks while this subtree summary still marked the same branch
            # hard-locked, so every exact PL-retained path was rejected before
            # the selector could consider it.
            has_lock = (
                int(getattr(node, "lock_ref", 0) or 0) > 0
                and id(node) not in semantic_only_nodes
            )

            children = getattr(node, "children", None)
            if isinstance(children, dict):
                child_nodes = children.values()
            elif children is not None:
                try:
                    child_nodes = list(children)
                except Exception:
                    child_nodes = []
            else:
                child_nodes = []

            for child in child_nodes:
                total += int(subtree_tokens.get(child, 0))
                if subtree_has_lock.get(child, False):
                    has_lock = True

            subtree_tokens[node] = int(total)
            subtree_has_lock[node] = bool(has_lock)
            if _time_exceeded():
                break
        t_subtree_ms = (time.perf_counter() - t0) * 1000
        if _time_exceeded():
            break

        # Exclude pages that contain pinned blocks (e.g., reserved null block).
        excluded_pages: set[int] = set()
        null_block = getattr(allocator, "null_block", None)
        if null_block:
            try:
                null_pid = int(page_allocator.get_page_id(int(null_block[0]), block_mem_size))
                excluded_pages.add(null_pid)
            except Exception:
                pass

        t0 = time.perf_counter()
        selection = select_releasable_pages(
            allocated_by_page=allocated_by_page,
            postorder_nodes=postorder_nodes,
            page_counts_for_node=lambda node: (
                None if (info := _get_node_info(node)) is None else info[1]
            ),
            node_locked=lambda node: (
                int(getattr(node, "lock_ref", 0) or 0) > 0
                and id(node) not in semantic_only_nodes
            ),
            subtree_tokens=subtree_tokens,
            subtree_has_lock=subtree_has_lock,
            node_order_key=lambda node: (
                (_get_node_info(node) or (0, {}, (), 0))[2],
                (_get_node_info(node) or (0, {}, (), 0))[3],
            ),
            root_node=getattr(cache, "root_node", None),
            excluded_pages=excluded_pages,
            requested_pages=pages_needed,
            should_stop=_time_exceeded,
        )
        t_page_scan_ms = (time.perf_counter() - t0) * 1000
        t_candidate_ms = 0.0
        if not selection.complete_scan:
            break
        candidate_pages = selection.candidates
        selected = selection.selected
        if not selected:
            break

        t0 = time.perf_counter()
        selected_pages = [item.page_id for item in selected]
        selected_pages_set = set(selected_pages)
        remaining: dict[int, int] = {pid: allocated_by_page[pid] for pid in selected_pages}

        def _children(node: Any) -> tuple[Any, ...]:
            children = getattr(node, "children", None)
            if isinstance(children, dict):
                items = list(children.items())
                items.sort(key=lambda kv: _stable_child_key(kv[0]))
                return tuple(c for _k, c in items)
            elif children is not None:
                try:
                    child_list = list(children)
                except Exception:
                    child_list = []
                child_list.sort(key=lambda c: (type(c).__name__, repr(c)))
                return tuple(child_list)
            return ()

        def _node_order(node: Any) -> tuple[Any, ...]:
            info = _get_node_info(node) or (0, {}, (), 0)
            return info[2], info[3]

        def _node_signature(node: Any) -> tuple[Any, ...]:
            info = _get_node_info(node) or (0, {}, (), 0)
            return int(info[0]), tuple(info[2]), int(info[3])

        def _node_scopes(node: Any) -> tuple[str, ...]:
            return tuple(
                sorted(
                    {
                        str(scope)
                        for attr in ("session_ids", "stale_session_ids")
                        for scope in (getattr(node, attr, None) or ())
                        if str(scope)
                    }
                )
            )

        state_groups = build_reclaim_state_groups(
            selection=selection,
            root_node=getattr(cache, "root_node", None),
            children_for_node=_children,
            include_node=lambda _node: True,
            token_count_for_node=lambda node: int((_get_node_info(node) or (0, {}, (), 0))[0]),
            node_order_key=_node_order,
            node_physical_signature=_node_signature,
            resource_scopes_for_node=_node_scopes,
            ownership_provenance_for_node=node_ownership_provenance,
        )
        if _preview_only:
            enough = len(selected) >= pages_needed and bool(state_groups)
            return ShrinkReclaimPreview(
                status=("EXACT_EVICTABLE_ONLY" if enough else "INSUFFICIENT_EVICTABLE_ONLY"),
                target_num_pages=int(target_num_pages),
                current_inuse_pages=before_inuse,
                requested_reclaim_pages=pages_needed,
                feasible_reclaim_pages=len(selected),
                selected_page_ids=tuple(selected_pages),
                state_groups=state_groups,
                requires_running_request_retraction=not enough,
                complete_scan=True,
            )

        # Traverse exactly the shared plan's disjoint subtree groups.
        in_target: set[Any] = {node for group in state_groups for node in group.nodes}
        leaves = [node for node in in_target if not _children(node)]
        pushed: set[Any] = set()
        candidates: list[tuple[tuple[int, ...], int, Any]] = []

        def _push(node: Any) -> None:
            if node in pushed:
                return
            if node not in in_target:
                return
            info = _get_node_info(node)
            if info is None:
                return
            _num_blocks, _counts, sort_key, tie64 = info
            heapq.heappush(candidates, (sort_key, tie64, node))
            pushed.add(node)

        for node in leaves:
            _push(node)

        t_select_ms = (time.perf_counter() - t0) * 1000

        num_nodes_evicted = 0
        pending_free: list[torch.Tensor] = []
        t0 = time.perf_counter()
        while remaining and candidates and not _time_exceeded():
            _sort_key, _tie64, node = heapq.heappop(candidates)

            if node not in in_target:
                continue
            if int(getattr(node, "lock_ref", 1) or 0) != 0:
                continue
            if len(getattr(node, "children", {})) != 0:
                continue

            parent = getattr(node, "parent", None)
            if parent is None:
                continue
            child_key = cache.get_child_key_fn(node.key)
            if getattr(parent, "children", {}).get(child_key) is not node:
                continue

            info = _get_node_info(node)
            if info is None:
                continue
            _num_blocks, counts, _sort_key2, _tie64b = info

            # Batch frees to reduce TP-wide unmap calls (the expensive part).
            try:
                val = getattr(node, "value", None)
                if isinstance(val, torch.Tensor):
                    if val.numel() > 0:
                        pending_free.append(val)
                elif val is not None:
                    try:
                        ids = [int(x) for x in val]
                    except Exception:
                        ids = []
                    if ids:
                        allocator.free(ids)
            except Exception:
                # Best-effort: fall back to immediate free.
                try:
                    val = getattr(node, "value", None)
                    if isinstance(val, torch.Tensor):
                        if val.numel() > 0:
                            pending_free.append(val)
                    elif val is not None:
                        ids = [int(x) for x in val]
                        if ids:
                            allocator.free(ids)
                except Exception:
                    pass
            cache._delete_leaf(node)
            cache._record_remove_event(node)
            num_nodes_evicted += 1

            for pid, cnt in counts.items():
                if pid in remaining:
                    remaining[pid] -= int(cnt)
                    if remaining[pid] <= 0:
                        del remaining[pid]

            p = parent
            while (
                p is not None
                and p != getattr(cache, "root_node", None)
                and p in in_target
                and int(getattr(p, "lock_ref", 1) or 0) == 0
                and len(getattr(p, "children", {})) == 0
            ):
                _push(p)
                p = getattr(p, "parent", None)

        t_evict_ms = (time.perf_counter() - t0) * 1000

        free_ms = 0.0
        if pending_free:
            free_start = time.perf_counter()
            if len(pending_free) == 1:
                cache.token_to_kv_pool_allocator.free(pending_free[0])
            else:
                cache.token_to_kv_pool_allocator.free(torch.cat(pending_free))
            free_ms = (time.perf_counter() - free_start) * 1000

        after_inuse = int(page_allocator.get_num_inuse_pages())
        freed = before_inuse - after_inuse
        if rank == 0:
            logger.debug(
                f"[shrink-evict] round={round_idx} before_inuse={before_inuse} "
                f"after_inuse={after_inuse} target={target_num_pages} "
                f"selected_pages={sorted(selected_pages_set)} freed_pages={freed} "
                f"evicted_nodes={num_nodes_evicted} free_ms={free_ms:.1f} "
                f"round_ms={(time.perf_counter() - round_start) * 1000:.1f} "
                f"alloc_ms={t_alloc_ms:.1f} post_ms={t_post_ms:.1f} "
                f"subtree_ms={t_subtree_ms:.1f} scan_ms={t_page_scan_ms:.1f} "
                f"cand_ms={t_candidate_ms:.1f} select_ms={t_select_ms:.1f} "
                f"evict_ms={t_evict_ms:.1f} nodes={len(postorder_nodes)} "
                f"candidates={len(candidate_pages)}"
            )

        if freed <= 0 and num_nodes_evicted == 0:
            break
        total_freed_pages += int(freed)

    if _preview_only:
        current = int(page_allocator.get_num_inuse_pages())
        return _unavailable("NO_COMPLETE_EVICTABLE_PLAN", current)
    return int(total_freed_pages)


class RadixCachePatch(VersionAwarePatch, BasePatch):
    """Patch RadixCache with shrink eviction and session ownership support."""

    library = "sglang"
    target_module = "sglang.srt.mem_cache.radix_cache"
    target_class = "RadixCache"
    patch_name = "radix_cache_patch"

    def apply(self, radix_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_radix_cache(radix_mod)

    @version_range(SGLANG_ALL_RANGE)
    def patch_radix_cache(self, radix_mod: types.ModuleType) -> bool:
        RadixCache = self._get_target_class(radix_mod)
        if RadixCache is None:
            return False

        if self._is_already_patched(RadixCache, "__kvcached_radix_cache_patch__"):
            return True

        shrink_enabled = is_feature_enabled(FEATURE_SHRINK)
        ownership_enabled = is_feature_enabled(FEATURE_SESSION_OWNERSHIP)
        eviction_enabled = is_feature_enabled(FEATURE_SESSION_EVICTION)
        scheduling_enabled = is_feature_enabled(FEATURE_SESSION_SCHEDULING)
        semantic_retention_enabled = is_feature_enabled(FEATURE_AME_SEMANTIC_RETENTION)

        RadixKey = getattr(radix_mod, "RadixKey", None)

        patched_any = False
        original_init = getattr(RadixCache, "__init__", None)
        if original_init is None:
            return False

        def _register_with_allocator(cache) -> None:
            allocator = getattr(
                getattr(cache, "token_to_kv_pool_allocator", None), "kvcached_allocator", None
            )
            if allocator is None:
                return
            ws = getattr(allocator, "_kvcached_radix_caches", None)
            if ws is None:
                ws = weakref.WeakSet()
                setattr(allocator, "_kvcached_radix_caches", ws)
            ws.add(cache)

        def _completed_req_terminal_node(cache: Any, req: Any) -> Any:
            """Find the exact post-insert radix node without refreshing LRU state.

            Upstream ``cache_finished_req`` inserts the committed suffix but does
            not update ``req.last_node``.  Reusing that pre-insert node would
            leave the final suffix of every session without ownership
            provenance.  The inserted key is guaranteed to end at a radix-node
            boundary, so a read-only exact traversal is sufficient here.
            """

            fallback = getattr(req, "last_node", None)
            if RadixKey is None:
                return fallback
            committed_len = int(getattr(req, "kv_committed_len", 0) or 0)
            token_ids = (
                list(getattr(req, "origin_input_ids", []) or [])
                + list(getattr(req, "output_ids", []) or [])
            )[:committed_len]
            if not token_ids:
                return fallback
            try:
                key = RadixKey(
                    token_ids=token_ids,
                    extra_key=getattr(req, "extra_key", None),
                    is_bigram=False,
                )
                maybe_convert = getattr(cache, "maybe_bigram_convert", None)
                if callable(maybe_convert):
                    key, _ = maybe_convert(key)
                page_size = max(1, int(getattr(cache, "page_size", 1) or 1))
                if page_size != 1:
                    key = key[: len(key) // page_size * page_size]
                node = getattr(cache, "root_node", None)
                get_child_key = getattr(cache, "get_child_key_fn", None)
                key_match = getattr(cache, "key_match_fn", None)
                if node is None or not callable(get_child_key) or not callable(key_match):
                    return fallback
                while len(key) > 0:
                    children = getattr(node, "children", None)
                    if not isinstance(children, dict):
                        return fallback
                    child = children.get(get_child_key(key))
                    if child is None:
                        return fallback
                    matched = int(key_match(getattr(child, "key", None), key))
                    if matched != len(getattr(child, "key", ())):
                        # An exact post-insert key must terminate on a boundary.
                        # Fail closed to the old, already-known request prefix.
                        return fallback
                    node = child
                    key = key[matched:]
                return node
            except Exception:
                logger.debug("Failed to locate completed radix session path", exc_info=True)
                return fallback

        def _mark_completed_req_session_path(cache: Any, req: Any, *, inserted: bool) -> Any:
            session_id = getattr(req, "session_id", None)
            if not session_id:
                return getattr(req, "last_node", None)
            last_node = (
                _completed_req_terminal_node(cache, req)
                if inserted
                else getattr(req, "last_node", None)
            )
            replace_fn = getattr(cache, "_kvcached_replace_session_path", None)
            if callable(replace_fn):
                replace_fn(last_node, session_id)
            return last_node

        def _kvcached_evict_pages_for_shrink(cache, target_num_pages: int) -> int:
            # The preview treats every semantic-only lock as an optimization
            # entitlement.  Drop the same locks immediately before commit so
            # the read-only feasibility certificate and actual reclaim path
            # agree.  Native in-flight locks are untouched.  The next private
            # CMM plan re-protects the highest-value scopes that fit the new
            # public budget; any lost value was already represented by the
            # candidate's opaque recovery-debt quote.
            if is_feature_enabled(FEATURE_AME_SEMANTIC_RETENTION):
                clear_semantic_session_protection(cache)
            return _kvcached_evict_pages_for_shrink_impl(cache, target_num_pages)

        def _kvcached_preview_pages_for_shrink(
            cache, target_num_pages: int
        ) -> ShrinkReclaimPreview:
            result = _kvcached_evict_pages_for_shrink_impl(
                cache, target_num_pages, _preview_only=True
            )
            assert isinstance(result, ShrinkReclaimPreview)
            return result

        # Shared initialization: conditionally register shrink helper / session registry.
        if not self._is_already_patched(original_init):

            def _wrapped_init(self, *args: Any, **kwargs: Any):
                original_init(self, *args, **kwargs)
                if shrink_enabled:
                    try:
                        _register_with_allocator(self)
                    except Exception:
                        pass
                if ownership_enabled:
                    if getattr(self, "session_to_nodes", None) is None:
                        self.session_to_nodes = {}
                if eviction_enabled:
                    self.eviction_strategy = SessionAwareStrategy(cache=self)

            self._mark_as_patched(_wrapped_init)
            setattr(RadixCache, "__init__", _wrapped_init)
            patched_any = True

        # Shrink feature: attach eviction helper.
        if shrink_enabled:
            RadixCache._kvcached_evict_pages_for_shrink = _kvcached_evict_pages_for_shrink  # type: ignore[attr-defined]
            RadixCache._kvcached_preview_pages_for_shrink = _kvcached_preview_pages_for_shrink  # type: ignore[attr-defined]

        # Session feature: attach session methods.
        if ownership_enabled:
            if not hasattr(RadixCache, "_kvcached_register_session_on_path"):
                setattr(RadixCache, "_kvcached_register_session_on_path", register_session_on_path)
                patched_any = True
            if not hasattr(RadixCache, "_kvcached_replace_session_path"):
                setattr(RadixCache, "_kvcached_replace_session_path", replace_session_path)
                patched_any = True
            if not hasattr(RadixCache, "_kvcached_clear_session_metadata"):
                setattr(RadixCache, "_kvcached_clear_session_metadata", clear_session_metadata)
                patched_any = True

        # Session feature: reset must also clear the reverse index.
        if ownership_enabled:
            original_reset = getattr(RadixCache, "reset", None)
            if original_reset is not None and not self._is_already_patched(original_reset):

                def _wrapped_reset(self, *args: Any, **kwargs: Any):
                    result = original_reset(self, *args, **kwargs)
                    self.session_to_nodes = {}
                    return result

                self._mark_as_patched(_wrapped_reset)
                setattr(RadixCache, "reset", _wrapped_reset)
                patched_any = True

        # Session feature: preserve session ownership when a node is split.
        if ownership_enabled:
            original_split = getattr(RadixCache, "_split_node", None)
            if original_split is not None and not self._is_already_patched(original_split):

                def _wrapped_split(self, key: Any, child: Any, split_len: int):
                    new_node = original_split(self, key, child, split_len)
                    clone_session_membership_for_split(self, new_node, child)
                    return new_node

                self._mark_as_patched(_wrapped_split)
                setattr(RadixCache, "_split_node", _wrapped_split)
                patched_any = True

        # Session feature: record newly used prefix paths for unfinished requests.
        if ownership_enabled:
            original_cache_unfinished = getattr(RadixCache, "cache_unfinished_req", None)
            if original_cache_unfinished is not None and not self._is_already_patched(
                original_cache_unfinished
            ):

                def _wrapped_cache_unfinished(self, req: Any, *args: Any, **kwargs: Any):
                    result = original_cache_unfinished(self, req, *args, **kwargs)
                    self._kvcached_register_session_on_path(
                        getattr(req, "last_node", None),
                        getattr(req, "session_id", None),
                    )
                    return result

                self._mark_as_patched(_wrapped_cache_unfinished)
                setattr(RadixCache, "cache_unfinished_req", _wrapped_cache_unfinished)
                patched_any = True

        # Ownership refresh is representation-only.  Completion protection,
        # admission feedback, and session-aware priority are independently
        # gated local-CMM treatments.
        if ownership_enabled or eviction_enabled or scheduling_enabled:
            original_cache_finished_radix = getattr(RadixCache, "cache_finished_req", None)
            if original_cache_finished_radix is not None and not self._is_already_patched(
                original_cache_finished_radix
            ):

                @session_completion_once(original_cache_finished_radix)
                def _wrapped_cache_finished_radix(self, req: Any, *args: Any, **kwargs: Any):
                    result = original_cache_finished_radix(self, req, *args, **kwargs)
                    session_id = getattr(req, "session_id", None)
                    if (
                        session_id
                        and not getattr(self, "disable", False)
                        and not getattr(req, "_kvcached_retracting", False)
                    ):
                        requested_insert = bool(kwargs.get("is_insert", args[0] if args else True))
                        inserted = requested_insert and not bool(
                            getattr(self, "disable_finished_insert", False)
                        )
                        last_node = getattr(req, "last_node", None)
                        now = _decision_time(self)
                        if ownership_enabled:
                            last_node = _mark_completed_req_session_path(
                                self, req, inserted=inserted
                            )
                        if semantic_retention_enabled:
                            protect_provisional_semantic_session(self, session_id, last_node)
                        if eviction_enabled or scheduling_enabled:
                            update_session_stats_on_completion(self, session_id, now, req=req)
                        # When the PL retention bridge is enabled, its
                        # exact/provisional ownership is the authoritative
                        # completion-gap signal.  Do not add a second,
                        # generic native completion lock for the same path:
                        # duplicate locks consume the CMM's local eviction
                        # capacity without adding any lifecycle information.
                        # The native hold remains enabled for the session-only
                        # ablation, preserving the original CMM behavior when
                        # PL retention is disabled.
                        if eviction_enabled and not semantic_retention_enabled:
                            apply_session_completion_protection(
                                self, session_id, last_node, now=now
                            )
                        if scheduling_enabled:
                            update_admission_on_completion(
                                self,
                                session_id,
                                len(getattr(req, "origin_input_ids", []) or []),
                                len(getattr(req, "output_ids", []) or []),
                            )
                            cached_t = int(
                                getattr(req, "cached_tokens", 0)
                                or getattr(req, "extend_input_len_after_cache", 0)
                                or 0
                            )
                            new_t = int(getattr(req, "extend_input_len", 0) or 0) - cached_t
                            if new_t < 0:
                                new_t = 0
                            if cached_t + new_t > 0:
                                record_prefill_cache_hit(
                                    self,
                                    cached_t,
                                    new_t,
                                    session_id=session_id,
                                )
                            if inserted:
                                sync_session_resident_hint_from_path(
                                    self, session_id, last_node
                                )
                    return result

                self._mark_as_patched(_wrapped_cache_finished_radix)
                setattr(RadixCache, "cache_finished_req", _wrapped_cache_finished_radix)
                patched_any = True

        if (eviction_enabled or scheduling_enabled) and not self._is_already_patched(
            RadixCache,
            "__kvcached_radix_delete_leaf_patch__",
        ):
            original_delete_leaf = getattr(RadixCache, "_delete_leaf", None)
            if original_delete_leaf is not None:

                def _wrapped_delete_leaf(self, node: Any, *args: Any, **kwargs: Any):
                    notify_session_node_device_evicted(self, node)
                    return original_delete_leaf(self, node, *args, **kwargs)

                setattr(RadixCache, "_delete_leaf", _wrapped_delete_leaf)
                self._mark_as_patched(
                    RadixCache,
                    "__kvcached_radix_delete_leaf_patch__",
                )
                patched_any = True

        # Shrink feature: batch frees to reduce TP-wide unmap calls.
        if shrink_enabled:
            original_evict = getattr(RadixCache, "evict", None)
            if original_evict is not None and not self._is_already_patched(original_evict):

                def _wrapped_evict(self, params):
                    if not enable_kvcached() or getattr(self, "disable", False):
                        return original_evict(self, params)

                    tok_alloc = getattr(self, "token_to_kv_pool_allocator", None)
                    if tok_alloc is None or not hasattr(tok_alloc, "kvcached_allocator"):
                        return original_evict(self, params)

                    try:
                        num_tokens = int(getattr(params, "num_tokens"))
                        is_params_obj = True
                    except Exception:
                        try:
                            num_tokens = int(params)
                            is_params_obj = False
                        except Exception:
                            return original_evict(self, params)

                    start_time = time.perf_counter()
                    # Provisional completion leases are preemptible CMM
                    # entitlements. Exact scopes selected by the latest PL
                    # retention plan remain protected.
                    if is_feature_enabled(FEATURE_AME_SEMANTIC_RETENTION):
                        preempt_provisional_semantic_session_protection(
                            self, num_tokens
                        )
                    if hasattr(self, "evictable_leaves"):
                        leaves = list(getattr(self, "evictable_leaves") or [])
                    elif hasattr(self, "_collect_leaves"):
                        leaves = self._collect_leaves()
                    else:
                        return original_evict(self, params)
                    eviction_heap = [
                        (self.eviction_strategy.get_priority(node), node) for node in leaves
                    ]
                    heapq.heapify(eviction_heap)
                    queued = {id(node) for node in leaves}
                    removed: set[int] = set()

                    def _attached_leaf(node: Any) -> bool:
                        if id(node) in removed:
                            return False
                        if int(getattr(node, "lock_ref", 1) or 0) != 0:
                            return False
                        if len(getattr(node, "children", {}) or {}) != 0:
                            return False
                        if node is getattr(self, "root_node", None):
                            return False
                        parent = getattr(node, "parent", None)
                        if parent is None:
                            return False
                        children = getattr(parent, "children", {}) or {}
                        child_key_fn = getattr(self, "get_child_key_fn", None)
                        if callable(child_key_fn):
                            try:
                                return children.get(child_key_fn(node.key)) is node
                            except Exception:
                                return False
                        return any(child is node for child in children.values())

                    num_evicted = 0
                    pending_free: list[torch.Tensor] = []
                    while num_evicted < num_tokens and eviction_heap:
                        _priority, x = heapq.heappop(eviction_heap)
                        if not _attached_leaf(x):
                            continue

                        val = getattr(x, "value", None)
                        if isinstance(val, torch.Tensor) and val.numel() > 0:
                            pending_free.append(val.to(dtype=torch.int64, copy=False))
                            num_evicted += int(val.numel())
                        else:
                            tok_alloc.free(x.value)
                            num_evicted += len(x.value)

                        parent = x.parent
                        self._delete_leaf(x)
                        removed.add(id(x))

                        if (
                            parent is not None
                            and parent is not getattr(self, "root_node", None)
                            and id(parent) not in queued
                            and _attached_leaf(parent)
                        ):
                            new_priority = self.eviction_strategy.get_priority(parent)
                            heapq.heappush(eviction_heap, (new_priority, parent))
                            queued.add(id(parent))

                        self._record_remove_event(x)

                    if pending_free:
                        if len(pending_free) == 1:
                            tok_alloc.free(pending_free[0])
                        else:
                            tok_alloc.free(torch.cat(pending_free))

                    try:
                        self.update_eviction_metrics(num_evicted, start_time)
                    except Exception:
                        pass

                    if is_params_obj:
                        EvictResult = getattr(radix_mod, "EvictResult", None)
                        if EvictResult is not None:
                            try:
                                return EvictResult(num_tokens_evicted=num_evicted)
                            except Exception:
                                pass
                    return int(num_evicted)

                self._mark_as_patched(_wrapped_evict)
                setattr(RadixCache, "evict", _wrapped_evict)
                patched_any = True

        if patched_any:
            self._mark_as_patched(RadixCache, "__kvcached_radix_cache_patch__")
        return patched_any


# Backward-compatible aliases for older imports.
RadixCacheShrinkEvictionPatch = RadixCachePatch
RadixCacheSessionOwnershipPatch = RadixCachePatch
