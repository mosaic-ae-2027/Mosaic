"""
HiRadix cache-specific SGLang patches.

This patch adds a kvcached shrink helper for HiRadixCache. Compared to the
RadixCache shrink eviction, HiRadixCache supports hierarchical cache with an
optional host backup. For shrink, we prefer device-evict (keep host cache) when
possible, and fall back to subtree deletion when host backup is not possible.
"""

from __future__ import annotations

import heapq
import time
import weakref
from collections import defaultdict
from typing import Any

import torch

from kvcached.integration.patch_base import BasePatch
from kvcached.integration.sglang.ame_semantic_retention import (
    protect_provisional_semantic_session,
)
from kvcached.integration.sglang.feature_flags import (
    FEATURE_AME_SEMANTIC_RETENTION,
    FEATURE_SESSION_EVICTION,
    FEATURE_SESSION_OWNERSHIP,
    FEATURE_SESSION_SCHEDULING,
    FEATURE_SHRINK,
    is_feature_enabled,
)
from kvcached.integration.sglang.patches import SGLANG_ALL_RANGE
from kvcached.integration.sglang.session_kvcache_helpers import (
    SessionAwareStrategy,
    apply_session_completion_protection,
    clear_session_metadata,
    clone_session_membership_for_split,
    register_session_on_path,
    replace_session_path,
    node_ownership_provenance,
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
from kvcached.integration.version_utils import VersionAwarePatch, version_range
from kvcached.utils import get_kvcached_logger

logger = get_kvcached_logger()
def _get_evict_priority(cache: Any, node: Any) -> Any:
    strategy = getattr(cache, "eviction_strategy", None)
    if strategy is None or not isinstance(strategy, SessionAwareStrategy):
        return ()
    try:
        priority = strategy.get_priority(node)
    except Exception:
        return ()
    return priority if isinstance(priority, tuple) else (priority,)


def _write_backup_tp(cache: Any, node: Any, write_back: bool = False) -> int:
    """Commit a host backup only when every TP rank obtained host slots.

    If any rank fails the initial ``mem_pool_host.alloc``, all ranks release
    any local allocation, run ``_deterministic_evict_host`` in lockstep, and
    retry ``alloc`` + consensus once (matching native ``HiRadixCache.write_backup``
    so large grown prefixes do not remain ``backuped=False`` and block all
    descendant turns from host backup).
    """
    tp_group = getattr(cache, "tp_group", None)
    use_tp_sync = (
        tp_group is not None
        and int(getattr(cache, "tp_world_size", 1) or 1) > 1
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    )
    if (
        not write_back
        and getattr(node, "parent", None) is not getattr(cache, "root_node", None)
        and not getattr(getattr(node, "parent", None), "backuped", False)
    ):
        return 0
    val = getattr(node, "value", None)
    if val is None or len(val) == 0:
        return 0
    cc = cache.cache_controller
    reduce_group = getattr(tp_group, "cpu_group", tp_group) if use_tp_sync else None

    def _try_alloc_consensus() -> Any:
        indices = cc.mem_pool_host.alloc(len(val))
        if not use_tp_sync:
            return indices
        ok = torch.tensor(int(indices is not None), dtype=torch.int32)
        torch.distributed.all_reduce(
            ok,
            op=torch.distributed.ReduceOp.MIN,
            group=reduce_group,
        )
        if not ok.item():
            if indices is not None:
                cc.mem_pool_host.free(indices)
            return None
        return indices

    host_indices = _try_alloc_consensus()
    if host_indices is None:
        freed = _deterministic_evict_host(cache, len(val))
        if freed > 0:
            host_indices = _try_alloc_consensus()
        if host_indices is None:
            return 0

    from sglang.srt.managers.cache_controller import CacheOperation

    cc.write_queue.append(CacheOperation(host_indices, val, node.id))
    cc.start_writing()
    node.host_value = host_indices.clone()
    track_fn = getattr(cache, "_track_write_through_node", None)
    if callable(track_fn):
        track_fn(node, len(node.key))
    else:
        cache.ongoing_write_through[node.id] = node
    if not write_back:
        cache.inc_lock_ref(node)
    return len(host_indices)


def _deterministic_evict_host(
    cache: Any,
    num_tokens: int,
    time_exceeded_fn: Any = None,
) -> int:
    """Deterministic host eviction using node-id-based sort keys.

    This function frees host memory by evicting host-only leaf nodes from the
    radix tree. It uses the active eviction strategy priority and then
    deterministic ``(token_len, node_id)`` tie-breakers, so TP ranks evict the
    same set of nodes and keep tree structure aligned.

    Used by:
      - ``_kvcached_evict_pages_for_shrink_impl`` (shrink-induced host eviction)
      - ``_wrapped_evict_host`` (normal host eviction under TP)
    """
    if num_tokens <= 0:
        return 0
    cc = getattr(cache, "cache_controller", None)
    if cc is None:
        return 0

    root = getattr(cache, "root_node", None)
    if root is None:
        return 0

    def _stable_child_key(x: Any) -> tuple[str, str]:
        return (type(x).__name__, repr(x))

    def _host_leaf(node: Any) -> bool:
        if getattr(node, "value", None) is not None:
            return False
        if node == root:
            return False
        if getattr(node, "host_value", None) is None:
            return False
        if int(getattr(node, "host_ref_counter", 0) or 0) > 0:
            return False
        children = getattr(node, "children", None)
        try:
            if children and len(children) > 0:
                return False
        except Exception:
            return False
        return True

    # Collect host-only leaves and build a deterministic heap.
    heap: list[tuple[Any, int, int, Any]] = []
    stack: list[Any] = list(getattr(root, "children", {}).values())
    while stack:
        n = stack.pop()
        if _host_leaf(n):
            try:
                tok = int(len(getattr(n, "host_value")))
            except Exception:
                tok = 0
            try:
                nid = int(getattr(n, "id"))
            except Exception:
                nid = 0
            heapq.heappush(heap, (_get_evict_priority(cache, n), tok, nid, n))
            continue

        children = getattr(n, "children", None)
        if isinstance(children, dict):
            items = list(children.items())
            items.sort(key=lambda kv: _stable_child_key(kv[0]))
            stack.extend([c for _k, c in reversed(items)])
        elif children is not None:
            try:
                child_list = list(children)
            except Exception:
                child_list = []
            child_list.sort(key=lambda c: (type(c).__name__, repr(c)))
            stack.extend(reversed(child_list))

    freed = 0
    while heap and freed < num_tokens:
        if time_exceeded_fn is not None and time_exceeded_fn():
            break
        _priority, tok, _nid, node = heapq.heappop(heap)
        hv = getattr(node, "host_value", None)
        if hv is None:
            continue
        if int(getattr(node, "host_ref_counter", 0) or 0) > 0:
            continue

        try:
            cc.evict_host(hv)
        except Exception:
            try:
                cc.mem_pool_host.free(hv)
            except Exception:
                continue

        try:
            node.host_value = None
        except Exception:
            pass

        # Remove from tree.
        try:
            child_key = cache.get_child_key_fn(node.key)
            parent = getattr(node, "parent", None)
            if parent is not None:
                parent.children.pop(child_key, None)
        except Exception:
            pass

        # Update host leaf status tracking if available.
        try:
            host_leaves = getattr(cache, "evictable_host_leaves", None)
            if host_leaves is not None and node in host_leaves:
                host_leaves.remove(node)
            update_host_leaf = getattr(cache, "_update_host_leaf_status", None)
            if update_host_leaf is not None:
                parent = getattr(node, "parent", None)
                if parent is not None:
                    update_host_leaf(parent)
        except Exception:
            pass

        freed += int(tok)

        # Parent might become a host leaf if it is evicted and has no children.
        parent = getattr(node, "parent", None)
        while parent is not None and parent != root:
            if getattr(parent, "value", None) is not None:
                break
            if getattr(parent, "host_value", None) is None:
                break
            if int(getattr(parent, "host_ref_counter", 0) or 0) > 0:
                break
            try:
                if len(getattr(parent, "children", {})) != 0:
                    break
            except Exception:
                break
            try:
                ptok = int(len(getattr(parent, "host_value")))
            except Exception:
                ptok = 0
            try:
                pid = int(getattr(parent, "id"))
            except Exception:
                pid = 0
            heapq.heappush(
                heap,
                (_get_evict_priority(cache, parent), ptok, pid, parent),
            )
            parent = getattr(parent, "parent", None)

    return int(freed)


def _kvcached_evict_pages_for_shrink_impl(
    cache, target_num_pages: int, *, _preview_only: bool = False
) -> int | ShrinkReclaimPreview:
    """Evict HiRadixCache entries (not in compute) to help kvcached shrink succeed.

    Goal: free whole kvcached physical pages to satisfy shrink.

    Strategy (page-aware + lock-aware + host-friendly + TP-safe):
      1) Identify "fully releasable" pages: pages fully covered by device-resident
         radix nodes and without any blocks belonging to locked nodes (lock_ref > 0).
      2) If there are more fully releasable pages than needed, choose the subset
         with the lowest eviction cost (estimated by subtree token count).
         Otherwise, evict all fully releasable pages.
      3) Evict nodes in wave-based batches with TP synchronization:
           - Each wave: pop all current leaf candidates from the heap, attempt
             host backup locally (per-rank), then synchronize backup success via
             all_reduce(MIN) across TP ranks.
           - If ALL ranks succeeded: evict device blocks and keep the node as
             host-backed (value=None, host_value set).
           - If ANY rank failed: ALL ranks delete the node (rollback any
             successful backup first) to keep tree structure identical.
           - Parents exposed as new leaves are pushed to the heap for the next
             wave.

    TP determinism:
      - Host backup is per-rank (host memory is independent), so backup
        success/failure can differ across ranks. Without synchronization this
        causes tree-structure divergence, inconsistent match_prefix results,
        divergent block allocations, and eventual deadlock.
      - The wave + all_reduce(MIN) pattern ensures every keep-vs-delete
        decision is identical across all TP ranks, at the cost of one
        all_reduce per wave (typically 1-2 waves per round).
      - prefer_evict_host=False is used during backup attempts to prevent
        _evict_host_deterministic from making per-rank tree mutations.
      - When tp_size == 1 no distributed communication is performed.

    Notes:
      - Best-effort and time-bounded.
      - All ordering uses block-id-derived keys for cross-rank stability.
      - Never leave a node as evicted-but-not-backuped in the tree (it breaks
        HiRadixCache.match_prefix assumptions).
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
        requested = (
            0 if current is None else max(0, int(current) - int(target_num_pages))
        )
        return ShrinkReclaimPreview(
            status=status,
            target_num_pages=int(target_num_pages),
            current_inuse_pages=current,
            requested_reclaim_pages=requested,
            feasible_reclaim_pages=0,
            requires_running_request_retraction=requested > 0,
            host_backup_may_reduce_recovery_debt=True,
            complete_scan=False,
        )

    if getattr(cache, "disable", False):
        return _unavailable("CACHE_DISABLED")

    tok_alloc = getattr(cache, "token_to_kv_pool_allocator", None)
    allocator = getattr(tok_alloc, "kvcached_allocator", None)
    if allocator is None:
        return _unavailable("ALLOCATOR_UNAVAILABLE")

    page_allocator = allocator.page_allocator
    if getattr(cache, "page_size", 1) != 1:
        # The kvcached SGLang integration is only validated with page_size=1.
        return _unavailable("UNSUPPORTED_CACHE_PAGE_SIZE")

    block_mem_size = int(allocator.block_mem_size)
    rank = _safe_rank()

    # TP synchronization: when tp_size > 1, backup success/failure must be
    # coordinated across ranks to keep the radix tree structure identical.
    tp_size = int(getattr(cache, "tp_world_size", 1) or 1)
    tp_group = getattr(cache, "tp_group", None) if tp_size > 1 else None
    if _preview_only and tp_size > 1:
        return _unavailable(
            "TP_AGGREGATED_PREVIEW_UNIMPLEMENTED",
            int(page_allocator.get_num_inuse_pages()),
        )

    # Time budget and multi-round loop are defensive: freeing may be partial due
    # to internal fragmentation and/or eviction constraints.
    max_rounds = 5
    max_time_ms = 1500.0
    start_time = time.perf_counter()

    def _time_exceeded() -> bool:
        return (time.perf_counter() - start_time) * 1000 >= max_time_ms

    def _stable_child_key(x: Any) -> tuple[str, str]:
        # Keys may be custom objects; keep sort stable without relying on __lt__.
        return (type(x).__name__, repr(x))

    def _is_device_leaf(node: Any) -> bool:
        if getattr(node, "value", None) is None:
            return False
        if node == getattr(cache, "root_node", None):
            return False
        children = getattr(node, "children", None)
        if not children:
            return True
        try:
            child_values = children.values() if isinstance(children, dict) else list(children)
        except Exception:
            child_values = []
        for c in child_values:
            if getattr(c, "value", None) is not None:
                return False
        return True

    def _get_allocated_by_page() -> dict[int, int]:
        allocated_by_page: dict[int, int] = {}
        for page in list(getattr(allocator, "full_pages", {}).values()) + list(
            getattr(allocator, "avail_pages", {}).values()
        ):
            num_kv_blocks = getattr(page, "num_kv_blocks", None)
            if num_kv_blocks is None:
                continue
            allocated = int(num_kv_blocks) - int(page.num_free_blocks())
            if allocated > 0:
                allocated_by_page[int(page.page_id)] = int(allocated)
        return allocated_by_page

    def _iter_nodes_postorder_device() -> list[Any]:
        """Postorder traversal over device-resident nodes only (value is not None)."""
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
                    if getattr(child, "value", None) is not None:
                        stack.append(child)
            elif children is not None:
                try:
                    child_list = list(children)
                except Exception:
                    child_list = []
                child_list.sort(key=lambda c: (type(c).__name__, repr(c)))
                for child in reversed(child_list):
                    if getattr(child, "value", None) is not None:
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

    def _try_backup_to_host(node: Any, prefer_evict_host: bool) -> bool:
        """Best-effort device->host backup for one node.

        Returns True if node.host_value is set (backuped), otherwise False.
        """
        if getattr(node, "host_value", None) is not None:
            return True
        val = getattr(node, "value", None)
        if val is None:
            return False

        cc = getattr(cache, "cache_controller", None)
        if cc is None:
            return False

        # Use a negative tag to mark shrink-induced writes. This avoids
        # interfering with ongoing_write_through and lock_ref management.
        try:
            tag_id = -(int(getattr(node, "id")) + 1)
        except Exception:
            tag_id = -1

        host_indices = cc.write(device_indices=val, node_id=int(tag_id))
        if host_indices is None and prefer_evict_host:
            # Host memory is per-rank. This eviction must be deterministic; we
            # implement a best-effort deterministic eviction below.
            _evict_host_deterministic(int(len(val)))
            host_indices = cc.write(device_indices=val, node_id=int(tag_id))

        if host_indices is None:
            return False

        # Wait for the corresponding ack to ensure host KV is ready before
        # freeing device blocks. If we can't find a matching ack, treat it as
        # failure and free the allocated host indices to avoid leaks.
        found = False
        try:
            for _start, finish_event, ack_list in reversed(cc.ack_write_queue):
                try:
                    if int(tag_id) in ack_list:
                        finish_event.synchronize()
                        found = True
                        break
                except Exception:
                    continue
        except Exception:
            found = False

        if not found:
            try:
                cc.mem_pool_host.free(host_indices)
            except Exception:
                pass
            return False

        try:
            node.host_value = host_indices
        except Exception:
            try:
                cc.mem_pool_host.free(host_indices)
            except Exception:
                pass
            return False
        return True

    def _evict_host_deterministic(num_tokens: int) -> int:
        """Best-effort deterministic host eviction to free host slots."""
        return _deterministic_evict_host(cache, num_tokens, _time_exceeded)

    def _subtree_has_protected_host(node: Any) -> bool:
        """Return True if subtree contains host nodes protected from eviction."""
        stack: list[Any] = [node]
        while stack:
            n = stack.pop()
            if int(getattr(n, "host_ref_counter", 0) or 0) > 0:
                return True
            children = getattr(n, "children", None)
            if isinstance(children, dict):
                stack.extend(children.values())
            elif children is not None:
                try:
                    stack.extend(list(children))
                except Exception:
                    pass
        return False

    def _free_host_subtree(node: Any) -> None:
        """Free host_value for all evicted descendants (best-effort)."""
        cc = getattr(cache, "cache_controller", None)
        if cc is None:
            return

        host_tensors: list[torch.Tensor] = []
        stack: list[Any] = list(getattr(node, "children", {}).values())
        while stack:
            n = stack.pop()
            hv = getattr(n, "host_value", None)
            if hv is not None:
                if int(getattr(n, "host_ref_counter", 0) or 0) == 0:
                    host_tensors.append(hv)
                try:
                    n.host_value = None
                except Exception:
                    pass
            children = getattr(n, "children", None)
            if isinstance(children, dict):
                stack.extend(children.values())
            elif children is not None:
                try:
                    stack.extend(list(children))
                except Exception:
                    pass

        if host_tensors:
            try:
                cc.mem_pool_host.free(torch.cat(host_tensors))
            except Exception:
                try:
                    for t in host_tensors:
                        cc.mem_pool_host.free(t)
                except Exception:
                    pass

    def _rollback_host_backup(node: Any) -> None:
        """Undo a host backup that was made during this shrink wave.

        When TP consensus decides to DELETE a node but this rank successfully
        backed it up, we must free the host allocation to avoid leaks.
        """
        hv = getattr(node, "host_value", None)
        if hv is None:
            return
        cc = getattr(cache, "cache_controller", None)
        if cc is not None:
            try:
                cc.mem_pool_host.free(hv)
            except Exception:
                pass
        try:
            node.host_value = None
        except Exception:
            pass

    total_freed_pages = 0
    for round_idx in range(max_rounds):
        round_start = time.perf_counter()
        skip_round = False

        if _time_exceeded():
            skip_round = True

        before_inuse = 0
        if not skip_round:
            before_inuse = int(page_allocator.get_num_inuse_pages())
            if before_inuse <= int(target_num_pages):
                if _preview_only:
                    return ShrinkReclaimPreview(
                        status="NOOP",
                        target_num_pages=int(target_num_pages),
                        current_inuse_pages=before_inuse,
                        requested_reclaim_pages=0,
                        feasible_reclaim_pages=0,
                        host_backup_may_reduce_recovery_debt=True,
                        complete_scan=True,
                    )
                skip_round = True

        pages_needed = 0
        allocated_by_page: dict[int, int] = {}
        if not skip_round:
            pages_needed = before_inuse - int(target_num_pages)
            allocated_by_page = _get_allocated_by_page()
            if not allocated_by_page:
                skip_round = True

        postorder_nodes: list[Any] = []
        if not skip_round:
            postorder_nodes = _iter_nodes_postorder_device()
            if not postorder_nodes:
                skip_round = True

        # Compute subtree token count and "contains locked node" flags.
        subtree_tokens: dict[Any, int] = {}
        subtree_has_lock: dict[Any, bool] = {}
        if not skip_round:
            for node in postorder_nodes:
                total = _node_token_len(node)
                has_lock = int(getattr(node, "lock_ref", 0) or 0) > 0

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
                    if getattr(child, "value", None) is None:
                        continue
                    total += int(subtree_tokens.get(child, 0))
                    if subtree_has_lock.get(child, False):
                        has_lock = True

                subtree_tokens[node] = int(total)
                subtree_has_lock[node] = bool(has_lock)
                if _time_exceeded():
                    skip_round = True
                    break

        # Exclude pages that contain pinned blocks (e.g., reserved null block).
        excluded_pages: set[int] = set()
        selection = None
        if not skip_round:
            null_block = getattr(allocator, "null_block", None)
            if null_block:
                try:
                    null_pid = int(page_allocator.get_page_id(int(null_block[0]), block_mem_size))
                    excluded_pages.add(null_pid)
                except Exception:
                    pass

            selection = select_releasable_pages(
                allocated_by_page=allocated_by_page,
                postorder_nodes=postorder_nodes,
                page_counts_for_node=lambda node: (
                    None
                    if (info := _get_node_info(node)) is None
                    else info[1]
                ),
                node_locked=lambda node: int(getattr(node, "lock_ref", 0) or 0) > 0,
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
            if not selection.complete_scan or not selection.selected:
                if _preview_only:
                    return ShrinkReclaimPreview(
                        status=(
                            "INCOMPLETE_SCAN"
                            if not selection.complete_scan
                            else "INSUFFICIENT_EVICTABLE_ONLY"
                        ),
                        target_num_pages=int(target_num_pages),
                        current_inuse_pages=before_inuse,
                        requested_reclaim_pages=pages_needed,
                        feasible_reclaim_pages=len(selection.selected),
                        selected_page_ids=selection.selected_page_ids,
                        requires_running_request_retraction=True,
                        host_backup_may_reduce_recovery_debt=True,
                        complete_scan=selection.complete_scan,
                    )
                skip_round = True

        selected_pages_set: set[int] = set()
        remaining: dict[int, int] = {}
        in_target: set[Any] = set()
        candidates: list[tuple[tuple[int, ...], int, Any]] = []
        pushed: set[Any] = set()

        if not skip_round:
            assert selection is not None
            selected = selection.selected
            selected_pages = [item.page_id for item in selected]
            selected_pages_set = set(selected_pages)
            remaining = {pid: int(allocated_by_page[pid]) for pid in selected_pages}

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
                include_node=lambda node: getattr(node, "value", None) is not None,
                token_count_for_node=lambda node: int(
                    (_get_node_info(node) or (0, {}, (), 0))[0]
                ),
                node_order_key=_node_order,
                node_physical_signature=_node_signature,
                resource_scopes_for_node=_node_scopes,
                ownership_provenance_for_node=node_ownership_provenance,
            )
            protected_host_uncertainty = any(
                _subtree_has_protected_host(group.root_node)
                for group in state_groups
            )
            enough = len(selected) >= pages_needed and bool(state_groups)
            if _preview_only:
                status = (
                    "HOST_OUTCOME_UNCERTAIN"
                    if protected_host_uncertainty
                    else (
                        "EXACT_EVICTABLE_ONLY"
                        if enough
                        else "INSUFFICIENT_EVICTABLE_ONLY"
                    )
                )
                return ShrinkReclaimPreview(
                    status=status,
                    target_num_pages=int(target_num_pages),
                    current_inuse_pages=before_inuse,
                    requested_reclaim_pages=pages_needed,
                    feasible_reclaim_pages=len(selected),
                    selected_page_ids=tuple(selected_pages),
                    state_groups=state_groups,
                    requires_running_request_retraction=not enough,
                    host_backup_may_reduce_recovery_debt=True,
                    complete_scan=True,
                )

            in_target = {
                node for group in state_groups for node in group.nodes
            }
            device_leaves = [node for node in in_target if _is_device_leaf(node)]

            def _push(node: Any) -> None:
                if node in pushed:
                    return
                if node not in in_target:
                    return
                if int(getattr(node, "lock_ref", 1) or 0) != 0:
                    return
                if not _is_device_leaf(node):
                    return
                info = _get_node_info(node)
                if info is None:
                    return
                _num_blocks, _counts, sort_key, tie64 = info
                heapq.heappush(candidates, (sort_key, tie64, node))
                pushed.add(node)

            for node in device_leaves:
                _push(node)

        # --- TP-synced gate: all ranks must agree to enter the wave loop ---
        # Without this gate, one rank could skip candidate building (due to
        # time budget or structural differences) while the other proceeds to
        # wave-loop all_reduce calls, causing a collective mismatch deadlock.
        if tp_size > 1 and tp_group is not None:
            _can_enter = torch.tensor(
                [0 if skip_round else 1], dtype=torch.int32, device="cpu"
            )
            torch.distributed.all_reduce(
                _can_enter, op=torch.distributed.ReduceOp.MIN, group=tp_group
            )
            if int(_can_enter.item()) == 0:
                if not skip_round:
                    logger.debug(
                        f"[hi-shrink-evict] rank={rank} round={round_idx} "
                        f"skipped by TP gate (peer not ready)"
                    )
                break
        elif skip_round:
            break

        num_nodes_evicted = 0
        pending_free: list[torch.Tensor] = []
        pending_free_blocks = 0
        root_node = getattr(cache, "root_node", None)

        # Block budget: cap the total blocks freed to prevent over-eviction.
        # When subtrees span non-selected pages, freeing all blocks can
        # release far more pages than targeted. Use a 1.5x safety margin
        # over the exact need to allow for partial-page fragmentation.
        _blocks_per_page = int(page_allocator.page_size // block_mem_size) if block_mem_size > 0 else 1
        max_free_blocks = int(pages_needed * _blocks_per_page * 1.5) if pages_needed > 0 else 0

        # Wave-based eviction with TP synchronization.
        #
        # Each wave: drain current heap → try host backup locally →
        # all_reduce(MIN) for TP consensus → execute keep/delete uniformly.
        # Within a wave, newly exposed parents are pushed to the heap for
        # the next wave. This guarantees identical tree mutations across
        # TP ranks because every keep-vs-delete decision is agreed upon.
        while True:
            # TP-synced wave continuation: all ranks agree to proceed.
            if tp_size > 1 and tp_group is not None:
                _want_wave = int(
                    bool(remaining) and bool(candidates) and not _time_exceeded()
                )
                _wave_sync = torch.tensor(
                    [_want_wave], dtype=torch.int32, device="cpu"
                )
                torch.distributed.all_reduce(
                    _wave_sync,
                    op=torch.distributed.ReduceOp.MIN,
                    group=tp_group,
                )
                if int(_wave_sync.item()) == 0:
                    break
            else:
                if not remaining or not candidates or _time_exceeded():
                    break
            # --- Pop all current candidates into a deterministic wave ---
            wave_nodes: list[Any] = []
            while candidates:
                _sort_key, _tie64, node = heapq.heappop(candidates)
                if node not in in_target:
                    continue
                if int(getattr(node, "lock_ref", 1) or 0) != 0:
                    continue
                if not _is_device_leaf(node):
                    continue
                if getattr(node, "parent", None) is None:
                    continue
                if _get_node_info(node) is None:
                    continue
                if getattr(node, "value", None) is None:
                    continue
                wave_nodes.append(node)
            # Do NOT break when wave_nodes is empty: other TP ranks may have
            # non-empty waves.  Phase 2 handles the size mismatch via the
            # counts all_reduce; the next wave gate will exit because
            # candidates is now drained.

            # --- Phase 1: local backup attempt (per-rank) ---
            # Use prefer_evict_host=False to avoid _evict_host_deterministic
            # which mutates the tree in a per-rank manner.
            local_flags: list[int] = []
            newly_backed: list[bool] = []
            for node in wave_nodes:
                if getattr(node, "host_value", None) is not None:
                    local_flags.append(1)
                    newly_backed.append(False)
                else:
                    backed = _try_backup_to_host(node, prefer_evict_host=False)
                    local_flags.append(1 if backed else 0)
                    newly_backed.append(backed)

            # --- Phase 2: TP consensus via all_reduce(MIN) ---
            if tp_size > 1 and tp_group is not None:
                # First, verify all ranks have the same wave size. If the
                # tree has already diverged (e.g. from a prior unsynchronized
                # shrink), wave_nodes lengths may differ and a direct
                # all_reduce on the flags tensor would crash.
                local_count = len(local_flags)
                counts_tensor = torch.tensor(
                    [local_count, local_count], dtype=torch.int32, device="cpu"
                )
                torch.distributed.all_reduce(
                    counts_tensor,
                    op=torch.distributed.ReduceOp.MIN,
                    group=tp_group,
                )
                counts_tensor[1] = local_count
                torch.distributed.all_reduce(
                    counts_tensor,
                    op=torch.distributed.ReduceOp.MAX,
                    group=tp_group,
                )
                min_count = int(counts_tensor[0].item())
                max_count = int(counts_tensor[1].item())

                if min_count == max_count and min_count > 0:
                    # All ranks agree on wave size — safe to all_reduce.
                    flags_tensor = torch.tensor(
                        local_flags, dtype=torch.int32, device="cpu"
                    )
                    torch.distributed.all_reduce(
                        flags_tensor,
                        op=torch.distributed.ReduceOp.MIN,
                        group=tp_group,
                    )
                    consensus = flags_tensor.tolist()
                elif min_count == max_count:
                    # All ranks have empty waves — nothing to do.
                    consensus = []
                else:
                    # Wave size mismatch: block-to-page mappings differ across
                    # ranks (e.g. after load_back allocated different blocks).
                    # Do NOT use always-delete — each rank would delete
                    # different nodes (from different page selections),
                    # making the divergence worse.
                    # Instead, skip this wave entirely. Rollback any host
                    # backups made in phase 1, then break out of the wave
                    # loop. The outer round loop will retry.
                    if rank == 0:
                        logger.warning(
                            f"[hi-shrink-evict] TP wave size mismatch "
                            f"(min={min_count} max={max_count} "
                            f"local={local_count}). "
                            f"Skipping wave (not using always-delete to "
                            f"avoid worsening divergence)."
                        )
                    for idx in range(local_count):
                        if newly_backed[idx]:
                            _rollback_host_backup(wave_nodes[idx])
                    # Clear remaining and candidates to exit wave loop
                    # via the TP-synced gate (not a raw break).
                    remaining.clear()
                    candidates.clear()
                    consensus = []
                    wave_nodes = []
            else:
                consensus = local_flags

            # --- Phase 3: execute decisions uniformly across ranks ---
            wave_keep = 0
            wave_delete = 0
            for idx, node in enumerate(wave_nodes):
                if not remaining:
                    break
                if max_free_blocks > 0 and pending_free_blocks >= max_free_blocks:
                    break
                keep = int(consensus[idx]) == 1
                parent = getattr(node, "parent", None)
                info = _get_node_info(node)
                if info is None:
                    continue
                _num_blocks, counts, _sort_key2, _tie64b = info
                val = getattr(node, "value", None)
                if val is None:
                    continue

                if keep:
                    # All ranks agree: evict device, keep host-backed node.
                    notify_session_node_device_evicted(cache, node, len(val))
                    pending_free.append(val)
                    pending_free_blocks += int(len(val))
                    try:
                        cache.evictable_size_ -= int(len(val))
                    except Exception:
                        pass
                    node.value = None
                    try:
                        cache._update_leaf_status(node)
                    except Exception:
                        pass
                    try:
                        cache._update_host_leaf_status(node)
                    except Exception:
                        pass
                    try:
                        cache._update_leaf_status(parent)
                    except Exception:
                        pass
                    wave_keep += 1
                else:
                    # All ranks agree: delete subtree.
                    # Free device blocks first, then remove from tree.
                    _rollback_host_backup(node)
                    if _subtree_has_protected_host(node):
                        continue
                    _free_host_subtree(node)
                    # Free device blocks before _delete_leaf, because
                    # _delete_leaf only removes the node from the tree
                    # structure — it does NOT free device blocks.
                    pending_free.append(val)
                    pending_free_blocks += int(len(val))
                    try:
                        cache._delete_leaf(node)
                        cache._record_remove_event(node)
                    except Exception:
                        try:
                            cache._delete_leaf(node)
                        except Exception:
                            pass
                    wave_delete += 1
                    pending_free_blocks += int(len(val))

                num_nodes_evicted += 1
                for pid, cnt in counts.items():
                    if pid in remaining:
                        remaining[pid] -= int(cnt)
                        if remaining[pid] <= 0:
                            del remaining[pid]

                # Push parents that become device-leaves for next wave.
                p = parent
                while (
                    p is not None
                    and p != root_node
                    and p in in_target
                    and int(getattr(p, "lock_ref", 1) or 0) == 0
                    and _is_device_leaf(p)
                ):
                    _push(p)
                    p = getattr(p, "parent", None)

            # Flush pending frees after each wave so actual page counts
            # update. This prevents over-eviction: we can check whether
            # the target is already reached before starting the next wave.
            if pending_free:
                try:
                    if len(pending_free) == 1:
                        tok_alloc.free(pending_free[0])
                    else:
                        tok_alloc.free(torch.cat(pending_free))
                except Exception:
                    try:
                        for t in pending_free:
                            tok_alloc.free(t)
                    except Exception:
                        pass
                pending_free.clear()
                pending_free_blocks = 0

                # Early termination: if actual inuse pages already at or
                # below target, clear remaining so the wave gate exits
                # via TP-synced path (not a raw break, which would
                # deadlock on the next all_reduce).
                if int(page_allocator.get_num_inuse_pages()) <= int(target_num_pages):
                    remaining.clear()
                    candidates.clear()

        free_ms = 0.0
        # Flush any stragglers left from the last wave.
        if pending_free:
            free_start = time.perf_counter()
            try:
                if len(pending_free) == 1:
                    tok_alloc.free(pending_free[0])
                else:
                    tok_alloc.free(torch.cat(pending_free))
            except Exception:
                try:
                    for t in pending_free:
                        tok_alloc.free(t)
                except Exception:
                    pass
            free_ms = (time.perf_counter() - free_start) * 1000

        after_inuse = int(page_allocator.get_num_inuse_pages())
        freed = before_inuse - after_inuse
        if rank == 0:
            logger.debug(
                f"[hi-shrink-evict] round={round_idx} before_inuse={before_inuse} "
                f"after_inuse={after_inuse} target={target_num_pages} "
                f"selected_pages={sorted(selected_pages_set)} freed_pages={freed} "
                f"evicted_nodes={num_nodes_evicted} free_ms={free_ms:.1f} "
                f"round_ms={(time.perf_counter() - round_start) * 1000:.1f}"
            )

        # TP-synced end-of-round: all ranks must agree to continue.
        _should_next = int(freed > 0 or num_nodes_evicted > 0)
        if tp_size > 1 and tp_group is not None:
            _next_gate = torch.tensor(
                [_should_next], dtype=torch.int32, device="cpu"
            )
            torch.distributed.all_reduce(
                _next_gate, op=torch.distributed.ReduceOp.MIN, group=tp_group
            )
            _should_next = int(_next_gate.item())
        if not _should_next:
            break
        total_freed_pages += int(freed)

    if _preview_only:
        current = int(page_allocator.get_num_inuse_pages())
        return _unavailable("NO_COMPLETE_EVICTABLE_PLAN", current)
    return int(total_freed_pages)


class HiRadixCachePatch(VersionAwarePatch, BasePatch):
    """Patch HiRadixCache with shrink eviction and session ownership support."""

    library = "sglang"
    target_module = "sglang.srt.mem_cache.hiradix_cache"
    target_class = "HiRadixCache"
    patch_name = "hiradix_cache_patch"

    def apply(self, hiradix_mod) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_hiradix_cache(hiradix_mod)

    @version_range(SGLANG_ALL_RANGE)
    def patch_hiradix_cache(self, hiradix_mod) -> bool:
        HiRadixCache = self._get_target_class(hiradix_mod)
        if HiRadixCache is None:
            return False

        if self._is_already_patched(HiRadixCache, "__kvcached_hiradix_cache_patch__"):
            return True

        shrink_enabled = is_feature_enabled(FEATURE_SHRINK)
        ownership_enabled = is_feature_enabled(FEATURE_SESSION_OWNERSHIP)
        semantic_retention_enabled = is_feature_enabled(FEATURE_AME_SEMANTIC_RETENTION)
        eviction_enabled = is_feature_enabled(FEATURE_SESSION_EVICTION)
        scheduling_enabled = is_feature_enabled(FEATURE_SESSION_SCHEDULING)

        patched_any = False
        original_init = getattr(HiRadixCache, "__init__", None)
        if original_init is None:
            return False

        RadixKey = getattr(hiradix_mod, "RadixKey", None)
        MatchPrefixParams = getattr(hiradix_mod, "MatchPrefixParams", None)
        EvictParams = getattr(hiradix_mod, "EvictParams", None)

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

        def _kvcached_evict_pages_for_shrink(cache, target_num_pages: int) -> int:
            return _kvcached_evict_pages_for_shrink_impl(cache, target_num_pages)

        def _kvcached_preview_pages_for_shrink(
            cache, target_num_pages: int
        ) -> ShrinkReclaimPreview:
            result = _kvcached_evict_pages_for_shrink_impl(
                cache, target_num_pages, _preview_only=True
            )
            assert isinstance(result, ShrinkReclaimPreview)
            return result

        def _mark_req_session_path(self, req: Any) -> Any:
            session_id = getattr(req, "session_id", None)
            if not session_id or RadixKey is None or MatchPrefixParams is None:
                return getattr(req, "last_node", None)
            committed_len = int(getattr(req, "kv_committed_len", 0) or 0)
            token_ids = (
                list(getattr(req, "origin_input_ids", []) or [])
                + list(getattr(req, "output_ids", []) or [])
            )[:committed_len]
            if not token_ids:
                return getattr(req, "last_node", None)
            try:
                match_result = self.match_prefix(
                    MatchPrefixParams(
                        key=RadixKey(
                            token_ids=token_ids,
                            extra_key=getattr(req, "extra_key", None),
                            is_bigram=False,
                        )
                    )
                )
                last_node = getattr(match_result, "last_device_node", None)
            except Exception:
                logger.debug("Failed to rematch session path after cache_finished_req", exc_info=True)
                return getattr(req, "last_node", None)
            if last_node is not None:
                replace_fn = getattr(self, "_kvcached_replace_session_path", None)
                if callable(replace_fn):
                    replace_fn(last_node, session_id)
                else:
                    register_fn = getattr(self, "_kvcached_register_session_on_path", None)
                    if callable(register_fn):
                        register_fn(last_node, session_id)
            return last_node

        def _node_has_session_affinity(node: Any) -> bool:
            if node is None:
                return False
            return bool(
                getattr(node, "session_ids", None)
                or getattr(node, "stale_session_ids", None)
            )

        def _load_back_session_prefix(self, last_hit_node: Any, mem_quota: Any = None):
            if (
                not eviction_enabled
                or not _node_has_session_affinity(last_hit_node)
            ):
                return None, None

            start_time = time.perf_counter()
            node = last_hit_node
            nodes_to_load = []
            while node is not None and getattr(node, "evicted", False):
                if not getattr(node, "backuped", False):
                    return None, None
                nodes_to_load.insert(0, node)
                node = getattr(node, "parent", None)

            if node is None or not nodes_to_load:
                return None, None

            ancestor_node = node
            delta = self.inc_lock_ref(ancestor_node)
            try:
                max_tokens = None
                if mem_quota is not None:
                    max_tokens = int(mem_quota) + int(delta)
                    if max_tokens <= 0:
                        return None, None

                selected_nodes = []
                selected_tokens = 0
                for load_node in nodes_to_load:
                    try:
                        node_tokens = int(len(load_node.host_value))
                    except Exception:
                        node_tokens = 0
                    if node_tokens <= 0:
                        continue

                    if max_tokens is None or selected_tokens + node_tokens <= max_tokens:
                        selected_nodes.append(load_node)
                        selected_tokens += node_tokens
                        continue

                    page_size = int(getattr(self, "page_size", 1) or 1)
                    split_len = max_tokens - selected_tokens if max_tokens is not None else 0
                    split_len = split_len // page_size * page_size
                    if split_len <= 0:
                        break
                    if split_len < len(load_node.key):
                        load_node = self._split_node(load_node.key, load_node, split_len)
                        try:
                            self._update_host_leaf_status(load_node)
                            self._update_host_leaf_status(load_node.parent)
                        except Exception:
                            pass
                    selected_nodes.append(load_node)
                    selected_tokens += split_len
                    break

                if not selected_nodes:
                    return None, None

                host_indices = torch.cat([n.host_value for n in selected_nodes])
                min_threshold = 1
                if selected_tokens < min_threshold:
                    return None, None

                device_indices = self.cache_controller.load(
                    host_indices=host_indices,
                    node_id=selected_nodes[-1].id,
                )
                if device_indices is None and EvictParams is not None:
                    self.evict(EvictParams(num_tokens=len(host_indices)))
                    device_indices = self.cache_controller.load(
                        host_indices=host_indices,
                        node_id=selected_nodes[-1].id,
                    )
                if device_indices is None:
                    return None, None

                loaded_last_node = selected_nodes[-1]
                self.ongoing_load_back[loaded_last_node.id] = loaded_last_node
                offset = 0
                for load_node in selected_nodes:
                    length = len(load_node.host_value)
                    load_node.value = device_indices[offset : offset + length]
                    offset += length
                self.evictable_size_ += len(device_indices)
                self.inc_lock_ref(loaded_last_node)

                if getattr(self, "metrics_collector", None) is not None:
                    self.metrics_collector.observe_load_back_duration(
                        time.perf_counter() - start_time
                    )
                    self.metrics_collector.increment_load_back_num_tokens(
                        len(device_indices)
                    )

                return device_indices, loaded_last_node
            finally:
                self.dec_lock_ref(ancestor_node)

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
            setattr(HiRadixCache, "__init__", _wrapped_init)
            patched_any = True

        # Shrink feature: attach eviction helper.
        if shrink_enabled:
            HiRadixCache._kvcached_evict_pages_for_shrink = _kvcached_evict_pages_for_shrink  # type: ignore[attr-defined]
            HiRadixCache._kvcached_preview_pages_for_shrink = _kvcached_preview_pages_for_shrink  # type: ignore[attr-defined]

        # Session feature: attach session methods.
        if ownership_enabled:
            if not hasattr(HiRadixCache, "_kvcached_register_session_on_path"):
                setattr(HiRadixCache, "_kvcached_register_session_on_path", register_session_on_path)
                patched_any = True
            if not hasattr(HiRadixCache, "_kvcached_replace_session_path"):
                setattr(HiRadixCache, "_kvcached_replace_session_path", replace_session_path)
                patched_any = True
            if not hasattr(HiRadixCache, "_kvcached_clear_session_metadata"):
                setattr(HiRadixCache, "_kvcached_clear_session_metadata", clear_session_metadata)
                patched_any = True

        # Session feature: preserve session ownership when a node is split.
        if ownership_enabled:
            original_split = getattr(HiRadixCache, "_split_node", None)
            if original_split is not None and not self._is_already_patched(original_split):

                def _wrapped_split(self, key: Any, child: Any, split_len: int):
                    new_node = original_split(self, key, child, split_len)
                    clone_session_membership_for_split(self, new_node, child)
                    return new_node

                self._mark_as_patched(_wrapped_split)
                setattr(HiRadixCache, "_split_node", _wrapped_split)
                patched_any = True

        # Session feature: refresh the final session path at turn end.
        if (ownership_enabled or eviction_enabled or scheduling_enabled) and not self._is_already_patched(
            HiRadixCache,
            "__kvcached_hiradix_cache_finished_backup_patch__",
        ):
            original_cache_finished = getattr(HiRadixCache, "cache_finished_req", None)
            if original_cache_finished is not None:

                @session_completion_once(original_cache_finished)
                def _wrapped_cache_finished_req(
                    self,
                    req: Any,
                    is_insert: bool = True,
                ):
                    result = original_cache_finished(self, req, is_insert=is_insert)
                    session_id = getattr(req, "session_id", None)
                    if (
                        session_id
                        and not getattr(self, "disable", False)
                        and not getattr(req, "_kvcached_retracting", False)
                    ):
                        # Admission controller must see EVERY request end,
                        # including aborted ones (SGLang's abort path calls
                        # ``release_kv_cache(req, tree_cache, is_insert=False)``
                        # which in turn invokes ``cache_finished_req(is_insert=False)``).
                        # If we gate on ``is_insert`` here, aborted requests
                        # leak their inflight_count — the controller's state
                        # machine will show phantom ACTIVE sessions that never
                        # appear in SGLang's running_batch or waiting_queue.
                        input_len = len(getattr(req, "origin_input_ids", []) or [])
                        output_len = len(getattr(req, "output_ids", []) or [])
                        inserted = is_insert and not getattr(
                            self, "disable_finished_insert", False
                        )
                        last_node = (
                            _mark_req_session_path(self, req)
                            if ownership_enabled and inserted
                            else getattr(req, "last_node", None)
                        )
                        if semantic_retention_enabled:
                            protect_provisional_semantic_session(
                                self, session_id, last_node
                            )
                        if eviction_enabled or scheduling_enabled:
                            update_session_stats_on_completion(
                                self, session_id, _decision_time(self), req=req
                            )
                        if inserted:
                            now = _decision_time(self)
                            if eviction_enabled and not semantic_retention_enabled:
                                apply_session_completion_protection(
                                    self, session_id, last_node, now=now
                                )
                        if scheduling_enabled:
                            update_admission_on_completion(
                                self, session_id, input_len, output_len
                            )
                        if inserted and scheduling_enabled:
                            # Feed the admission controller's resident hint.
                            cached_t = int(
                                getattr(req, "cached_tokens", 0)
                                or getattr(
                                    req, "extend_input_len_after_cache", 0
                                )
                                or 0
                            )
                            new_t = int(
                                getattr(req, "extend_input_len", 0) or 0
                            ) - cached_t
                            if new_t < 0:
                                new_t = 0
                            if cached_t + new_t > 0:
                                record_prefill_cache_hit(
                                    self,
                                    cached_t,
                                    new_t,
                                    session_id=session_id,
                                )
                            sync_session_resident_hint_from_path(
                                self, session_id, last_node
                            )
                    return result

                self._mark_as_patched(_wrapped_cache_finished_req)
                setattr(HiRadixCache, "cache_finished_req", _wrapped_cache_finished_req)
                self._mark_as_patched(
                    HiRadixCache,
                    "__kvcached_hiradix_cache_finished_backup_patch__",
                )
                patched_any = True

        # Session feature: use partial, session-friendly load-back on active/stale session paths.
        if False and eviction_enabled:
            original_load_back = getattr(HiRadixCache, "load_back", None)
            if original_load_back is not None and not self._is_already_patched(original_load_back):

                def _wrapped_load_back(self, node: Any, mem_quota: Any = None):
                    loaded_indices, _loaded_last_node = _load_back_session_prefix(
                        self,
                        node,
                        mem_quota,
                    )
                    if loaded_indices is not None:
                        return loaded_indices
                    return original_load_back(self, node, mem_quota)

                self._mark_as_patched(_wrapped_load_back)
                setattr(HiRadixCache, "load_back", _wrapped_load_back)
                patched_any = True

            original_init_load_back = getattr(HiRadixCache, "init_load_back", None)
            if original_init_load_back is not None and not self._is_already_patched(
                original_init_load_back
            ):

                def _wrapped_init_load_back(
                    self,
                    last_node: Any,
                    host_hit_length: int,
                    mem_quota: Any = None,
                ):
                    _ = host_hit_length
                    loaded_indices, loaded_last_node = _load_back_session_prefix(
                        self,
                        last_node,
                        mem_quota,
                    )
                    if loaded_indices is not None and loaded_last_node is not None:
                        logger.debug(
                            "session-aware load_back loaded %d tokens for node %s",
                            len(loaded_indices),
                            getattr(loaded_last_node, "id", None),
                        )
                        return loaded_indices, loaded_last_node
                    return original_init_load_back(
                        self,
                        last_node,
                        host_hit_length,
                        mem_quota,
                    )

                self._mark_as_patched(_wrapped_init_load_back)
                setattr(HiRadixCache, "init_load_back", _wrapped_init_load_back)
                patched_any = True

        # Shrink feature: tolerate shrink-only write acknowledgements.
        if shrink_enabled:
            original_writing_check = getattr(HiRadixCache, "writing_check", None)
            if original_writing_check is not None and not self._is_already_patched(original_writing_check):

                def _wrapped_writing_check(self, write_back: bool = False):
                    try:
                        cc = getattr(self, "cache_controller", None)
                        if cc is None:
                            return original_writing_check(self, write_back=write_back)

                        if not getattr(self, "ongoing_write_through", None):
                            drained = 0
                            for _start, finish_event, ack_list in list(getattr(cc, "ack_write_queue", [])):
                                try:
                                    if not finish_event.query():
                                        break
                                except Exception:
                                    break
                                try:
                                    if any(int(x) >= 0 for x in ack_list):
                                        break
                                except Exception:
                                    break
                                drained += 1
                            if drained > 0:
                                del cc.ack_write_queue[:drained]
                            return

                        if write_back:
                            while len(self.ongoing_write_through) > 0:
                                for _, finish_event, ack_list in cc.ack_write_queue:
                                    finish_event.synchronize()
                                    for ack_id in ack_list:
                                        self.ongoing_write_through.pop(ack_id, None)
                                cc.ack_write_queue.clear()
                                assert len(self.ongoing_write_through) == 0
                            return

                        finish_count = 0
                        for _, finish_event, _ack_list in cc.ack_write_queue:
                            if not finish_event.query():
                                break
                            finish_count += 1
                        queue_size = torch.tensor(finish_count, dtype=torch.int, device="cpu")
                        if getattr(self, "tp_world_size", 1) > 1:
                            torch.distributed.all_reduce(
                                queue_size,
                                op=torch.distributed.ReduceOp.MIN,
                                group=getattr(self, "tp_group", None),
                            )
                        finish_count = int(queue_size.item())
                        while finish_count > 0:
                            _, finish_event, ack_list = cc.ack_write_queue.pop(0)
                            finish_event.synchronize()
                            for ack_id in ack_list:
                                node = self.ongoing_write_through.pop(ack_id, None)
                                if node is None:
                                    continue
                                self.dec_lock_ref(node)
                                if getattr(self, "enable_storage", False):
                                    self.write_backup_storage(node)
                            finish_count -= 1
                        return
                    except Exception:
                        return original_writing_check(self, write_back=write_back)

                self._mark_as_patched(_wrapped_writing_check)
                setattr(HiRadixCache, "writing_check", _wrapped_writing_check)
                patched_any = True

        if (eviction_enabled or scheduling_enabled) and not self._is_already_patched(
            HiRadixCache,
            "__kvcached_hiradix_evict_backuped_patch__",
        ):
            original_evict_backuped = getattr(HiRadixCache, "_evict_backuped", None)
            if original_evict_backuped is not None:

                def _wrapped_evict_backuped(self, node: Any):
                    notify_session_node_device_evicted(self, node)
                    return original_evict_backuped(self, node)

                setattr(HiRadixCache, "_evict_backuped", _wrapped_evict_backuped)
                self._mark_as_patched(
                    HiRadixCache,
                    "__kvcached_hiradix_evict_backuped_patch__",
                )
                patched_any = True

        # Shrink/session feature: evict_host and write_backup wrappers.
        if shrink_enabled or eviction_enabled:
            original_evict_host = getattr(HiRadixCache, "evict_host", None)
            if original_evict_host is not None and not self._is_already_patched(original_evict_host):

                def _wrapped_evict_host(self, num_tokens: int):
                    if (
                        eviction_enabled
                        and int(getattr(self, "tp_world_size", 1) or 1) > 1
                    ):
                        return _deterministic_evict_host(self, num_tokens)
                    return original_evict_host(self, num_tokens)

                self._mark_as_patched(_wrapped_evict_host)
                setattr(HiRadixCache, "evict_host", _wrapped_evict_host)
                patched_any = True

            original_write_backup = getattr(HiRadixCache, "write_backup", None)
            if original_write_backup is not None and not self._is_already_patched(original_write_backup):

                def _wrapped_write_backup(self, node, write_back=False):
                    if int(getattr(self, "tp_world_size", 1) or 1) > 1:
                        return _write_backup_tp(self, node, write_back=write_back)
                    return original_write_backup(self, node, write_back=write_back)

                self._mark_as_patched(_wrapped_write_backup)
                setattr(HiRadixCache, "write_backup", _wrapped_write_backup)
                patched_any = True

        if patched_any:
            self._mark_as_patched(HiRadixCache, "__kvcached_hiradix_cache_patch__")
        return patched_any


# Backward-compatible aliases for older imports.
HiRadixCacheShrinkEvictionPatch = HiRadixCachePatch
HiRadixCacheSessionOwnershipPatch = HiRadixCachePatch
