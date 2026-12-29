"""Shared helpers for session-scoped KV ownership patches."""

from __future__ import annotations

import collections
import os
import time
import weakref
from functools import wraps
from typing import Any, Optional

from kvcached.utils import get_kvcached_logger

logger = get_kvcached_logger()

_SESSION_TIMEOUT_ENV = "KVCACHED_SGLANG_SESSION_TIMEOUT_S"
_SESSION_DEBUG_ENV = "KVCACHED_SGLANG_SESSION_DEBUG"
_SWEEP_BATCH_SIZE = 8

_PROTECTION_SET_ATTR = "_kvcached_session_protection_set"
OWNERSHIP_VACATED_ATTR = "_kvcached_ownership_vacated"


def request_session_id(req: Any) -> Optional[str]:
    """Read ownership identity without changing native prompt/session semantics."""
    session_id = getattr(req, "session_id", None)
    if session_id:
        return session_id
    params = getattr(req, "session_params", None)
    return params.get("id") if isinstance(params, dict) else getattr(params, "id", None)


def session_completion_once(original: Any) -> Any:
    """Run only the outer cache completion hook across patched inheritance.

    HiRadix inherits Radix's native completion. Both classes have
    cache-specific ownership hooks; invoking the patched base must still do
    native storage work, but must not emit a second lifecycle event.
    """
    def decorate(hook: Any) -> Any:
        @wraps(hook)
        def wrapped(cache: Any, req: Any, *args: Any, **kwargs: Any) -> Any:
            attr = "_kvcached_completion_in_progress"
            if getattr(req, attr, False):
                return original(cache, req, *args, **kwargs)
            previous = getattr(req, attr, None)
            setattr(req, attr, True)
            try:
                return hook(cache, req, *args, **kwargs)
            finally:
                if previous is None:
                    delattr(req, attr)
                else:
                    setattr(req, attr, previous)
        return wrapped
    return decorate


def node_ownership_provenance(node: Any) -> str:
    """Classify cache-local ownership without exposing session identities."""

    if getattr(node, "session_ids", None) or getattr(
        node, "stale_session_ids", None
    ):
        return "ATTRIBUTED"
    if bool(getattr(node, OWNERSHIP_VACATED_ATTR, False)):
        return "VACATED"
    return "UNKNOWN"


def session_debug_enabled() -> bool:
    return os.getenv(_SESSION_DEBUG_ENV, "false").lower() in ("true", "1")


def session_timeout_seconds() -> float:
    raw = os.getenv(_SESSION_TIMEOUT_ENV, "0").strip()
    if not raw:
        return 0.0
    try:
        timeout = float(raw)
    except Exception:
        logger.warning("Invalid %s=%r. Disable session timeout sweep.", _SESSION_TIMEOUT_ENV, raw)
        return 0.0
    return timeout if timeout > 0 else 0.0


def current_gpu_capacity_tokens(tree_cache: Any) -> int:
    """Return the current effective GPU KV capacity in tokens.

    Prefer the kvcached allocator's dynamic physical limit over SGLang's
    static allocator size so admission/protection follow shrink/expand events.
    During an in-progress shrink, use the shrink target instead of the current
    still-too-large limit.
    """
    alloc = getattr(tree_cache, "token_to_kv_pool_allocator", None)
    if alloc is None:
        return 0

    fallback = int(getattr(alloc, "size", 0) or 0)
    kvcached_allocator = getattr(alloc, "kvcached_allocator", None)
    if kvcached_allocator is None:
        return fallback

    token_block_size = int(getattr(alloc, "page_size", 1) or 1)
    if token_block_size <= 0:
        token_block_size = 1

    block_mem_size = int(getattr(kvcached_allocator, "block_mem_size", 0) or 0)
    if block_mem_size <= 0:
        return fallback

    in_shrink = bool(getattr(kvcached_allocator, "in_shrink", False))
    target_blocks = getattr(kvcached_allocator, "target_num_blocks", None)
    blocks = 0
    if in_shrink and target_blocks is not None:
        try:
            blocks = int(target_blocks)
        except Exception:
            blocks = 0
    elif in_shrink:
        cached_target = getattr(kvcached_allocator, "_cached_resize_target", None)
        if cached_target is not None:
            try:
                blocks = int(cached_target) // block_mem_size
            except Exception:
                blocks = 0

    if blocks <= 0:
        mem_size = int(getattr(kvcached_allocator, "mem_size", 0) or 0)
        if mem_size > 0:
            blocks = mem_size // block_mem_size

    if blocks <= 0:
        return fallback

    usable_blocks = blocks
    if bool(getattr(kvcached_allocator, "reserve_null_block", False)):
        usable_blocks -= 1
    if usable_blocks <= 0:
        return 0

    cap = int(usable_blocks) * token_block_size
    if fallback > 0 and not in_shrink:
        cap = min(cap, fallback)
    return cap


def _get_or_create_id_set(node: Any, attr_name: str) -> set[str]:
    values = getattr(node, attr_name, None)
    if values is None:
        values = set()
        setattr(node, attr_name, values)
    return values


def _discard_from_id_set(node: Any, attr_name: str, session_id: str) -> bool:
    values = getattr(node, attr_name, None)
    if not values or session_id not in values:
        return False
    values.discard(session_id)
    if values:
        setattr(node, attr_name, values)
    else:
        setattr(node, attr_name, None)
    return True


def _mark_node_active_for_session(
    node: Any,
    session_id: str,
) -> bool:
    active_ids = _get_or_create_id_set(node, "session_ids")
    before = len(active_ids)
    active_ids.add(session_id)
    _discard_from_id_set(node, "stale_session_ids", session_id)
    setattr(node, OWNERSHIP_VACATED_ATTR, False)
    return len(active_ids) > before


def _mark_node_stale_for_session(
    node: Any,
    session_id: str,
) -> bool:
    changed = _discard_from_id_set(node, "session_ids", session_id)

    stale_ids = _get_or_create_id_set(node, "stale_session_ids")
    before = len(stale_ids)
    stale_ids.add(session_id)
    if len(stale_ids) > before:
        changed = True
    setattr(node, OWNERSHIP_VACATED_ATTR, False)
    return changed


def ensure_cache_session_registry(cache: Any) -> dict[str, weakref.WeakSet[Any]]:
    registry = getattr(cache, "session_to_nodes", None)
    if registry is None:
        registry = {}
        setattr(cache, "session_to_nodes", registry)
    return registry


def register_session_on_path(cache: Any, last_node: Any, session_id: Optional[str]) -> None:
    if not session_id or last_node is None:
        return

    root = getattr(cache, "root_node", None)
    registry = ensure_cache_session_registry(cache)
    node_set = registry.get(session_id)
    if node_set is None:
        node_set = weakref.WeakSet()
        registry[session_id] = node_set

    node = last_node
    touched_nodes = 0
    newly_tagged_nodes = 0
    while node is not None and node is not root:
        if _mark_node_active_for_session(node, session_id):
            newly_tagged_nodes += 1
        try:
            node_set.add(node)
        except TypeError:
            pass
        touched_nodes += 1
        node = getattr(node, "parent", None)

    if session_debug_enabled():
        logger.debug(
            "session_path_register session_id=%s last_node=%s touched_nodes=%d newly_tagged_nodes=%d",
            session_id,
            hex(id(last_node)),
            touched_nodes,
            newly_tagged_nodes,
        )


def clear_session_metadata(cache: Any, session_id: Optional[str]) -> int:
    if not session_id:
        return 0

    registry = getattr(cache, "session_to_nodes", None)
    if not registry:
        return 0

    nodes = registry.pop(session_id, None)
    if not nodes:
        return 0

    tracked_nodes = len(list(nodes))
    cleared = 0
    for node in list(nodes):
        changed = _discard_from_id_set(node, "session_ids", session_id)
        changed = _discard_from_id_set(node, "stale_session_ids", session_id) or changed

        # Membership in session_to_nodes proves that this node was once
        # attributed even if a preceding representation update already
        # removed the direct set entry.  When the final owner closes, retain
        # an identity-free tombstone so a later preview can distinguish
        # program-dead state from missing ownership instrumentation.
        if not getattr(node, "session_ids", None) and not getattr(
            node, "stale_session_ids", None
        ):
            setattr(node, OWNERSHIP_VACATED_ATTR, True)
        else:
            setattr(node, OWNERSHIP_VACATED_ATTR, False)

        if changed:
            cleared += 1
    if session_debug_enabled():
        logger.debug(
            "session_metadata_cleared session_id=%s tracked_nodes=%d cleared_nodes=%d",
            session_id,
            tracked_nodes,
            cleared,
        )
    return cleared


def retire_session_cache(cache: Any, session_id: Optional[str]) -> dict[str, Any]:
    """Release device cache leaves owned only by a terminal session.

    This is the CMM-side operation used by the AME lifecycle experiment.  It
    first removes the closing session's ownership metadata, then prunes only
    unlocked device-only leaves with no remaining active or stale session
    owner.  A host-backed device leaf is evicted from the device but retained
    in the tree; an already host-only leaf is left to HiRadix host eviction.
    This distinction is required because the inherited ``_delete_leaf``
    decrements the GPU evictable counter and is invalid for ``value=None``.
    Shared ancestors and every node protected by another live session are
    preserved.

    The operation is intentionally separate from ordinary ``close_session``
    policy: callers enable it only when a compiled continuation lifecycle has
    authorized state retirement, rather than merely ending an HTTP request.
    """

    result: dict[str, Any] = {
        "schema_version": "ame.kvcached-session-retirement.v1",
        "session_id": session_id,
        "tracked_nodes": 0,
        "metadata_cleared_nodes": 0,
        "retired_nodes": 0,
        "retired_tokens": 0,
        "device_released_host_retained_nodes": 0,
        "retained_host_only_nodes": 0,
        "retained_host_backed_nodes_without_device_evictor": 0,
        "before_inuse_pages": None,
        "after_inuse_pages": None,
        "complete": False,
    }
    if not session_id:
        return result

    registry = getattr(cache, "session_to_nodes", None)
    tracked = list((registry or {}).get(session_id, ()) or ())
    result["tracked_nodes"] = len(tracked)

    token_allocator = getattr(cache, "token_to_kv_pool_allocator", None)
    kvcached_allocator = getattr(token_allocator, "kvcached_allocator", None)
    page_allocator = getattr(kvcached_allocator, "page_allocator", None)

    def _inuse_pages() -> Optional[int]:
        if page_allocator is None:
            return None
        try:
            return int(page_allocator.get_num_inuse_pages())
        except Exception:
            return None

    result["before_inuse_pages"] = _inuse_pages()
    result["metadata_cleared_nodes"] = clear_session_metadata(
        cache, session_id
    )
    root = getattr(cache, "root_node", None)

    def _depth(node: Any) -> int:
        depth = 0
        current = node
        while current is not None and current is not root:
            depth += 1
            current = getattr(current, "parent", None)
        return depth

    candidates = sorted(
        {node for node in tracked if node is not None and node is not root},
        key=lambda node: (-_depth(node), repr(getattr(node, "key", None))),
    )
    pending = set(candidates)
    made_progress = True
    while pending and made_progress:
        made_progress = False
        for node in list(candidates):
            if node not in pending:
                continue
            if getattr(node, "parent", None) is None:
                pending.discard(node)
                continue
            if int(getattr(node, "lock_ref", 0) or 0) != 0:
                continue
            if getattr(node, "session_ids", None) or getattr(
                node, "stale_session_ids", None
            ):
                continue
            children = getattr(node, "children", None)
            if children and len(children) != 0:
                continue
            value = getattr(node, "value", None)
            try:
                token_count = 0 if value is None else int(len(value))
            except Exception:
                token_count = 0
            host_value = getattr(node, "host_value", None)
            if value is None:
                # HiRadix's inherited RadixCache._delete_leaf always subtracts
                # len(node.key) from the *GPU* evictable counter.  Host-only
                # nodes were already removed from that counter when their
                # device value was evicted, so deleting them here corrupts
                # admission accounting.  Metadata is already cleared; retain
                # the host leaf for the ordinary host eviction path.
                pending.discard(node)
                result["retained_host_only_nodes"] += 1
                continue
            if host_value is not None:
                evict_backuped = getattr(cache, "_evict_backuped", None)
                if not callable(evict_backuped):
                    pending.discard(node)
                    result[
                        "retained_host_backed_nodes_without_device_evictor"
                    ] += 1
                    continue
                try:
                    released = int(evict_backuped(node))
                except Exception:
                    logger.warning(
                        "session retirement failed while evicting host-backed "
                        "device leaf sid=%s node=%s",
                        session_id,
                        hex(id(node)),
                        exc_info=True,
                    )
                    continue
                pending.discard(node)
                result["device_released_host_retained_nodes"] += 1
                result["retired_tokens"] += released
                continue
            try:
                if token_count > 0:
                    token_allocator.free(value)
                cache._delete_leaf(node)
                record_remove = getattr(cache, "_record_remove_event", None)
                if callable(record_remove):
                    record_remove(node)
            except Exception:
                logger.warning(
                    "session retirement failed while pruning sid=%s node=%s",
                    session_id,
                    hex(id(node)),
                    exc_info=True,
                )
                continue
            pending.discard(node)
            result["retired_nodes"] += 1
            result["retired_tokens"] += token_count
            made_progress = True

    result["after_inuse_pages"] = _inuse_pages()
    result["complete"] = True
    setattr(cache, "_kvcached_last_session_retirement", dict(result))
    return result


def replace_session_path(cache: Any, last_node: Any, session_id: Optional[str]) -> None:
    """Replace the session's tracked nodes with the current prefix path.

    Called at the start of each new request (during _req_inc_lock_ref).
    Nodes from the previous path that are not on the new path have session_id
    removed from their session_ids. First-request behavior is identical to
    register_session_on_path (no old set to clean up).
    """
    if not session_id or last_node is None:
        return

    root = getattr(cache, "root_node", None)
    registry = ensure_cache_session_registry(cache)

    # Build new path nodes (last_node → root, exclusive)
    new_path: set[Any] = set()
    ordered_new_path: list[Any] = []
    node = last_node
    while node is not None and node is not root:
        new_path.add(node)
        ordered_new_path.append(node)
        node = getattr(node, "parent", None)

    # Demote nodes from the previous path that are no longer on the current path.
    old_node_set = registry.get(session_id)
    removed = 0
    new_node_set: weakref.WeakSet[Any] = weakref.WeakSet()
    if old_node_set is not None:
        from kvcached.integration.sglang.session_admission_controller import (
            notify_session_node_device_evicted,
        )

        for old_node in list(old_node_set):  # list() to snapshot the WeakSet
            if old_node not in new_path:
                if _mark_node_stale_for_session(old_node, session_id):
                    removed += 1
                    if getattr(old_node, "value", None) is not None:
                        notify_session_node_device_evicted(
                            cache,
                            old_node,
                            session_ids=(session_id,),
                        )
                try:
                    new_node_set.add(old_node)
                except TypeError:
                    pass

    # Build fresh WeakSet for the current path, tagging each node as active.
    added = 0
    for n in ordered_new_path:
        if _mark_node_active_for_session(n, session_id):
            added += 1
        try:
            new_node_set.add(n)
        except TypeError:
            pass
    registry[session_id] = new_node_set

    if session_debug_enabled():
        logger.debug(
            "session_path_replaced session_id=%s new_path_len=%d added=%d removed=%d",
            session_id,
            len(new_path),
            added,
            removed,
        )


def clone_session_membership_for_split(cache: Any, new_node: Any, child: Any) -> None:
    session_ids = set(getattr(child, "session_ids", None) or ())
    stale_session_ids = set(getattr(child, "stale_session_ids", None) or ())
    copied = session_ids | stale_session_ids
    if not copied:
        if bool(getattr(child, OWNERSHIP_VACATED_ATTR, False)):
            setattr(new_node, OWNERSHIP_VACATED_ATTR, True)
        return

    if session_ids:
        setattr(new_node, "session_ids", set(session_ids))
    if stale_session_ids:
        setattr(new_node, "stale_session_ids", set(stale_session_ids))
    setattr(new_node, OWNERSHIP_VACATED_ATTR, False)
    registry = ensure_cache_session_registry(cache)
    for session_id in copied:
        node_set = registry.get(session_id)
        if node_set is None:
            node_set = weakref.WeakSet()
            registry[session_id] = node_set
        try:
            node_set.add(new_node)
        except TypeError:
            pass
    if session_debug_enabled():
        logger.debug(
            "session_membership_cloned child_node=%s new_node=%s session_ids=%s",
            hex(id(child)),
            hex(id(new_node)),
            sorted(copied),
        )


def refresh_scheduler_session_timeout(scheduler: Any, session_id: Optional[str]) -> None:
    timeout = session_timeout_seconds()
    if timeout <= 0 or not session_id:
        return

    expire_at = getattr(scheduler, "_kvcached_session_expire_at", None)
    if expire_at is None:
        expire_at = {}
        setattr(scheduler, "_kvcached_session_expire_at", expire_at)
    expire_at[session_id] = time.monotonic() + timeout
    if session_debug_enabled():
        logger.debug(
            "session_timeout_refreshed session_id=%s timeout_s=%.3f",
            session_id,
            timeout,
        )


def pop_expired_session_ids(scheduler: Any) -> list[str]:
    timeout = session_timeout_seconds()
    expire_at = getattr(scheduler, "_kvcached_session_expire_at", None)
    if timeout <= 0 or not expire_at:
        return []

    now = time.monotonic()
    expired: list[str] = []
    for session_id, deadline in list(expire_at.items()):
        if deadline <= now:
            expired.append(session_id)
            if len(expired) >= _SWEEP_BATCH_SIZE:
                break
    if expired and session_debug_enabled():
        logger.debug("session_timeout_expired expired_session_ids=%s", expired)
    return expired


class SessionAwareStrategy:
    """Session-aware eviction strategy.

    Three-tier priority model:
      Tier 0 — no active/stale session ownership. Evict first.
      Tier 1 — stale session branches that were on a previous path.
      Tier 2 — active session path nodes. Evict last.

    Within each tier, eviction falls back to upstream SGLang LRU by using the
    node's own ``last_access_time`` for both device and host paths, with
    deterministic ``node.id`` tie-breaking under TP > 1.

    This class duck-types SGLang's EvictionStrategy interface.
    """

    def __init__(self, cache: Any = None):
        self._tp = int(getattr(cache, "tp_world_size", 1) or 1) > 1

    def get_priority(self, node: Any) -> tuple:
        active_ids = getattr(node, "session_ids", None)
        stale_ids = getattr(node, "stale_session_ids", None)
        tier = 2 if active_ids else (1 if stale_ids else 0)
        num_active_ids = len(active_ids) if active_ids else 0
        last_access_time = float(getattr(node, "last_access_time", 0.0) or 0.0)
        priority = (tier, num_active_ids, last_access_time)
        return priority + (int(getattr(node, "id", 0) or 0),) if self._tp else priority


# ---------------------------------------------------------------------------
# Hard protection: session prefix hold via lock_ref across short tool gaps.
# ---------------------------------------------------------------------------
#
# Mechanism:
#   On session completion, bump ``lock_ref`` on the session's prefix path via
#   the tree cache's own ``inc_lock_ref``.  Protected nodes drop out of
#   ``evictable_leaves`` so subsequent evicts cannot touch them.  Released on
#   three deterministic events (next arrival, session close, cap overflow) and
#   one lazy time-based event (T_protect expired — detected by sweep).
#
# Storage:
#   ``tree_cache._kvcached_session_protection_set`` is an OrderedDict whose
#   insertion order equals completion-time order (freshest at the tail, oldest
#   at the head).  Sweep iterates from head and early-breaks on the first
#   not-yet-expired entry — O(expired count), typically O(1) per event.
#
# Runtime overhead (per event): O(1) sweep + O(1) dict ops + O(path) for
# ``inc_lock_ref`` / ``dec_lock_ref`` (SGLang-native, typically ~10 nodes).


def _protection_set(tree_cache: Any) -> "collections.OrderedDict":
    protection_set = getattr(tree_cache, _PROTECTION_SET_ATTR, None)
    if protection_set is None:
        protection_set = collections.OrderedDict()
        setattr(tree_cache, _PROTECTION_SET_ATTR, protection_set)
    return protection_set


def _device_capacity_tokens(tree_cache: Any) -> int:
    """Total current device KV capacity in tokens."""
    return current_gpu_capacity_tokens(tree_cache)


def _path_token_count(node: Any, root_node: Any) -> int:
    """Sum ``len(n.key)`` along the path from *node* to (but not including)
    *root_node*.  Used to estimate protection footprint for the FRACTION cap.
    """
    total = 0
    cur = node
    while cur is not None and cur is not root_node:
        key = getattr(cur, "key", None)
        if key is not None:
            try:
                total += len(key)
            except TypeError:
                pass
        cur = getattr(cur, "parent", None)
    return total


def _dec_lock_ref_safe(tree_cache: Any, node: Any) -> None:
    """Call ``tree_cache.dec_lock_ref(node)`` defensively; never raises."""
    if node is None:
        return
    dec = getattr(tree_cache, "dec_lock_ref", None)
    if dec is None:
        return
    try:
        dec(node)
    except Exception:
        # Protect against TreeNode lifecycle edge cases (rare races at close).
        logger.debug("dec_lock_ref on protection release failed", exc_info=True)


def _inc_lock_ref_safe(tree_cache: Any, node: Any) -> bool:
    if node is None:
        return False
    inc = getattr(tree_cache, "inc_lock_ref", None)
    if inc is None:
        return False
    try:
        inc(node)
        return True
    except Exception:
        logger.debug("inc_lock_ref on protection apply failed", exc_info=True)
        return False


def sweep_expired_protection(tree_cache: Any, now: Optional[float] = None) -> int:
    """Release protection for sessions whose ``T_protect`` window has elapsed.

    Early-breaks on the first non-expired entry (OrderedDict is ordered by
    insertion = completion time), so cost is O(number of newly-expired), which
    is 0 or 1 in steady state.
    """
    protection_set = getattr(tree_cache, _PROTECTION_SET_ATTR, None)
    if not protection_set:
        return 0
    # Import here to avoid cycle; cheap since Python caches module imports.
    from kvcached.integration.sglang.session_schedule_stats import (
        get_protection_window,
    )

    t_protect = get_protection_window(tree_cache)
    if t_protect is None:
        return 0
    if now is None:
        from kvcached.integration.sglang.session_admission_controller import _decision_time

        now = _decision_time(tree_cache)

    released = 0
    # Iterate head-first; keys() yields in insertion order.
    expired_sids = []
    for sid, entry in protection_set.items():
        ts, _node, _sz = entry
        if now - ts >= t_protect:
            expired_sids.append(sid)
        else:
            break  # remaining entries are younger than t_protect

    for sid in expired_sids:
        entry = protection_set.pop(sid, None)
        if entry is None:
            continue
        _ts, node, _sz = entry
        _dec_lock_ref_safe(tree_cache, node)
        released += 1

    return released


def apply_session_completion_protection(
    tree_cache: Any,
    session_id: Optional[str],
    last_node: Any,
    now: Optional[float] = None,
) -> bool:
    """Protect *last_node*'s prefix path via ``inc_lock_ref`` after completion.

    Called from the ``cache_finished_req`` wrappers.  No-ops when
    ``T_protect`` is unavailable (cold start), when the node is missing / is
    the root, or when the session is already protected.

    Enforces the ``FRACTION × capacity`` cap by evicting the oldest-completed
    entries (OrderedDict head) before inserting the new entry.
    """
    if not session_id or last_node is None:
        return False

    from kvcached.integration.sglang.session_schedule_stats import (
        _protection_fraction,
        get_protection_window,
    )

    # Only protect when we have enough gap samples to trust T_protect.
    if get_protection_window(tree_cache) is None:
        return False

    root = getattr(tree_cache, "root_node", None)
    if last_node is root:
        return False

    protection_set = _protection_set(tree_cache)
    if session_id in protection_set:
        # Already protected from a prior completion; leave in place.
        return False

    path_tokens = _path_token_count(last_node, root)
    if path_tokens <= 0:
        return False

    capacity = _device_capacity_tokens(tree_cache)
    if capacity <= 0:
        return False
    fraction = _protection_fraction()
    if fraction <= 0.0:
        return False
    cap_tokens = int(capacity * fraction)

    if now is None:
        from kvcached.integration.sglang.session_admission_controller import _decision_time

        now = _decision_time(tree_cache)

    # Sweep expired first — cheap, keeps the cap accounting accurate.
    sweep_expired_protection(tree_cache, now=now)

    # Enforce cap by demoting the oldest entries.
    current_total = sum(sz for _ts, _n, sz in protection_set.values())
    while protection_set and current_total + path_tokens > cap_tokens:
        old_sid, entry = next(iter(protection_set.items()))
        protection_set.pop(old_sid, None)
        _ts, old_node, old_sz = entry
        _dec_lock_ref_safe(tree_cache, old_node)
        current_total -= old_sz

    # Single new protection cannot itself exceed the whole pool cap.
    if path_tokens > cap_tokens:
        return False

    if not _inc_lock_ref_safe(tree_cache, last_node):
        return False

    protection_set[session_id] = (now, last_node, path_tokens)
    # OrderedDict.__setitem__ appends new keys at the tail by default.
    if session_debug_enabled():
        logger.debug(
            "session_protection applied sid=%s tokens=%d pool=%d/%d",
            session_id,
            path_tokens,
            current_total + path_tokens,
            cap_tokens,
        )
    return True


def release_session_protection(
    tree_cache: Any, session_id: Optional[str]
) -> bool:
    """Explicit release on arrival / close.  No-op if not protected."""
    if not session_id:
        return False
    protection_set = getattr(tree_cache, _PROTECTION_SET_ATTR, None)
    if not protection_set:
        return False
    entry = protection_set.pop(session_id, None)
    if entry is None:
        return False
    _ts, node, _sz = entry
    _dec_lock_ref_safe(tree_cache, node)
    if session_debug_enabled():
        logger.debug("session_protection released sid=%s", session_id)
    return True
