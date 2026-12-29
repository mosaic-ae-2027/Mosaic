"""Opt-in CMM actuation for a private AME semantic retention plan.

The file consumed here is the *private* sibling of a public component budget
quote.  It contains opaque scope digests, never raw session identities.  The
SGLang CMM joins those digests to its local session registry and protects only
the selected resident paths.  No LLM-native field crosses back to the GMM.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Mapping

from ams import make_opaque_scope_digest
from kvcached.utils import get_kvcached_logger


logger = get_kvcached_logger()

PLAN_SCHEMA = "ame.private-semantic-retention-plan.v1"
PLAN_PATH_ENV = "KVCACHED_AME_SEMANTIC_RETENTION_PLAN_PATH"
PLAN_DIR_ENV = "KVCACHED_AME_SEMANTIC_RETENTION_PLAN_DIR"
COMPONENT_ENV = "KVCACHED_AME_COMPONENT_INSTANCE_ID"
_STATE_ATTR = "_kvcached_ame_semantic_retention_state"
_PROTECTION_ATTR = "_kvcached_ame_semantic_protection_set"
_PROVISIONAL_ATTR = "_kvcached_ame_semantic_provisional_set"
_MATERIALIZED_ATTR = "_kvcached_ame_semantic_materialized_set"
_PROVISIONAL_MISS_ATTR = "_kvcached_ame_semantic_provisional_unselected_plan"
_PLAN_FILE_CACHE_ATTR = "_kvcached_ame_semantic_retention_plan_file_cache"
_CONFIGURED_PLAN = object()

_PLAN_FIELDS = {
    "schema_version",
    "component_instance_id",
    "target_budget_bytes",
    "service_reserve_bytes",
    "retention_capacity_bytes",
    "selected_scope_digests",
    "selected_resident_bytes",
    "selected_avoided_recovery_seconds",
    "admitted_exact_recovery_seconds",
    "residual_recovery_seconds",
    "semantic_epoch",
    "physical_state_digest",
    "atom_set_digest",
    "plan_digest",
}


class AMESemanticRetentionError(ValueError):
    pass


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise AMESemanticRetentionError("retention plan must be finite canonical JSON") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def component_plan_filename(component_instance_id: str) -> str:
    if not component_instance_id:
        raise AMESemanticRetentionError("component id must be nonempty")
    return f"{hashlib.sha256(component_instance_id.encode()).hexdigest()}.json"


def _nonnegative_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise AMESemanticRetentionError(f"{name} must be a nonnegative integer")
    return value


def _finite(name: str, value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise AMESemanticRetentionError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or result < 0.0:
        raise AMESemanticRetentionError(f"{name} must be finite and nonnegative")
    return result


def _sha256(name: str, value: Any) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise AMESemanticRetentionError(f"{name} must be a SHA-256 digest")
    try:
        int(value, 16)
    except ValueError as exc:
        raise AMESemanticRetentionError(f"{name} must be a SHA-256 digest") from exc
    return value


def normalize_private_retention_plan(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != _PLAN_FIELDS:
        raise AMESemanticRetentionError("retention plan fields do not match schema")
    if value["schema_version"] != PLAN_SCHEMA:
        raise AMESemanticRetentionError("unexpected retention plan schema")
    component = value["component_instance_id"]
    if not isinstance(component, str) or not component.strip():
        raise AMESemanticRetentionError("component_instance_id must be nonempty")
    target = _nonnegative_int("target_budget_bytes", value["target_budget_bytes"])
    reserve = _nonnegative_int("service_reserve_bytes", value["service_reserve_bytes"])
    capacity = _nonnegative_int("retention_capacity_bytes", value["retention_capacity_bytes"])
    selected_bytes = _nonnegative_int("selected_resident_bytes", value["selected_resident_bytes"])
    if reserve > target or capacity != target - reserve:
        raise AMESemanticRetentionError("retention capacity is not target minus reserve")
    if selected_bytes > capacity:
        raise AMESemanticRetentionError("selected residency exceeds retention capacity")
    raw_scopes = value["selected_scope_digests"]
    if not isinstance(raw_scopes, list):
        raise AMESemanticRetentionError("selected_scope_digests must be a list")
    scopes = tuple(_sha256("opaque scope digest", item) for item in raw_scopes)
    if tuple(sorted(scopes)) != scopes or len(scopes) != len(set(scopes)):
        raise AMESemanticRetentionError("selected scope digests must be sorted and unique")
    selected_value = _finite(
        "selected avoided recovery seconds",
        value["selected_avoided_recovery_seconds"],
    )
    admitted = _finite(
        "admitted exact recovery seconds",
        value["admitted_exact_recovery_seconds"],
    )
    residual = _finite("residual recovery seconds", value["residual_recovery_seconds"])
    if not math.isclose(
        selected_value + residual,
        admitted,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise AMESemanticRetentionError("retention recovery accounting is inconsistent")
    body = {
        "schema_version": PLAN_SCHEMA,
        "component_instance_id": component,
        "target_budget_bytes": target,
        "service_reserve_bytes": reserve,
        "retention_capacity_bytes": capacity,
        "selected_scope_digests": list(scopes),
        "selected_resident_bytes": selected_bytes,
        "selected_avoided_recovery_seconds": selected_value,
        "admitted_exact_recovery_seconds": admitted,
        "residual_recovery_seconds": residual,
        "semantic_epoch": _nonnegative_int("semantic_epoch", value["semantic_epoch"]),
        "physical_state_digest": _sha256("physical_state_digest", value["physical_state_digest"]),
        "atom_set_digest": _sha256("atom_set_digest", value["atom_set_digest"]),
    }
    plan_digest = _sha256("plan_digest", value["plan_digest"])
    if _digest(body) != plan_digest:
        raise AMESemanticRetentionError("retention plan digest mismatch")
    return {**body, "plan_digest": plan_digest}


def read_private_retention_plan(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AMESemanticRetentionError("retention plan is unreadable") from exc
    return normalize_private_retention_plan(value)


def _actual_budget_bytes(tree_cache: Any) -> int | None:
    token_allocator = getattr(tree_cache, "token_to_kv_pool_allocator", None)
    allocator = getattr(token_allocator, "kvcached_allocator", None)
    if allocator is None:
        return None
    try:
        per_layer = int(allocator.mem_size)
        layers = int(allocator.num_layers)
        buffers = int(allocator.num_kv_buffers)
    except (AttributeError, TypeError, ValueError):
        return None
    result = per_layer * layers * buffers
    return result if result >= 0 else None


def _append_private_plan_history(plan: Mapping[str, Any], state: Mapping[str, Any]) -> None:
    """Persist opaque plan transitions for post-hoc lifecycle correlation.

    The last plan file is insufficient to explain a later cache miss: a
    return request may have crossed several resize epochs since that plan was
    applied.  Keep a component-private append-only audit beside the plan
    directory.  It contains only opaque scope digests and aggregate byte /
    seconds fields; raw session identities never leave the local CMM.
    """

    directory = os.getenv(PLAN_DIR_ENV, "").strip()
    if not directory:
        return
    path = Path(directory) / "plan-history.jsonl"
    row = {
        "schema_version": "ame.private-semantic-retention-history.v1",
        "recorded_at_unix_seconds": float(time.time()),
        "component_instance_id": str(plan["component_instance_id"]),
        "plan_digest": str(plan["plan_digest"]),
        "semantic_epoch": int(plan["semantic_epoch"]),
        "physical_state_digest": str(plan["physical_state_digest"]),
        "target_budget_bytes": int(plan["target_budget_bytes"]),
        "retention_capacity_bytes": int(plan["retention_capacity_bytes"]),
        "selected_scope_digests": list(plan["selected_scope_digests"]),
        "selected_resident_bytes": int(plan["selected_resident_bytes"]),
        "selected_avoided_recovery_seconds": float(
            plan["selected_avoided_recovery_seconds"]
        ),
        "residual_recovery_seconds": float(plan["residual_recovery_seconds"]),
        "status": str(state.get("status") or "UNKNOWN"),
        "locally_matched_scope_count": int(state.get("locally_matched_scope_count", 0)),
        "protected_scope_count": int(state.get("protected_scope_count", 0)),
        "expired_provisional_scope_count": int(
            state.get("expired_provisional_scope_count", 0)
        ),
    }
    try:
        Path(directory).mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(_canonical_json(row) + "\n")
    except OSError:
        logger.debug("AME private plan history append failed", exc_info=True)


def _depth(node: Any, root: Any) -> int:
    result = 0
    current = node
    while current is not None and current is not root:
        result += 1
        current = getattr(current, "parent", None)
    return result


def _node_is_attached(tree_cache: Any, node: Any) -> bool:
    """Return whether ``node`` is still reachable from the live radix root.

    ``session_to_nodes`` intentionally uses weak references and may retain a
    detached node until Python collects it.  Parent pointers also survive
    radix deletion, so a parent-chain-only test mistakes those ghosts for
    resident state.  Protecting such a node increments lock accounting for
    memory that is no longer allocated and can drive ``evictable_size``
    negative, eventually closing admission despite ample component budget.
    """

    root = getattr(tree_cache, "root_node", None)
    if root is None or node is None or node is root:
        return node is root
    current = node
    seen: set[int] = set()
    while current is not None and current is not root:
        identity = id(current)
        if identity in seen:
            return False
        seen.add(identity)
        parent = getattr(current, "parent", None)
        children = getattr(parent, "children", None) if parent is not None else None
        if not isinstance(children, dict) or not any(
            child is current for child in children.values()
        ):
            return False
        current = parent
    return current is root


def _resident_terminal_node(tree_cache: Any, session_id: str) -> Any | None:
    registry = getattr(tree_cache, "session_to_nodes", None) or {}
    nodes = list(registry.get(session_id, ()) or ())
    root = getattr(tree_cache, "root_node", None)
    resident = [
        node
        for node in nodes
        if session_id in (getattr(node, "session_ids", None) or ())
        and getattr(node, "value", None) is not None
        and _node_is_attached(tree_cache, node)
    ]
    if not resident:
        return None
    return max(resident, key=lambda node: (_depth(node, root), id(node)))


def _dec_lock_ref(tree_cache: Any, node: Any) -> None:
    function = getattr(tree_cache, "dec_lock_ref", None)
    if callable(function):
        function(node)


def _inc_lock_ref(tree_cache: Any, node: Any) -> None:
    function = getattr(tree_cache, "inc_lock_ref", None)
    if not callable(function):
        raise AMESemanticRetentionError("tree cache has no lock-ref interface")
    function(node)


def release_semantic_session_protection(tree_cache: Any, session_id: str | None) -> bool:
    if not session_id:
        return False
    released = False
    for attr in (_PROTECTION_ATTR, _PROVISIONAL_ATTR):
        protected = getattr(tree_cache, attr, None)
        if not protected:
            continue
        node = protected.pop(session_id, None)
        if node is None:
            continue
        try:
            _dec_lock_ref(tree_cache, node)
        except Exception:
            logger.warning(
                "AME semantic protection release failed for %s",
                session_id,
                exc_info=True,
            )
        released = True
    misses = getattr(tree_cache, _PROVISIONAL_MISS_ATTR, None)
    if misses is not None:
        misses.pop(str(session_id), None)
    materialized = getattr(tree_cache, _MATERIALIZED_ATTR, None)
    if materialized is not None:
        materialized.discard(str(session_id))
    return released


def mark_materialized_semantic_session(
    tree_cache: Any, session_id: str | None
) -> bool:
    """Promote a completion bridge after its next request materializes.

    The next call arrival is a causal program fact, not a future prediction.
    Keeping this one-bit fact beside the CMM's private protection registry lets
    eviction yield unrelated completion bridges first while the continuation
    waits for native admission.  The mark disappears at admission/close and
    never crosses the GMM interface.
    """

    if not session_id:
        return False
    sid = str(session_id)
    provisional = getattr(tree_cache, _PROVISIONAL_ATTR, None) or {}
    exact = getattr(tree_cache, _PROTECTION_ATTR, None) or {}
    if sid not in provisional and sid not in exact:
        return False
    materialized = getattr(tree_cache, _MATERIALIZED_ATTR, None)
    if materialized is None:
        materialized = set()
        setattr(tree_cache, _MATERIALIZED_ATTR, materialized)
    materialized.add(sid)
    return True


def protect_provisional_semantic_session(
    tree_cache: Any, session_id: str | None, terminal_node: Any
) -> bool:
    """Bridge request completion to the next program/CMM decision.

    A backend session remains a live continuation until its explicit close.
    Protect its just-committed path immediately at the CMM completion event,
    instead of waiting for the slower GMM quote clock.  This is a preemptible
    entitlement: native admission, resize, or close may release it.  A later
    exact private plan can adopt the same lock without incrementing it twice.
    """

    if not session_id or terminal_node is None:
        return False
    session = str(session_id)
    root = getattr(tree_cache, "root_node", None)
    if terminal_node is root or getattr(terminal_node, "value", None) is None:
        return False
    exact = getattr(tree_cache, _PROTECTION_ATTR, None)
    if exact is None:
        exact = {}
        setattr(tree_cache, _PROTECTION_ATTR, exact)
    provisional = getattr(tree_cache, _PROVISIONAL_ATTR, None)
    if provisional is None:
        provisional = {}
        setattr(tree_cache, _PROVISIONAL_ATTR, provisional)
    misses = getattr(tree_cache, _PROVISIONAL_MISS_ATTR, None)
    if misses is None:
        misses = {}
        setattr(tree_cache, _PROVISIONAL_MISS_ATTR, misses)
    misses.pop(session, None)

    exact_node = exact.pop(session, None)
    prior_node = provisional.pop(session, None)
    if exact_node is terminal_node or prior_node is terminal_node:
        # Transfer the existing single lock between private ownership classes.
        duplicate = prior_node if exact_node is terminal_node else exact_node
        if duplicate is not None and duplicate is not terminal_node:
            _dec_lock_ref(tree_cache, duplicate)
        provisional[session] = terminal_node
        return True
    for node in (exact_node, prior_node):
        if node is not None:
            _dec_lock_ref(tree_cache, node)
    try:
        _inc_lock_ref(tree_cache, terminal_node)
    except Exception:
        logger.warning(
            "AME provisional semantic protection failed for %s",
            session,
            exc_info=True,
        )
        return False
    provisional[session] = terminal_node
    return True


def clear_provisional_semantic_session_protection(tree_cache: Any) -> int:
    provisional = getattr(tree_cache, _PROVISIONAL_ATTR, None) or {}
    released = 0
    for session_id in list(provisional):
        node = provisional.pop(session_id, None)
        if node is None:
            continue
        try:
            _dec_lock_ref(tree_cache, node)
        except Exception:
            logger.warning(
                "AME provisional release failed for %s",
                session_id,
                exc_info=True,
            )
        released += 1
    setattr(tree_cache, _PROVISIONAL_ATTR, {})
    setattr(tree_cache, _PROVISIONAL_MISS_ATTR, {})
    return released


def preempt_provisional_semantic_session_protection(
    tree_cache: Any, required_tokens: int | None = None
) -> Mapping[str, int]:
    """Yield the oldest provisional PL holds needed by a local eviction.

    A completion event is a fast, component-private bridge for a likely
    continuation.  The old implementation dropped *all* such bridges before
    every radix eviction, so a single cold request could erase the PL signal
    for every concurrent agent session.  That made the session policy behave
    like LRU precisely during the high-pressure interval where PL is useful.

    Eviction is allowed to preempt the oldest provisional paths, but keeps
    newer paths locked until the requested token count has been made
    evictable.  Exact private-plan protections are never touched.  The return
    value is aggregate-only and remains inside the component CMM.
    """

    provisional = getattr(tree_cache, _PROVISIONAL_ATTR, None) or {}
    if not provisional:
        return {"released_scope_count": 0, "released_token_count": 0}
    limit = None if required_tokens is None else max(0, int(required_tokens))
    released_scopes = 0
    released_tokens = 0
    materialized = getattr(tree_cache, _MATERIALIZED_ATTR, None) or set()
    # Preserve insertion order within each tier.  A continuation whose next
    # call has already arrived is preempted only after non-materialized
    # completion gaps.  If the requested capacity still cannot be reclaimed,
    # the second tier remains preemptible so native progress cannot deadlock.
    ordered_sessions = sorted(
        enumerate(list(provisional)),
        key=lambda item: (int(item[1] in materialized), item[0]),
    )
    for _ordinal, session_id in ordered_sessions:
        if limit is not None and released_tokens >= limit:
            break
        node = provisional.pop(session_id, None)
        if node is None:
            continue
        token_count = 0
        root = getattr(tree_cache, "root_node", None)
        current = node
        seen: set[int] = set()
        while current is not None and current is not root:
            identity = id(current)
            if identity in seen:
                break
            seen.add(identity)
            value = getattr(current, "value", None)
            try:
                token_count += len(value) if value is not None else 0
            except TypeError:
                pass
            current = getattr(current, "parent", None)
        try:
            _dec_lock_ref(tree_cache, node)
        except Exception:
            logger.warning(
                "AME provisional preemption failed for %s",
                session_id,
                exc_info=True,
            )
        misses = getattr(tree_cache, _PROVISIONAL_MISS_ATTR, None)
        if misses is not None:
            misses.pop(str(session_id), None)
        materialized.discard(str(session_id))
        released_scopes += 1
        released_tokens += max(0, int(token_count))
    return {
        "released_scope_count": released_scopes,
        "released_token_count": released_tokens,
    }


def clear_semantic_session_protection(tree_cache: Any) -> int:
    protected = set((getattr(tree_cache, _PROTECTION_ATTR, None) or {}))
    protected.update(getattr(tree_cache, _PROVISIONAL_ATTR, None) or {})
    count = 0
    for session_id in list(protected):
        count += int(release_semantic_session_protection(tree_cache, session_id))
    setattr(tree_cache, _PROTECTION_ATTR, {})
    setattr(tree_cache, _PROVISIONAL_ATTR, {})
    setattr(tree_cache, _PROVISIONAL_MISS_ATTR, {})
    setattr(tree_cache, _MATERIALIZED_ATTR, set())
    return count


def retain_only_semantic_session_protection(tree_cache: Any, allowed_session_ids: set[str]) -> int:
    """Yield every AME soft pin except an imminent native handoff.

    The retained session is still CMM-private.  At prefill, SGLang matches the
    protected prefix and takes its own native request lock; all unrelated soft
    entitlements have already yielded admission capacity.
    """

    allowed = {str(item) for item in allowed_session_ids if str(item)}
    protected = set((getattr(tree_cache, _PROTECTION_ATTR, None) or {}))
    protected.update(getattr(tree_cache, _PROVISIONAL_ATTR, None) or {})
    released = 0
    for session_id in list(protected):
        if session_id not in allowed:
            released += int(release_semantic_session_protection(tree_cache, session_id))
    return released


def semantic_only_locked_token_blocks(tree_cache: Any) -> int:
    """Return unique resident tokens locked only by AME soft protection.

    A radix node may be shared by several protected sessions and may also be
    locked by a native in-flight request.  Count each resident node once and
    classify it as semantic-only only when its total lock reference count is
    no larger than the number contributed by AME-protected paths.  This lets
    the private lowerer subtract preemptible semantic occupancy without
    subtracting native mandatory service state.
    """

    by_identity = _semantic_only_locked_node_refs(tree_cache)
    total = 0
    for node, _semantic_refs in by_identity.values():
        try:
            total += max(0, int(len(getattr(node, "value", None))))
        except (TypeError, ValueError):
            continue
    return total


def _semantic_only_locked_node_refs(tree_cache: Any) -> dict[int, list[Any]]:
    """Return nodes whose lock refs are entirely AME soft protection.

    The result is deliberately keyed by object identity.  Radix nodes are
    not required to be hashable, and the helper is used by the shrink preview
    on a hot path where constructing a second session-level representation
    would be both fragile and needlessly expensive.
    """

    protected = dict(getattr(tree_cache, _PROTECTION_ATTR, None) or {})
    protected.update(getattr(tree_cache, _PROVISIONAL_ATTR, None) or {})
    root = getattr(tree_cache, "root_node", None)
    by_identity: dict[int, list[Any]] = {}
    for terminal in protected.values():
        if not _node_is_attached(tree_cache, terminal):
            continue
        current = terminal
        seen = set()
        while current is not None and current is not root:
            identity = id(current)
            if identity in seen:
                break
            seen.add(identity)
            row = by_identity.setdefault(identity, [current, 0])
            row[1] += 1
            current = getattr(current, "parent", None)
    soft_only: dict[int, list[Any]] = {}
    for node, semantic_refs in by_identity.values():
        lock_ref = int(getattr(node, "lock_ref", 0) or 0)
        if lock_ref <= 0 or lock_ref > int(semantic_refs):
            continue
        # Keep the original row shape (node, semantic ref count) so callers
        # can distinguish a soft-only node from a node with native locks.
        soft_only[id(node)] = [node, semantic_refs]
    return soft_only


def semantic_only_locked_node_ids(tree_cache: Any) -> set[int]:
    """Return IDs of nodes locked only by AME semantic protection.

    These are preemptible entitlements, unlike native request/session locks.
    The shrink planner uses this public predicate to make a side-effect-free
    preview of a global budget reduction; the actual shrink wrapper releases
    the corresponding soft locks before deleting nodes.
    """

    return set(_semantic_only_locked_node_refs(tree_cache))


def preemptible_semantic_only_locked_node_ids(tree_cache: Any) -> set[int]:
    """Return nodes locked only by provisional completion leases.

    Exact private-retention selections are the CMM realization of the latest
    PL plan and must survive a GMM shrink.  Completion leases are provisional
    and may yield to a resize.  This distinction remains entirely inside the
    component-private CMM implementation.
    """

    provisional = dict(getattr(tree_cache, _PROVISIONAL_ATTR, None) or {})
    if not provisional:
        return set()
    root = getattr(tree_cache, "root_node", None)
    by_identity: dict[int, list[Any]] = {}
    for terminal in provisional.values():
        current = terminal
        seen = set()
        while current is not None and current is not root:
            identity = id(current)
            if identity in seen:
                break
            seen.add(identity)
            row = by_identity.setdefault(identity, [current, 0])
            row[1] += 1
            current = getattr(current, "parent", None)
    soft_only: set[int] = set()
    for node, provisional_refs in by_identity.values():
        lock_ref = int(getattr(node, "lock_ref", 0) or 0)
        if lock_ref > 0 and lock_ref <= int(provisional_refs):
            soft_only.add(id(node))
    return soft_only


def load_private_semantic_retention_plan(
    scheduler: Any,
) -> Mapping[str, Any] | None:
    """Read and cache the configured private plan without mutating KV state."""

    component = os.getenv(COMPONENT_ENV, "").strip()
    path_text = os.getenv(PLAN_PATH_ENV, "").strip()
    if not path_text and component:
        directory = os.getenv(PLAN_DIR_ENV, "").strip()
        if directory:
            path_text = str(Path(directory) / component_plan_filename(component))
    if not path_text or not component:
        return None
    plan_path = Path(path_text)
    if not plan_path.is_file():
        return None
    try:
        stat = plan_path.stat()
    except OSError:
        return None
    file_version = (
        int(stat.st_dev),
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    )
    cached = getattr(scheduler, _PLAN_FILE_CACHE_ATTR, None)
    if (
        isinstance(cached, Mapping)
        and cached.get("path") == str(plan_path)
        and cached.get("file_version") == file_version
        and isinstance(cached.get("plan"), Mapping)
    ):
        return cached["plan"]
    plan = read_private_retention_plan(plan_path)
    setattr(
        scheduler,
        _PLAN_FILE_CACHE_ATTR,
        {
            "path": str(plan_path),
            "file_version": file_version,
            "plan": plan,
        },
    )
    return plan


def reconcile_private_semantic_retention(
    scheduler: Any,
    *,
    plan_override: Any = _CONFIGURED_PLAN,
    record_history: bool = True,
) -> Mapping[str, Any]:
    """Apply one new private plan at a scheduler-owned safe point.

    Repeated calls for the same plan digest are O(1).  A malformed, stale, or
    wrong-budget plan fails closed without changing the current protection
    set.  A newer valid plan atomically reconciles the selected scope set from
    the CMM's private session registry.
    """

    component = os.getenv(COMPONENT_ENV, "").strip()
    if not component:
        return {"status": "DISABLED"}
    if plan_override is _CONFIGURED_PLAN:
        plan = load_private_semantic_retention_plan(scheduler)
    else:
        plan = (
            normalize_private_retention_plan(plan_override)
            if isinstance(plan_override, Mapping)
            else None
        )
    if plan is None:
        return {"status": "WAITING_FOR_PLAN"}
    if plan["component_instance_id"] != component:
        return {"status": "COMPONENT_MISMATCH"}
    tree_cache = getattr(scheduler, "tree_cache", None)
    if tree_cache is None:
        return {"status": "TREE_CACHE_UNAVAILABLE"}
    actual_budget = _actual_budget_bytes(tree_cache)
    target_budget = int(plan["target_budget_bytes"])
    # A shrink plan must protect its selected objects before the allocator
    # removes pages.  It is safe to stage against a larger current budget
    # because both the service reserve and the selected set already fit the
    # smaller target.  Growth plans still wait for their target to exist.
    if actual_budget is None or actual_budget < target_budget:
        return {
            "status": "TARGET_BUDGET_MISMATCH",
            "actual_budget_bytes": actual_budget,
            "target_budget_bytes": target_budget,
        }
    prior = getattr(scheduler, _STATE_ATTR, None) or {}
    if plan["plan_digest"] == prior.get("plan_digest"):
        stale_sessions = {
            str(session_id)
            for attr in (_PROTECTION_ATTR, _PROVISIONAL_ATTR)
            for session_id, node in (
                (getattr(tree_cache, attr, None) or {}).items()
            )
            if not _node_is_attached(tree_cache, node)
        }
        if not stale_sessions:
            if prior.get("status") == "STAGED_FOR_SHRINK" and actual_budget == target_budget:
                prior = {**prior, "status": "APPLIED"}
                setattr(scheduler, _STATE_ATTR, prior)
            return dict(prior)
        # Reconcile the same plan again after removing ghost locks.  This is
        # O(number of selected scopes), not an all-node radix traversal.
        for session_id in sorted(stale_sessions):
            release_semantic_session_protection(tree_cache, session_id)
    else:
        stale_sessions = set()
    if int(plan["semantic_epoch"]) < int(prior.get("semantic_epoch", -1)):
        return {"status": "STALE_SEMANTIC_EPOCH"}

    by_digest = {
        make_opaque_scope_digest(component, str(session_id)): str(session_id)
        for session_id in (getattr(tree_cache, "session_to_nodes", None) or {})
    }
    requested_sessions = tuple(
        by_digest[digest] for digest in plan["selected_scope_digests"] if digest in by_digest
    )
    nodes = {
        session_id: _resident_terminal_node(tree_cache, session_id)
        for session_id in requested_sessions
    }
    nodes = {session_id: node for session_id, node in nodes.items() if node is not None}

    # A provisional completion lock exists only to bridge the event-to-plan
    # race.  The first newer plan that does not select it may itself have been
    # compiled just before the completion became visible, so record one miss.
    # A second distinct plan that still omits the scope proves the bridge has
    # expired; demote it before it can accumulate into an admission barrier.
    # This is entirely component-private and preserves exact selected scopes.
    provisional = getattr(tree_cache, _PROVISIONAL_ATTR, None) or {}
    misses = getattr(tree_cache, _PROVISIONAL_MISS_ATTR, None)
    if misses is None:
        misses = {}
        setattr(tree_cache, _PROVISIONAL_MISS_ATTR, misses)
    expired_provisional = 0
    for session_id in list(provisional):
        if session_id in nodes:
            misses.pop(session_id, None)
            continue
        first_miss = misses.get(session_id)
        if first_miss is None:
            misses[session_id] = plan["plan_digest"]
            continue
        if first_miss == plan["plan_digest"]:
            continue
        node = provisional.pop(session_id, None)
        misses.pop(session_id, None)
        if node is not None:
            _dec_lock_ref(tree_cache, node)
            expired_provisional += 1

    protected = getattr(tree_cache, _PROTECTION_ATTR, None)
    if protected is None:
        protected = {}
        setattr(tree_cache, _PROTECTION_ATTR, protected)
    for session_id in list(protected):
        if session_id not in nodes or protected[session_id] is not nodes[session_id]:
            release_semantic_session_protection(tree_cache, session_id)
    applied = []
    for session_id, node in sorted(nodes.items()):
        if protected.get(session_id) is node:
            applied.append(session_id)
            continue
        provisional_node = provisional.pop(session_id, None)
        misses.pop(session_id, None)
        if provisional_node is node:
            # Adopt the completion-event lock without double incrementing it.
            protected[session_id] = node
            applied.append(session_id)
            continue
        if provisional_node is not None:
            _dec_lock_ref(tree_cache, provisional_node)
        try:
            _inc_lock_ref(tree_cache, node)
        except Exception:
            logger.warning(
                "AME semantic protection apply failed for %s",
                session_id,
                exc_info=True,
            )
            continue
        protected[session_id] = node
        applied.append(session_id)
    state = {
        "status": ("APPLIED" if actual_budget == target_budget else "STAGED_FOR_SHRINK"),
        "plan_digest": plan["plan_digest"],
        "semantic_epoch": int(plan["semantic_epoch"]),
        "selected_scope_count": len(plan["selected_scope_digests"]),
        "locally_matched_scope_count": len(requested_sessions),
        "protected_scope_count": len(applied),
        "expired_provisional_scope_count": expired_provisional,
        "stale_protected_scope_count": len(stale_sessions),
        "raw_scope_ids_exposed": False,
    }
    setattr(scheduler, _STATE_ATTR, state)
    if record_history:
        _append_private_plan_history(plan, state)
    return state
